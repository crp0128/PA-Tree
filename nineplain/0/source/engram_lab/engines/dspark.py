"""Pinned DSpark five-layer dual-source eager adapter, without remote execution.

Equations/configuration: RadixArk/Qwen3.8-27B-DSpark at
b9a5dbdf03bc999c6c73c426b19c2d9041cea393, SpecForge DFlash/DSpark.
Uses Transformers' own Qwen3 YaRN and eager attention implementation.
Native here explicitly means Markov selection restricted to backbone Top16.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from safetensors import safe_open
from .composed import ComposedDSpineProposer
from .dspine import draft_candidates,native_path,norm,bf


def markov_scores(unary,candidates,anchors,w1,w2):
    if unary.shape != candidates.shape or unary.ndim != 3:
        raise ValueError('Expected B,H,K candidate logits')
    width = candidates.shape[-1]
    previous = torch.cat((anchors[:,None,None].expand(-1,1,width),candidates[:,:-1]),1)
    latent = F.embedding(previous.long(),w1)
    rows = F.embedding(candidates.long(),w2)
    bias = torch.einsum('bhrd,bhkd->bhrk',latent,rows)
    # Published VanillaMarkov adds its low-rank BF16 bias to BF16 base logits.
    return (unary.to(bias.dtype)[:,:,None,:]+bias).float()


class DSparkProposer(ComposedDSpineProposer):
    def __init__(self,weights,target_folder,device,max_positions=8192,topk=16):
        if topk != 16:raise ValueError('This locked DSpark study uses Top16')
        self.topk = topk
        self.weights_folder = str(Path(weights).parent)
        self.device = torch.device(device)
        self.config = json.loads(Path(weights).with_name('config.json').read_text())
        c = self.config
        if (c['num_hidden_layers'],c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],
                c['markov_rank'],c['markov_head_type'],c['block_size']) != (5,5120,32,8,256,'vanilla',7):
            raise ValueError('Unsupported DSpark checkpoint architecture')
        self.target_layers = tuple(c['target_layer_ids'])
        if self.target_layers != (5,19,33,47,61):raise ValueError('Changed DSpark feature taps')
        with safe_open(weights,framework='pt') as f:self.w={k:f.get_tensor(k).to(device) for k in f.keys()}
        folder = Path(target_folder)
        index = json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
        def load(name):
            with safe_open(folder/index[name],framework='pt') as f:return f.get_tensor(name).to(device)
        self.head = load('lm_head.weight')
        self.embed = load('model.language_model.embed_tokens.weight')
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        from transformers import Qwen3Config
        rotary = Qwen3RotaryEmbedding(Qwen3Config(**c)).to(device)
        self.cos,self.sin = [v[0] for v in rotary(torch.empty((1,max_positions,128),device=device,dtype=bf),
                                                torch.arange(max_positions,device=device)[None])]

    def rope(self,x,pos):
        a,b = x.chunk(2,-1)
        return x*self.cos[pos][:,:,None,:]+torch.cat((-b,a),-1)*self.sin[pos][:,:,None,:]

    def backbone(self,seq,anchors,kv):
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        if len(anchors) != 1 or int(anchors[0]) != self.cache_length(kv):
            raise ValueError('DSpark cache must end immediately before the anchor')
        pos = anchors[:,None]+torch.arange(7,device=self.device)[None]
        if int(pos.max()) >= len(self.cos):raise ValueError('DSpark position capacity exceeded')
        tokens = torch.full((1,7),self.config['mask_token_id'],device=self.device,dtype=torch.long)
        tokens[:,0] = seq[anchors]
        x = self.embed[tokens]
        att = SimpleNamespace(num_key_value_groups=4,training=False)
        for i,(ck,cv) in enumerate(kv):
            p = f'layers.{i}.'
            z = norm(x,self.w[p+'input_layernorm.weight'])
            def project(name,heads):
                value = F.linear(z,self.w[p+'self_attn.'+name+'_proj.weight']).reshape(1,7,heads,128)
                if name in ('q','k'):
                    value = self.rope(norm(value,self.w[p+'self_attn.'+name+'_norm.weight']),pos)
                return value.transpose(1,2)
            q,k,v = project('q',32),project('k',8),project('v',8)
            # All noise rows attend to all seven noise rows and all verified context.
            value,_ = eager_attention_forward(att,q,torch.cat((ck,k),2),torch.cat((cv,v),2),
                                              attention_mask=None,scaling=128**-.5,dropout=0.)
            x = x+F.linear(value.reshape(1,7,4096),self.w[p+'self_attn.o_proj.weight'])
            z = norm(x,self.w[p+'post_attention_layernorm.weight'])
            x = x+F.linear(F.silu(F.linear(z,self.w[p+'mlp.gate_proj.weight']))
                           *F.linear(z,self.w[p+'mlp.up_proj.weight']),self.w[p+'mlp.down_proj.weight'])
        return F.linear(norm(x,self.w['norm.weight']),self.head).contiguous()

    def block(self,seq,anchors,kv,*,use_native_serial_correction=False,return_conditional=False):
        logits = self.backbone(seq,anchors,kv)
        if use_native_serial_correction and getattr(self,'full_vocab_markov',False):
            previous=seq[anchors]
            path=[]
            for j in range(7):
                bias=F.linear(self.w['markov_head.markov_w1.weight'][previous],self.w['markov_head.markov_w2.weight'])
                previous=(logits[:,j]+bias).float().argmax(-1)
                path.append(previous)
            return torch.stack(path,1).int()
        candidates,unary = draft_candidates(logits,self.topk)
        if not use_native_serial_correction and not return_conditional:return candidates,unary
        conditional = markov_scores(unary,candidates,seq[anchors],
                                    self.w['markov_head.markov_w1.weight'],self.w['markov_head.markov_w2.weight'])
        if return_conditional:return candidates,unary,conditional
        return native_path(candidates,conditional)

    @torch.inference_mode()
    def check_reference(self,sequence,hidden):
        """Independent pinned upstream full-context forward vs cached local adapter."""
        import hashlib,importlib.util,sys
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        path=Path(self.weights_folder)/'dflash.py'
        if hashlib.sha256(path.read_bytes()).hexdigest()!='9825996703de73bd436a6aaf57ae203ef92d599249d9cf49078576d52f4e56a4':
            raise ValueError('Changed independently pinned reference source')
        spec=importlib.util.spec_from_file_location('engram_pinned_dspark_reference',path)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        config=Qwen3Config(**self.config);config._attn_implementation='eager'
        with torch.device('meta'):reference=module.DFlashDraftModel(config).to(torch.bfloat16)
        state={k:v for k,v in self.w.items() if not k.startswith(('markov_head.','confidence_head.'))}
        reference.load_state_dict(state,strict=True,assign=True)
        reference.rotary_emb=Qwen3RotaryEmbedding(config).to(self.device)
        reference.eval()
        anchor=len(sequence)-1
        tokens=torch.tensor([[sequence[-1]]+[self.config['mask_token_id']]*6],device=self.device)
        expected=F.linear(reference(position_ids=torch.arange(anchor+7,device=self.device)[None],
                                    noise_embedding=self.embed[tokens],target_hidden=hidden[None]),self.head)
        actual=self.backbone(torch.tensor(sequence,device=self.device),torch.tensor([anchor],device=self.device),self.context(hidden))
        torch.testing.assert_close(actual,expected,atol=.125,rtol=.01)
        ec,eu=draft_candidates(expected,16);ac,au=draft_candidates(actual,16)
        if not torch.equal(ec,ac) or not torch.equal(eu,au):
            raise ValueError('Pinned upstream and cached adapter candidate identities/scores differ')
        print('DSPARK_UPSTREAM_REFERENCE_EXACT_TOP16',float((expected.float()-actual.float()).abs().max()),flush=True)
