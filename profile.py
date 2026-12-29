from pathlib import Path
import subprocess,gzip,json
subprocess.run(['python','prepare.py','profile'],check=True)
for i in range(4):
 d=Path('profile')/str(i)
 a=json.loads((d/'assignment.json').read_text())
 for b in a.values():
  for slots in b.values():
   for k in slots: slots[k]=[slots[k][j] for j in (3,11,19,27)]
 (d/'assignment.json').write_text(json.dumps(a))
 def edit(file,*pairs):
  p=d/file;s=p.read_text()
  for old,new in pairs:
   assert old in s,old
   s=s.replace(old,new)
  compile(s,file,'exec');p.write_text(s)
 edit('coverage.py',("['native-draftgraph', 'interval-A6-fast-onepass']","['interval-A6-fast-onepass','interval-Shared-fast-onepass']"),('else: cap=48 if mode=="pilot" else 2048','else: cap=256'),('offset=index%len(methods)','offset=(index%8+index//64)%len(methods)'),('interval_router.phase_stats[3]+=time.perf_counter()-begin_draft',"""interval_router.phase_stats[3]+=time.perf_counter()-begin_draft
        wait=time.perf_counter()
        torch.npu.synchronize(candidates.device)
        interval_router.phase_stats[0]+=time.perf_counter()-wait"""))
 edit('vgraph.py',('from pathsolver import solve,POLICIES',"""from pathsolver import solve,POLICIES
POLICIES['Shared']=POLICIES['A6']"""),("if key=='p3' and getattr(router,'share',False):key='share'","if kind=='Shared':key='share'"))
 edit('vbins.py',('            gap=gap.repeat(3,1,1)','            # Compute shared gap logits once.'),('        b=parts.gather(1,order[:,:,None].expand(-1,-1,3))',"""        shared=getattr(self,'share',False)
        b=parts[:7] if shared else parts.gather(1,order[:,:,None].expand(-1,-1,3))"""),("        gp=t.clamp_min(1.e-8).log()-mask.float().sum(1,keepdim=True).log()+self.logits('gap_net',g)","""        y=self.logits('gap_net',g)
        if shared:y=y.repeat(3,1)
        gp=t.clamp_min(1.e-8).log()-mask.float().sum(1,keepdim=True).log()+y"""))

