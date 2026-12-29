"""Explicit, in-memory inference interventions after checkpoint verification."""
import torch


@torch.no_grad()
def apply_head_ablation(model,spec):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Only a frozen inference model may receive lesions')
    if hasattr(model,'trained_candidate_topk'):raise ValueError('Head interventions must be applied once after load')
    model.trained_candidate_topk=model.candidate_topk
    width=spec.get('counterfactual_candidate_topk')
    if width is not None:
        if type(width) is not int or width not in (8,16):raise ValueError('Invalid counterfactual width')
        model.candidate_topk=width
    disabled=spec.get('disable_components',[])
    if (not isinstance(disabled,list)
            or any(type(x) is not str or x not in ('semantic','context','other') for x in disabled)
            or len(set(disabled))!=len(disabled)):
        raise ValueError('Invalid inference component lesion')
    if 'semantic' in disabled:
        if model.head.semantic is None:raise ValueError('Semantic branch is already absent')
        model.head.semantic=None
    if 'context' in disabled:
        if model.head.architecture!='token_context':raise ValueError('Token-context query is absent')
        model.head.context_embedding.weight.zero_()
    if 'other' in disabled:
        if model.other is None:raise ValueError('OTHER is already absent')
        model.other=None
    model.inference_disabled_components=tuple(sorted(disabled))
    return model
