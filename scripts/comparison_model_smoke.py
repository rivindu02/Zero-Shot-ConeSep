"""Real E3 positive-path gradient and retrieval parity diagnostic; no updates."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import traceback
from _bootstrap import ROOT
from zsconesep import runtime as rt, baseline
from zsconesep.data import SourceTriplets, sha256
from zsconesep.io import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--persist', type=Path, required=True)
    p.add_argument('--project', type=Path, default=ROOT)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--manifests', type=Path, required=True)
    args=p.parse_args()
    output=args.persist/'environment_audit/comparison-baseline-smoke.json'
    report={'passed': False, 'benchmark_results': False, 'optimizer_updates': 0,
            'baseline_sha256': sha256(Path(baseline.__file__)),
            'initializer_sha256': sha256(args.project/'scripts/tpu_model_smoke.py')}
    try:
        import torch
        if not torch.cuda.is_available():
            raise ValueError('A real CUDA baseline smoke is required')
        free,total=torch.cuda.mem_get_info()
        if free < 7.5*1024**3:
            raise ValueError('Need at least 7.5 GiB currently free for this no-update diagnostic; do not start another large run')
        tick=time.monotonic()
        model,transform,caption,init=rt.construct(args.project,args.persist,
            args.persist/'environment_audit/comparison-baseline-initialization.json','cuda')
        baseline.configure(model)
        manifest_path=args.manifests/'source_train.json'
        manifest=json.loads(manifest_path.read_text())
        if manifest.get('role')!='source_train':
            raise ValueError('Smoke uses source train only')
        data=SourceTriplets(manifest,args.images,transform)
        batch=[data[0],data[1]]
        samples={'image':torch.stack([r['image'] for r in batch]).cuda(),
                 'target':torch.stack([r['target'] for r in batch]).cuda(),
                 'text_input':[caption(r['text_input']) for r in batch]}
        model.train()
        loss=sum(baseline.forward(model,samples).values())
        if not torch.isfinite(loss): raise ValueError('Nonfinite baseline loss')
        loss.backward()
        gradients={k:v.grad for k,v in model.named_parameters() if v.grad is not None}
        if not gradients or any(not torch.isfinite(g).all() for g in gradients.values()):
            raise ValueError('Missing/nonfinite baseline gradients')
        if model.negative_tokens.grad is not None or any(p.grad is not None for p in model.visual_encoder.parameters()):
            raise ValueError('Baseline unexpectedly updates negatives or frozen vision encoder')
        for key in ['query_tokens','vision_proj.weight','text_proj.weight']:
            if key not in gradients or not torch.count_nonzero(gradients[key]):
                raise ValueError('No positive-path gradient: '+key)
        model.zero_grad(set_to_none=True)
        model.eval()
        captured={}
        original=baseline.symmetric_infonce
        def capture(query,target,temperature):
            captured.update(query=query,target=target)
            return original(query,target,temperature)
        baseline.symmetric_infonce=capture
        try:
            with torch.no_grad():
                baseline.forward(model,samples)
                q=model.extract_retrieval_compose(samples['image'],samples['text_input'])[:,0,0,:]
                t=model.extract_retrieval_target(samples['target']).permute(0,2,1)
                q_error=(q-captured['query']).abs().max().item()
                t_error=(t-captured['target']).abs().max().item()
                if not torch.allclose(q,captured['query'],atol=1e-6,rtol=1e-6) or not torch.allclose(t,captured['target'],atol=1e-6,rtol=1e-6):
                    raise ValueError('Baseline positive features differ from shared upstream retrieval')
        finally:
            baseline.symmetric_infonce=original
        report.update(passed=True,loss=float(loss.detach().cpu()),finite_gradients=True,
            negative_prompt_gradients=False,frozen_vision_gradients=False,
            query_feature_max_error=q_error,target_feature_max_error=t_error,
            source_sample_ids=[r['uid'] for r in batch],source_manifest_sha256=sha256(manifest_path),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            upstream_commit=init['upstream_commit'],physical_batch_size=2,precision='fp32_cuda_candidate',
            runtime=rt.runtime_inventory('cuda'),memory=rt.memory_inventory('cuda'),elapsed_seconds=time.monotonic()-tick)
    except Exception:
        report['traceback']=traceback.format_exc()
        raise
    finally:
        write_json(output,report)
        print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    main()
