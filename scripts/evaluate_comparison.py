"""Freeze both source-selected models, then evaluate audited FashionIQ val.

No FashionIQ data selects a checkpoint or changes a training configuration.
This is validation retrieval recall, not classification accuracy or official test.
"""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import time
import traceback
from _bootstrap import ROOT
from zsconesep import runtime as rt, baseline
from zsconesep.comparison import matched_configs, matched_provenance
from zsconesep.benchmarks import load_fashioniq
from zsconesep.data import sha256
from zsconesep.io import write_json
from evaluate_model import freeze_selection, aggregate_fashioniq, export_metrics


def immutable_json(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Frozen evaluation inputs changed: '+str(path))
    write_json(path,value)


def checked_state(selection, path):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=False)
    if (state.get('format_version')!=3 or rt.digest(state['provenance'])!=selection['provenance_digest']
        or state['provenance']['manifest_sha256']!=selection['manifest_sha256']
        or state['config'].get('protocol')!='external_source_zero_shot_fashioniq_val_v1'
        or state['provenance'].get('development_only') is not False):
        raise ValueError('Checkpoint is not a screened source-only comparison state')
    for key in ['completed_epoch','selection_metric','value']:
        if state.get(key)!=selection.get(key): raise ValueError('Checkpoint selection mismatch: '+key)
    for key,current in {'trainer_sha256':sha256(ROOT/'scripts/train_comparison.py'),
        'baseline_sha256':sha256(Path(baseline.__file__)),
        'runtime_sha256':sha256(Path(rt.__file__)),
        'initializer_sha256':sha256(ROOT/'scripts/tpu_model_smoke.py'),
        'common_validator_sha256':sha256(ROOT/'scripts/train_source.py')}.items():
        if state['provenance'].get(key)!=current: raise ValueError('Training code changed: '+key)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['persist','baseline-run','conesep-run','fashioniq','audit','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.batch_size<1: raise ValueError('Positive eval batch required')
        audit=json.loads(args.audit.read_text())
        if not audit.get('compatible') or Path(audit['root']).resolve()!=args.fashioniq.resolve():
            raise ValueError('The supplied dataset has not passed this FashionIQ audit')
        collections=[load_fashioniq(args.fashioniq,c) for c in ['dress','shirt','toptee']]
        for relative,record in audit['metadata'].items():
            if sha256(args.fashioniq/relative)!=record['sha256']:
                raise ValueError('Audited evaluation metadata changed: '+relative)
        fingerprints_path=args.audit.parent/'fashioniq-image-fingerprints.json'
        if sha256(fingerprints_path)!=audit['image_fingerprints_sha256']:
            raise ValueError('Audited evaluation image inventory changed')
        fingerprints=json.loads(fingerprints_path.read_text())['fingerprints']
        checked=set()
        for collection in collections:
            for identifier,path in collection['gallery'].items():
                if identifier not in checked and sha256(Path(path))!=fingerprints[identifier]['sha256']:
                    raise ValueError('Audited evaluation image changed: '+identifier)
                checked.add(identifier)
        runs={'baseline':args.baseline_run,'conesep':args.conesep_run}
        report={'metadata_compatible':True,'scope':['FashionIQ/val'],'inference_executed':False,
                'collections':[{k:len(c[k]) for k in ['gallery','queries']} | {'category':c['category']} for c in collections],
                'selected_checkpoints_exist':{name:(root/'selected-checkpoint.json').exists() for name,root in runs.items()}}
        write_json(args.output/'preflight.json',report)
        print(json.dumps(report,indent=2),flush=True)
        if not args.execute: return
        locks=[]
        for root in [args.output,*runs.values()]:
            handle=(root/'.run.lock').open('a')
            try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: raise ValueError('A training/evaluation process is still using '+str(root))
            locks.append(handle)
        # Freeze both selections before either model produces a target score.
        selections={}
        headers={}
        for name,root in runs.items():
            sub=args.output/name
            sub.mkdir(exist_ok=True)
            selection,path=freeze_selection(root/'selected-checkpoint.json',sub)
            if selection.get('method')!=name or selection.get('evaluation_scope')!=['FashionIQ/val']:
                raise ValueError('Wrong method/evaluation scope in selected checkpoint')
            state=checked_state(selection,path)
            if state['config']['method']!=name: raise ValueError('Checkpoint method mismatch')
            if not (root/f"epoch-{state['config']['epochs']-1:03}.json").is_file():
                raise ValueError('Complete the fixed source-only training budget before target evaluation')
            headers[name]={'config':state['config'],'provenance':state['provenance']}
            selections[name]=(selection,path)
            del state
        matched_configs(headers['baseline']['config'],headers['conesep']['config'])
        matched_provenance(headers['baseline']['provenance'],headers['conesep']['provenance'])
        pair={'scope':['FashionIQ/val'],'fashioniq_audit_sha256':sha256(args.audit),
              'evaluation_program_sha256':sha256(Path(__file__)),
              'checkpoints':{name:selection['sha256'] for name,(selection,path) in selections.items()},
              'source_only_selection':True,'evaluation_batch_size':args.batch_size}
        immutable_json(args.output/'frozen-pair.json',pair)
        import torch
        results={}
        for name,(selection,path) in selections.items():
            tick=time.monotonic()
            state=checked_state(selection,path)
            model,transform,caption,init=rt.construct(ROOT,args.persist,args.output/name/'initialization.json','cuda')
            if (state['provenance']['backbone_manifest_sha256']!=sha256(args.persist/'environment_audit/general-backbone-assets.json')
                or state['provenance']['bert']!=init['bert'] or state['provenance']['upstream_commit']!=init['upstream_commit']):
                raise ValueError('Inference general initialization differs from training')
            rt.apply_state(model,state['model'])
            del state
            model.requires_grad_(False)
            reports=[]
            for collection in collections:
                print(f"Frozen {name} inference: {collection['category']}; full gallery={len(collection['gallery'])}",flush=True)
                result=rt.retrieval(model,transform,caption,collection,batch_size=args.batch_size,
                    cache_dir=args.persist/'cache/comparison-gallery-features',model_key=selection['sha256'])
                record={'benchmark':'fashioniq','split':'val','category':collection['category'],
                    'method':name,'checkpoint_sha256':selection['sha256'],'metrics':result['metrics'],
                    'pilot':selection['pilot'],'scope':['FashionIQ/val'],'source_only_selection':True,
                    'gallery_size':len(collection['gallery']),'query_count':len(collection['queries'])}
                reports.append(record)
                export_metrics(args.output/name/collection['category'],record)
                write_json(args.output/name/(collection['category']+'-predictions.json'),result['predictions'])
            results[name]={'benchmark':'fashioniq','split':'val','method':name,'checkpoint_sha256':selection['sha256'],
                           'metrics':aggregate_fashioniq(reports),'categories':reports,
                           'elapsed_seconds':time.monotonic()-tick,'runtime':rt.runtime_inventory('cuda')}
            export_metrics(args.output/name/'overall',results[name])
            del model
            torch.cuda.empty_cache()
        differences={k:results['conesep']['metrics'][k]-results['baseline']['metrics'][k] for k in ['R@10','R@50','average']}
        write_json(args.output/'comparison.json',{'models':results,'conesep_minus_baseline_percentage_points':differences,
            'scope':['FashionIQ/val'],'official_test_results':False,'pilot':selections['baseline'][0]['pilot']})
        print(json.dumps({'models':{name:value['metrics'] for name,value in results.items()},'difference':differences},indent=2),flush=True)
    except Exception:
        write_json(args.output/'failure.json',{'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':
    main()
