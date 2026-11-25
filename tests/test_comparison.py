"""Matched zero-shot comparison guards and numerics; fixtures are not experiments."""
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from zsconesep import baseline, runtime as rt
from zsconesep.comparison import matched_configs, matched_provenance
from zsconesep.data import fingerprint, sha256, validate_source_pair

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import train_comparison
import audit_fashioniq
import prepare_comparison_source
import evaluate_comparison


def configs():
    return [json.loads((ROOT/f'configs/comparison/{name}_pilot.json').read_text()) for name in ['baseline','conesep']]


def source_fixture(root):
    manifests=root/'manifests'; manifests.mkdir()
    images=root/'images';images.mkdir()
    rows=[{'uid':str(i),'reference':f'{2*i:07}','target':f'{2*i+1:07}','modification':'synthetic fixture'} for i in range(12)]
    fps={}
    for i in range(24):
        image=np.random.default_rng(i).integers(0,256,size=(12,12,3),dtype=np.uint8)
        path=images/f'{i:07}.png';Image.fromarray(image).save(path);fps[f'{i:07}']=fingerprint(path)
    base={'schema_version':1,'dataset':'LAION-CIR-Combined','annotation_sha256':'a'*64,
          'seed':42,'requested_val_fraction':.25,'noise':None}
    for role,selected in [('source_train',rows[:9]),('source_val',rows[9:])]:
        (manifests/f'{role}.json').write_text(json.dumps({**base,'role':role,'triplets':selected}))
    (manifests/'integrity.json').write_text(json.dumps({'fingerprints':fps}))
    targets=root/'targets.json'
    targets.write_text(json.dumps({'benchmark':'FashionIQ','split':'val','complete_validation_galleries':True,
                                  'fingerprints':{'fixture-target':fps['0000000']}}))
    return manifests,images,targets


class ComparisonMetadataTests(unittest.TestCase):
    def test_configs_match_budget_but_not_method(self):
        a,b=configs();train_comparison.validate_config(a);train_comparison.validate_config(b)
        matched_configs(a,b)
        for key,value in [('seed',43),('physical_batch_size',4),('epochs',20),('learning_rate',.001),
                          ('source_train_manifest','target_train.json')]:
            with self.assertRaisesRegex(ValueError,'differ'):
                matched_configs(a,{**b,key:value})
        with self.assertRaises(ValueError):
            train_comparison.validate_config({**a,'loss_mode':b['loss_mode']})
        with self.assertRaises(ValueError):
            train_comparison.validate_config({**b,'target_data_access_during_training':True})

    def test_provenance_mismatch_cannot_be_reported_as_a_fair_comparison(self):
        keys=['manifest_sha256','source_image_sha256','upstream_commit','initializer_sha256','trainer_sha256',
              'runtime_sha256','baseline_sha256','common_validator_sha256','backbone_manifest_sha256','bert',
              'preprocess','contamination_screening','contamination_review_sha256','evaluation_scope']
        a={k:'fixture' for k in keys}
        a.update(contamination_screening='conservative_exclusions_applied',evaluation_scope=['FashionIQ/val'])
        matched_provenance(a,copy.deepcopy(a))
        for key in keys:
            with self.assertRaises(ValueError):
                matched_provenance(a,{**a,key:'changed'})

    def test_image_only_exclusions_freeze_shared_disjoint_source_splits(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);manifests,images,targets=source_fixture(root);output=root/'screened'
            original={role:sha256(manifests/f'{role}.json') for role in ['source_train','source_val']}
            prepare_comparison_source.prepare(manifests,images,targets,output)
            train,val=[json.loads((output/f'{role}.json').read_text()) for role in ['source_train','source_val']]
            validate_source_pair(train,val)
            self.assertFalse(any(r[k]=='0000000' for m in [train,val] for r in m['triplets'] for k in ['reference','target']))
            review=json.loads((output/'contamination-review.json').read_text())
            self.assertGreaterEqual(review['removed_triplets'],1)
            self.assertEqual(review['scope'],['FashionIQ/val'])
            screen=json.loads((output/'image-screen.json').read_text())
            self.assertFalse(screen['near_candidates_are_confirmed_duplicates'])
            self.assertNotIn('captions',screen)
            self.assertEqual(original,{role:sha256(manifests/f'{role}.json') for role in original})
            smoke={'passed':True,'baseline_sha256':sha256(Path(baseline.__file__)),
                   'initializer_sha256':sha256(ROOT/'scripts/tpu_model_smoke.py')}
            (root/'environment_audit').mkdir()
            (root/'environment_audit/comparison-baseline-smoke.json').write_text(json.dumps(smoke))
            args=types.SimpleNamespace(config=ROOT/'configs/comparison/baseline_pilot.json',manifests=output,
                                       images=images,project=ROOT,persist=root)
            with patch.object(rt,'check_smoke',return_value={'passed':True}):
                _,_,_,report=train_comparison.preflight(args)
            self.assertEqual(report['blockers'],[])
            self.assertFalse(report['development_only'])
            # A byte mutation is rejected before training can begin.
            with (images/f"{train['triplets'][0]['reference']}.png").open('ab') as stream: stream.write(b'changed')
            with patch.object(rt,'check_smoke',return_value={'passed':True}),self.assertRaisesRegex(ValueError,'Source image differs'):
                train_comparison.preflight(args)

    def test_auditor_requires_official_metadata_and_full_decodable_gallery(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'data';root.mkdir()
            for folder in ['captions','image_splits','images']:(root/folder).mkdir()
            refs={}
            for name in ['ref','target','unused']:Image.new('RGB',(4,5)).save(root/f'images/{name}.png')
            for cat in ['dress','shirt','toptee']:
                for relative,value in [(f'image_splits/split.{cat}.val.json',['ref','target','unused']),
                    (f'captions/cap.{cat}.val.json',[{'candidate':'ref','target':'target','captions':['blue','long']}])]:
                    refs[relative]=json.dumps(value).encode();(root/relative).write_bytes(refs[relative])
                (root/f'captions/correction_dict_{cat}.json').write_text('{}')
            def git(args,**kw):
                if args[1]=='rev-parse':return 'f'*40
                if args[1]=='remote':return 'https://github.com/XiaoxiaoGuo/fashion-iq.git'
                return refs[args[-1].split(':',1)[1]]
            output=Path(tmp)/'audit'
            with patch.object(audit_fashioniq.subprocess,'check_output',side_effect=git):
                self.assertTrue(audit_fashioniq.audit(root,root,output)['compatible'])
                altered=[{'candidate':'ref','target':'target','captions':['modified','long']}]
                (root/'captions/cap.dress.val.json').write_text(json.dumps(altered))
                self.assertFalse(audit_fashioniq.audit(root,root,output)['compatible'])
                (root/'captions/cap.dress.val.json').write_bytes(refs['captions/cap.dress.val.json'])
                (root/'images/unused.png').unlink()
                self.assertFalse(audit_fashioniq.audit(root,root,output)['compatible'])

    def test_frozen_pair_cannot_switch_checkpoints_after_target_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frozen.json'
            evaluate_comparison.immutable_json(path,{'baseline':'a','conesep':'b'})
            evaluate_comparison.immutable_json(path,{'baseline':'a','conesep':'b'})
            with self.assertRaises(ValueError):
                evaluate_comparison.immutable_json(path,{'baseline':'different','conesep':'b'})


@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch unavailable; run numerical tests on server CPU')
class BaselineNumericalTests(unittest.TestCase):
    def test_plain_contrastive_loss_has_expected_value_gradients_and_shapes(self):
        import torch
        q=torch.eye(2,requires_grad=True)
        t=torch.eye(2).unsqueeze(1).requires_grad_()
        loss=baseline.symmetric_infonce(q,t,.5)
        self.assertAlmostEqual(float(loss),math.log1p(math.exp(-2)),places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all() and torch.count_nonzero(q.grad))
        self.assertTrue(torch.isfinite(t.grad).all() and torch.count_nonzero(t.grad))
        self.assertGreater(float(baseline.symmetric_infonce(q,t.flip(0),.5)),float(loss))
        with self.assertRaises(ValueError):baseline.symmetric_infonce(q[:1],t[:1],.5)

    def test_baseline_has_only_two_positive_bert_paths_and_no_conesep_losses(self):
        import torch
        class Tokens:
            def __init__(self):
                self.input_ids=torch.tensor([[1],[2]])
                self.attention_mask=torch.ones(2,1,dtype=torch.long)
            def to(self,device):
                self.input_ids=self.input_ids.to(device);self.attention_mask=self.attention_mask.to(device);return self
        class Bert(torch.nn.Module):
            def __init__(self):super().__init__();self.proj=torch.nn.Linear(4,4);self.calls=0
            def forward(self,ids=None,*,query_embeds,encoder_hidden_states,**kwargs):
                self.calls+=1
                hidden=self.proj(query_embeds+encoder_hidden_states[:,None,:])
                if ids is not None:
                    hidden=torch.cat([hidden,self.proj(encoder_hidden_states[:,None,:]+ids.float()[:,:,None])],dim=1)
                return types.SimpleNamespace(last_hidden_state=hidden)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.visual_encoder=torch.nn.Linear(4,4);self.visual_encoder.requires_grad_(False)
                self.ln_vision=torch.nn.LayerNorm(4);self.query_tokens=torch.nn.Parameter(torch.randn(1,32,4))
                self.negative_tokens=torch.nn.Parameter(torch.randn(1,32,4))
                self.Qformer=torch.nn.Module();self.Qformer.bert=Bert()
                self.text_proj=torch.nn.Linear(4,3);self.vision_proj=torch.nn.Linear(4,3)
                self.max_txt_len=32;self.temp=.07;self.tokenizer=lambda *a,**kw:Tokens()
            def forward(self,*a,**kw):raise AssertionError('ConeSep forward must not be called')
        model=baseline.configure(Model())
        samples={'image':torch.randn(2,4),'target':torch.randn(2,4),'text_input':['a','b']}
        losses=baseline.forward(model,samples)
        self.assertEqual(set(losses),{'loss_infonce'})
        sum(losses.values()).backward()
        self.assertEqual(model.Qformer.bert.calls,2)
        self.assertIsNone(model.negative_tokens.grad)
        self.assertTrue(all(p.grad is None for p in model.visual_encoder.parameters()))
        self.assertIsNotNone(model.text_proj.weight.grad)
        self.assertIsNotNone(model.vision_proj.weight.grad)


@unittest.skipUnless(os.environ.get('CONESEP_TEST_CUDA')=='1' and importlib.util.find_spec('torch'),
                     'Opt-in tiny CUDA trainer/checkpoint test requires server')
class ComparisonTrainerReplayTests(unittest.TestCase):
    def exercise(self,method):
        import torch
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.visual_encoder=torch.nn.Linear(3,3);self.visual_encoder.requires_grad_(False)
                self.head=torch.nn.Sequential(torch.nn.Linear(3,3),torch.nn.Dropout(.3))
                self.negative_tokens=torch.nn.Parameter(torch.zeros(1,32,3));self.phases=[]
            def positive_loss(self,samples):return {'loss_fixture':self.head(self.visual_encoder(samples['image'])).square().mean()}
            def forward(self,samples,device,warmup,*args):
                self.phases.append(warmup);return self.positive_loss(samples)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);manifests,images,targets=source_fixture(root)
            output=root/'run';output.mkdir()
            audit=root/'environment_audit';audit.mkdir()
            (audit/'general-backbone-assets.json').write_text('{}')
            (manifests/'contamination-review.json').write_text('{"fixture":true}')
            cfg=json.loads((ROOT/f'configs/comparison/{method}_pilot.json').read_text())
            train,val=[json.loads((manifests/f'{role}.json').read_text()) for role in ['source_train','source_val']]
            args=types.SimpleNamespace(project=ROOT,persist=root,images=images,manifests=manifests,output=output,resume=False)
            report={'blockers':[],'used_train':len(train['triplets']),
                'manifest_sha256':{role:sha256(manifests/f'{role}.json') for role in ['source_train','source_val']},
                'contamination_screening':'conservative_exclusions_applied','development_only':False,'benchmark_evaluation_allowed':True}
            models=[]
            def construct(*args):
                model=Model().cuda();models.append(model)
                transform=lambda image:torch.tensor(np.asarray(image,dtype=np.float32).mean((0,1))/255)
                init={'upstream_commit':'fixture','bert':{},'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
                return model,transform,lambda text:text,init
            def retrieval(model,transform,caption,collection,**kwargs):
                self.assertEqual(collection['benchmark'],'source')
                self.assertEqual(collection['split'],'source_val')
                return {'metrics':{'R@10':float(model.epoch)}}
            with patch.object(rt,'construct',side_effect=construct),patch.object(rt,'retrieval',side_effect=retrieval), \
                 patch.object(baseline,'forward',side_effect=lambda model,samples:model.positive_loss(samples)):
                train_comparison.train_run(args,cfg,train,val,report)
                selection=json.loads((output/'selected-checkpoint.json').read_text())
                self.assertEqual(selection['method'],method)
                self.assertFalse(selection['development_only'])
                state=torch.load(output/'latest.pt',map_location='cpu',weights_only=False)
                self.assertEqual(state['completed_epoch'],3)
                self.assertEqual(state['global_step'],16)
                self.assertEqual(state['provenance']['contamination_screening'],'conservative_exclusions_applied')
                if method=='baseline':
                    self.assertEqual(models[0].phases,[])
                    self.assertFalse(models[0].negative_tokens.requires_grad)
                else:self.assertEqual(models[0].phases,[True]*8+[False]*8)
                # Resuming an already complete source budget performs no new updates.
                previous=sha256(output/'latest.pt');args.resume=True
                train_comparison.train_run(args,cfg,train,val,report)
                self.assertEqual(sha256(output/'latest.pt'),previous)
    def test_baseline_training_and_resume_use_source_only(self):self.exercise('baseline')
    def test_conesep_training_keeps_two_nbl_epochs_and_btu_then_resumes(self):self.exercise('conesep')
