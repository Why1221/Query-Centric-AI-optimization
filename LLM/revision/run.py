"""Evaluate fixed scored pools on CPU. No candidate generation or new RM calls."""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TOKENIZERS_PARALLELISM']='false'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='4'
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import core


def evaluate(scores,quality,picks,calls,pipeline):
    vectors=core.metric_vectors(scores,quality,picks,calls)
    metrics={key:float(value.mean()) for key,value in vectors.items()}
    row=np.arange(len(scores))
    best=np.argmax(scores,axis=1)
    if pipeline in ('math','code'):
        eligible=quality[row,best]==1
        metrics['full_rm_correct_prompts']=int(eligible.sum())
        metrics['correctness_retention']=float((quality[row,picks][eligible]==1).mean()) if eligible.any() else float('nan')
    else:
        denominator=abs(float(scores[row,best].mean()))
        metrics['rm_mean_relative_difference_pct']=100*abs(float(scores[row,picks].mean()-scores[row,best].mean()))/denominator if denominator else float('nan')
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'data_unified')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/proxy.csv')
    parser.add_argument('--models',nargs='+',default=['qwen3_8b_nothink','llama31_8b','mistral7b_v03','qwen3_32b_nothink'])
    parser.add_argument('--pipelines',nargs='+',choices=['math','code','general'],default=['math','code','general'])
    parser.add_argument('--predictors',nargs='+',choices=['dt','ridge','xgb'],default=['dt'])
    parser.add_argument('--representations',nargs='+',choices=['structural','minilm','nomic'],default=['structural'])
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--refit',action='store_true',help='Resplit/refit per repeat, without regenerating responses')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('Use a positive repeat count')
    config={(r['model'],r['pipeline']):r for r in csv.DictReader(args.config.open())}
    for model in args.models:
        for pipeline in args.pipelines:
            if (model,pipeline) not in config:
                parser.error(f'No config for {model}/{pipeline}')
            if not (args.data_root/model/(pipeline+'.json')).is_file():
                parser.error(f'Missing scored pool: {model}/{pipeline}; follow ../README.md')
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(status='running',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  versions={p:importlib.metadata.version(p) for p in ['numpy','scikit-learn','pandas']},
                  cpu_threads=4,pools=[],config_sha256=core.sha256(args.config),
                  refit=args.refit,prompt_generation=False,score_dtype='float32',tie_breaking='lowest original candidate ID')
    manifest['source_sha256']={str(p.relative_to(ROOT)):core.sha256(p)
        for p in [*Path(__file__).parent.glob('*.py'),ROOT/'src/auto_adaptive_layer.py',ROOT/'src/fast_feature_extractor.py']}
    if any(name!='structural' for name in args.representations):
        import torch
        torch.set_num_interop_threads(1)
        manifest['versions'].update({p:importlib.metadata.version(p) for p in ['torch','transformers','huggingface-hub']})
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    results=[];curves=[];encoders={}
    with threadpool_limits(limits=4):
        for model in args.models:
            for pipeline in args.pipelines:
                path=args.data_root/model/(pipeline+'.json')
                xstruct,scores,quality,metadata=core.load_pool(path)
                manifest['pools'].append(metadata)
                cfg=config[model,pipeline]
                n,width=scores.shape
                if pipeline in ('math','code') and not np.isin(quality,[0,1]).all():
                    raise ValueError('Math/Code accuracy must be binary correctness')
                if pipeline=='general' and not np.array_equal(scores,quality):
                    raise ValueError('General uses the same operational RM for score and reported utility')
                ntrain=round(n*float(cfg['train_ratio']))
                if not 0<ntrain<n:
                    raise ValueError('Pool is too small for the configured split')
                depth=None if cfg['max_depth'] in ('unlimited','0','') else int(cfg['max_depth'])
                for representation in args.representations:
                    feature_meta=dict(feature_seconds=metadata['feature_seconds'],model_load_seconds=0.)
                    if representation=='structural':
                        x=xstruct
                    else:
                        from encoders import Encoder,FullTextEncoder
                        if representation not in encoders:
                            encoders[representation]=(Encoder() if representation=='minilm' else FullTextEncoder())
                        data=json.loads(path.read_text())
                        texts,ids=core.unique_texts([r['text'] for p in data for r in p['responses']])
                        encoded,feature_meta=encoders[representation].encode(texts,model+'/'+pipeline)
                        feature_meta.pop('token_lengths',None)
                        feature_meta['feature_seconds']=feature_meta.get('feature_seconds',feature_meta.get('cold_feature_seconds'))
                        x=encoded[ids].reshape(n,width,-1)
                    for repeat in range(args.repeats):
                        seed=42+repeat if args.refit else 42
                        perm=np.random.default_rng(seed).permutation(n)
                        train=np.sort(perm[:ntrain]);test=np.sort(perm[ntrain:])
                        st,qt=scores[test],quality[test]
                        base=dict(model=model,pipeline=pipeline,representation=representation,repeat=repeat,split_seed=seed,
                                  train_prompts=ntrain,test_prompts=len(test),**feature_meta)
                        for predictor in args.predictors:
                            reg=core.make_regressor(predictor,depth)
                            start=time.perf_counter()
                            reg.fit(x[train].reshape(-1,x.shape[-1]),scores[train].ravel())
                            fit=time.perf_counter()-start
                            start=time.perf_counter()
                            pred=reg.predict(x.reshape(-1,x.shape[-1])).reshape(n,width)
                            predtime=time.perf_counter()-start
                            std,tau,gate=core.calibrate(pred,scores,train,pipeline,cfg)
                            picks,calls,branches,pruned=core.pm_select(pred[test],st,std,tau,gate,repeat)
                            tag=f'{model}_{pipeline}_{representation}_{predictor}_{repeat}'
                            np.savez_compressed(out/(tag+'.npz'),train_ids=train,test_ids=test,predictions=pred,
                                                selected_ids=picks,rm_calls=calls,branches=branches,best_pruned=pruned,
                                                std_threshold=std,tau=tau,gate=gate)
                            policies=[('pm',picks,calls),('full_rm',np.argmax(st,axis=1),np.full(len(test),width))]
                            aqp,aqpcalls=core.replay_eq4(st,repeat)
                            policies.append(('sampling_stop',aqp,aqpcalls))
                            sample,samplecalls=core.uniform_budget(st,int(calls.sum()),repeat)
                            policies.append(('sampling_matched_inference',sample,samplecalls))
                            for name,chosen,charged in policies:
                                training=ntrain*width if name=='pm' else 0
                                # Non-PM rows are test-only baselines, not training-inclusive comparisons.
                                denominator=n*width if name=='pm' else len(test)*width
                                results.append(dict(**base,predictor=predictor,method=name,
                                    fit_seconds=fit if name=='pm' else 0.,predict_seconds=predtime if name=='pm' else 0.,
                                    rm_call_fraction=(training+int(charged.sum()))/denominator,
                                    cost_scope='training+test' if name=='pm' else 'test',
                                    rmse=float(np.sqrt(np.mean((pred[test]-st)**2))),
                                    **evaluate(st,qt,chosen,charged,pipeline)))
                        for point in core.rmk_curve(st,qt,repeat):
                            curves.append(dict(model=model,pipeline=pipeline,representation=representation,
                                               repeat=repeat,population='test',**point))
                # Original plots sample all prompts; never silently pair this population with PM.
                for repeat in range(args.repeats):
                    for point in core.rmk_curve(scores,quality,repeat):
                        curves.append(dict(model=model,pipeline=pipeline,representation='none',
                                           repeat=repeat,population='all',**point))
                pd.DataFrame(results).to_csv(out/'runs.csv',index=False)
                pd.DataFrame(curves).to_csv(out/'sampling_curves.csv',index=False)
                save()
                print(f'{model}/{pipeline}: complete',flush=True)
    manifest['status']='complete'
    save()


if __name__=='__main__':
    main()
