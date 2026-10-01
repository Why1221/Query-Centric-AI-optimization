"""Measure fresh CPU feature extraction on the same texts, excluding model loading."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from fast_feature_extractor import FastFeatureExtractor
from evaluation import unique_texts,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--representations',nargs='+',choices=['structural','minilm','nomic'],default=['structural','minilm','nomic'])
    parser.add_argument('--count',type=int,default=128)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if min(args.count,args.repeats)<1:
        parser.error('Count and repeats must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    data=json.loads(args.input.read_text())
    unique,_=unique_texts([r['text'] for p in data for r in p['responses']])
    ids=np.sort(np.random.default_rng(20260908).choice(len(unique),min(args.count,len(unique)),replace=False))
    texts=[unique[i] for i in ids]
    encoders={};loads={};records=[]
    if any(name!='structural' for name in args.representations):
        import torch
        torch.set_num_interop_threads(1)
    for name in args.representations:
        if name=='structural':
            encoders[name]=FastFeatureExtractor();loads[name]=0.
        else:
            from encoders import Encoder,FullTextEncoder
            encoders[name]=Encoder() if name=='minilm' else FullTextEncoder()
            loads[name]=encoders[name].load_seconds
    for name,encoder in encoders.items():
        if name!='structural':
            encoder.encode(['A fixed warmup response.'],'warmup')
    reference={}
    with threadpool_limits(limits=4):
        for repeat in range(args.repeats):
            order=args.representations[repeat%len(args.representations):]+args.representations[:repeat%len(args.representations)]
            for name in order:
                start=time.perf_counter()
                values=(encoders[name].extract_batch(texts) if name=='structural' else encoders[name].encode(texts,'timing')[0])
                elapsed=time.perf_counter()-start
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite features')
                if name in reference:
                    np.testing.assert_allclose(values,reference[name],rtol=1e-5,atol=1e-6)
                else:
                    reference[name]=values
                records.append(dict(representation=name,repeat=repeat,texts=len(texts),seconds=elapsed))
    frame=pd.DataFrame(records)
    frame.to_csv(args.output/'timing_runs.csv',index=False)
    frame.groupby('representation').seconds.agg(['min','median','max']).to_csv(args.output/'timing_summary.csv')
    (args.output/'manifest.json').write_text(json.dumps(dict(status='complete',input_sha256=sha256(args.input),
        unique_text_ids=ids.tolist(),model_load_seconds=loads,cpu_threads=4,
        scope='fresh extraction and tokenization; excludes model loading, file I/O, generation and RM scoring'),indent=2)+'\n')


if __name__=='__main__':
    main()
