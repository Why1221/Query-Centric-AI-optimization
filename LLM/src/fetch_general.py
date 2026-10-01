"""Prepare a seeded UltraFeedback instruction subset, without copying completions."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-file',type=Path,default=Path(__file__).resolve().parents[1]/'data/benchmarks/general_ultrafeedback_test.json')
    parser.add_argument('--count',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--revision',default='main',help='Use a dataset commit for a fixed download')
    args=parser.parse_args()
    if args.output_file.exists():
        parser.error('Output exists; choose another path')
    if args.count<1:
        parser.error('Count must be positive')
    from datasets import load_dataset
    from huggingface_hub import HfApi
    commit=HfApi().dataset_info('openbmb/UltraFeedback',revision=args.revision).sha
    data=load_dataset('openbmb/UltraFeedback',split='train',revision=commit)
    if args.count>len(data):
        parser.error('Count exceeds dataset size')
    indices=random.Random(args.seed).sample(range(len(data)),args.count)
    records=[dict(id=f'ultrafeedback_{i}',task='general',prompt=data[i]['instruction']) for i in indices]
    args.output_file.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(records,ensure_ascii=False,indent=2)+'\n'
    args.output_file.write_text(payload)
    args.output_file.with_suffix('.manifest.json').write_text(json.dumps(dict(
        dataset='openbmb/UltraFeedback',revision=commit,split='train',seed=args.seed,indices=indices,
        sha256=hashlib.sha256(payload.encode()).hexdigest(),
        note='New deterministic subset; not asserted identical to historical paper prompt IDs'),indent=2)+'\n')
    print(args.output_file)


if __name__=='__main__':
    main()
