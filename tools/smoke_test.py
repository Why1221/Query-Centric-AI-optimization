"""Run CPU checks with synthetic data; no downloads or GPU are required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    subprocess.run([sys.executable,str(ROOT/'tests/test_kernels.py')],check=True)
    with tempfile.TemporaryDirectory(prefix='adaptivelayer-smoke-') as tmp:
        base=Path(tmp)
        folder=base/'data_unified/qwen3_8b_nothink'
        folder.mkdir(parents=True)
        for task in ['math','code','general']:
            pool=[]
            for i in range(40):
                responses=[]
                for j in range(32):
                    score=float((i*7+j)%17)
                    responses.append(dict(text=f'Answer {j}: '+('step. '*(j+1)),score=score,
                                          accuracy=score if task=='general' else int(score>8)))
                pool.append(dict(prompt=f'Synthetic {task} prompt {i}',responses=responses))
            (folder/(task+'.json')).write_text(json.dumps(pool))
        subprocess.run([sys.executable,str(ROOT/'LLM/revision/run.py'),'--data-root',str(base/'data_unified'),
                        '--models','qwen3_8b_nothink','--predictors','dt','ridge','--output',str(base/'results')],check=True)
        manifest=json.loads((base/'results/manifest.json').read_text())
        assert manifest['status']=='complete' and len(manifest['pools'])==3
    print('Offline checks passed. Synthetic data are not paper results.')


if __name__=='__main__':
    main()
