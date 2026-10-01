"""Download pinned optional encoders. No model is executed by this command."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]/'models/revision'
MODELS={
    'minilm':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41','all-MiniLM-L6-v2'),
    'nomic':('nomic-ai/nomic-embed-text-v1.5','e5cf08aadaa33385f5990def41f7a23405aec398','nomic-embed-text-v1.5'),
}
CODE_REVISION='7710840340a098cfb869c4f65e87cf2b1b70caca'
CODE_HASHES={
    'configuration_hf_nomic_bert.py':'f7871694b8de3d3df4ac6640313d5799ce323261a0fb90c5cc567ecc34a0039e',
    'modeling_hf_nomic_bert.py':'3b24a366c4cc31b869466ccfb7bbb8879e138c97f8de06c83d4fa1e31a21f149',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    args=parser.parse_args()
    from huggingface_hub import snapshot_download,hf_hub_download
    for name in args.models:
        repo,revision,directory=MODELS[name]
        snapshot_download(repo,revision=revision,local_dir=ROOT/directory,
                          allow_patterns=['*.json','*.txt','model.safetensors','LICENSE*','README.md'])
        if name=='nomic':
            target=ROOT/'nomic_cpu_code'
            target.mkdir(parents=True,exist_ok=True)
            for filename,expected in CODE_HASHES.items():
                path=Path(hf_hub_download('nomic-ai/nomic-bert-2048',filename,revision=CODE_REVISION))
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                if digest!=expected:
                    raise ValueError(f'Unexpected upstream code hash: {filename}')
                if (target/filename).exists() and (target/filename).read_bytes()!=path.read_bytes():
                    raise ValueError(f'Refusing to overwrite changed code: {target/filename}')
                shutil.copyfile(path,target/filename)
        (ROOT/directory/'artifact_revision.json').write_text(json.dumps(dict(
            repository=repo,revision=revision,code_revision=CODE_REVISION if name=='nomic' else None),indent=2)+'\n')
    print('Downloaded under LLM/models/, excluded from publication. Review Nomic Python code before running it.')


if __name__=='__main__':
    main()
