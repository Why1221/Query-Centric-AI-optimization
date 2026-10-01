"""Audit publication files and optionally build a source-only ZIP archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={'data','data_unified','models','results','outputs','logs','cache','.cache',
          'final_results','__pycache__','.ipynb_checkpoints','.git','venv'}
SUFFIXES={'.py','.sh','.md','.txt','.json','.csv','.sql','.ipynb','.yml','.yaml'}
ROOT_FILES={'README.md','LICENSE','.gitignore','.gitattributes','requirements.txt','SOURCE_PROVENANCE.json','RELEASE_MANIFEST.json'}


def publishable(relative):
    parts=relative.parts
    if any(p in EXCLUDED or p.startswith('.venv') or ':' in p for p in parts):
        return False
    if relative.name in {'.gitignore','.gitattributes'}:
        return True
    if len(parts)==1:
        return relative.name in ROOT_FILES
    if parts[0] not in {'TPC-DS','LLM','tools','tests'}:
        return False
    if parts[:2]==('TPC-DS','db'):
        return relative.name in {'README.md','schema.sql','load.sql'}
    if parts[:2]==('TPC-DS','tpc-ds'):
        return relative.suffix in {'.sql','.md'}
    if relative.suffix=='.csv':
        return 'configs' in parts
    return relative.suffix in SUFFIXES and not relative.name.startswith('.')


def selected_files():
    files=[]
    for path in sorted(ROOT.rglob('*')):
        rel=path.relative_to(ROOT)
        if rel==Path('RELEASE_MANIFEST.json'):
            continue  # Regenerate the release manifest rather than embedding its previous version.
        if not path.is_file() or not publishable(rel):
            continue
        if path.is_symlink():
            raise ValueError(f'Refusing publication symlink: {rel}')
        if path.stat().st_size>1024*1024:
            raise ValueError(f'Publication file exceeds 1 MiB: {rel}')
        text=path.read_text(encoding='utf-8')
        # Report paths only, never echo a potentially sensitive match.
        if re.search(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY)',text):
            raise ValueError(f'Possible credential in {rel}; review manually')
        if re.search(r'/home/[A-Za-z0-9_.-]+/|/mnt/[a-z]/' + r'Users/',text):
            raise ValueError(f'Private workstation path in {rel}')
        if path.suffix=='.ipynb':
            nb=json.loads(text)
            if any(c.get('outputs') or c.get('execution_count') is not None for c in nb['cells']):
                raise ValueError(f'Notebook has saved output: {rel}')
        files.append(path)
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Create a new ZIP. Omit to audit only.')
    parser.add_argument('--check-tree',action='store_true',help='Require every file outside .git to be suitable for direct upload')
    args=parser.parse_args()
    files=selected_files()
    if args.check_tree:
        unexpected=[]
        for path in ROOT.rglob('*'):
            relative=path.relative_to(ROOT)
            if '.git' in relative.parts:
                continue
            if path.is_symlink() or (path.is_file() and not publishable(relative)):
                unexpected.append(str(relative))
        if unexpected:
            raise ValueError(f'Files must be removed or moved before uploading the whole directory: {unexpected}')
    if (ROOT/'.git').exists():
        tracked=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().split('\0')
        unexpected=[p for p in tracked if p and not publishable(Path(p))]
        if unexpected:
            raise ValueError(f'Git already tracks excluded files: {unexpected}. Ignore rules do not untrack files.')
    manifest={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(args.output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path,'AdaptiveLayer/'+str(path.relative_to(ROOT)))
            archive.writestr('AdaptiveLayer/RELEASE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
        print(f'Created {args.output}: {args.output.stat().st_size/1024:.1f} KiB compressed')
    print(f'Publication set: {len(files)} files, {sum(r["bytes"] for r in manifest.values())/1024:.1f} KiB uncompressed')
    print('Audit complete. Review the contents before publishing; automated checks are not a complete privacy audit.')


if __name__=='__main__':
    main()
