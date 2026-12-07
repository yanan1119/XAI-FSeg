"""Create a source-only archive outside the repository."""
from pathlib import Path
import argparse, hashlib, re, zipfile
ROOT=Path(__file__).resolve().parents[1]
BLOCKED={'.git','.venv','venv','__pycache__','.pytest_cache','results','logs','checkpoints','runs','output','outputs','work','working_artifacts','best_configs','local_records','run_records','artifacts','build','dist','.idea','.vscode'}
ALLOWED={'.py','.yaml','.yml','.md','.txt','.ps1','.bat','.sh','.slurm','.cu','.cpp','.h','.cuh','.toml','.cfg','.ini'}
def source_files():
    for p in sorted(ROOT.rglob('*')):
        rel=p.relative_to(ROOT)
        if any(x in BLOCKED for x in rel.parts) or not p.is_file(): continue
        if rel.parts[0]=='data' and len(rel.parts)>1 and rel.parts[1] not in {'datasets','README.md','__init__.py'}: continue
        if p.name in {'.env','id_rsa','id_ed25519'} or p.suffix in {'.pem','.key'} or p.name.startswith('.env.'):
            raise ValueError(f'Possible private file: {rel}')
        allowed=p.suffix.lower() in ALLOWED or p.name in {'.gitignore','.gitattributes','.editorconfig','LICENSE'} or (p.suffix.lower() in {'.json','.csv'} and 'dataset_manifests' in rel.parts)
        if not allowed: continue
        if p.stat().st_size>20*1024**2: raise ValueError(f'Unexpected large source file: {rel}')
        yield p

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args()
    output=args.output.resolve()
    if output==ROOT or ROOT in output.parents: raise ValueError('ZIP must be outside project')
    if output.exists(): raise FileExistsError(output)
    files=list(source_files());output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,(Path(ROOT.name)/p.relative_to(ROOT)).as_posix())
    with zipfile.ZipFile(output) as z:
        bad=z.testzip()
        if bad:raise RuntimeError(f'Corrupt ZIP member: {bad}')
        assert len(z.namelist())==len(files)
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    print(f'{output}\nfiles={len(files)} bytes={output.stat().st_size}\nsha256={digest}')
if __name__=='__main__':main()
