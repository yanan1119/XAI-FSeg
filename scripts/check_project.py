"""Validate source syntax, serialized configs and core imports; does not train."""
from pathlib import Path
import argparse, ast, importlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--static-only', action='store_true')
    args = parser.parse_args()
    checked = {'python': 0, 'json': 0, 'yaml': 0}
    errors = []
    import yaml
    for p in sorted(ROOT.rglob('*')):
        if any(x in {'.git','.venv','__pycache__','results','logs','checkpoints','work','output'} for x in p.relative_to(ROOT).parts):
            continue
        if not p.is_file(): continue
        try:
            if p.suffix == '.py': ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p)); checked['python'] += 1
            elif p.suffix == '.json': json.loads(p.read_text(encoding='utf-8-sig')); checked['json'] += 1
            elif p.suffix in {'.yaml','.yml'}: yaml.safe_load(p.read_text(encoding='utf-8-sig')); checked['yaml'] += 1
        except Exception as exc: errors.append(f'{p.relative_to(ROOT)}: {exc}')
    imported=[]
    if not args.static_only:
        for name in ['models', 'metrics', 'data.datasets.base_dataset', 'trainer', 'protocol_trainer', 'dataset_protocol', 'experiments.evidence_runner']:
            try: importlib.import_module(name); imported.append(name)
            except Exception as exc: errors.append(f'import {name}: {exc}')
    print(json.dumps(dict(checked=checked, imported=imported, errors=errors), ensure_ascii=False, indent=2))
    return int(bool(errors))
if __name__ == '__main__': raise SystemExit(main())
