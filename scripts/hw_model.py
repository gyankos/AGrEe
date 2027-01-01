"""The trained hardware model as ONE file: the machine constants in use (calibrated, or adapted), the extraction rules, and the ledger of causes tested.
It is the checkpoint an adaptation continues from, and what run times are later estimated with: `HW_MODEL=file mise run hw <stages>`."""
import json
from pathlib import Path

SCHEMA = 'agree.hw_model/1'


def _newest(folder, pattern):
    found = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def pack(out, model, commit, dynamorio=None):
    """-> the path of hw_model_<machine>.json written in the run folder, or None when the folder has no constants"""
    out = Path(out); calibrated = _newest(out, f'machine_constants_{model}_*[0-9].json'); refined = _newest(out / 'adapt', f'machine_constants_refined_{model}_*.json')
    if calibrated is None: return None
    use = refined if refined and refined.stat().st_mtime >= calibrated.stat().st_mtime else calibrated
    rules = out / 'adapt' / 'extraction_rules.json'; ledger = out / 'adapt' / f'hypotheses_{model}.json'
    read = lambda p: json.loads(p.read_text()) if p.exists() else None
    doc = dict(schema=SCHEMA, machine=model, commit=commit, dynamorio=dynamorio, adapted=use is refined, constants=read(use),
               rules=read(rules) if use is refined else None, ledger=read(ledger))
    path = out / f'hw_model_{model}.json'; path.write_text(json.dumps(doc, indent=1))
    return path


def unpack(source, out, model):
    """lays the model out as the run folder the stages read"""
    doc = json.loads(Path(source).read_text())
    if doc.get('schema') != SCHEMA: raise SystemExit(f'{source}: not a hardware model ({SCHEMA})')
    if doc['machine'] != model: raise SystemExit(f"{source} describes {doc['machine']}, this computer is {model}: its timings would not be comparable")
    out = Path(out); (out / 'adapt').mkdir(parents=True, exist_ok=True)
    write = lambda p, x: p.write_text(json.dumps(x, indent=1))
    write(out / f'machine_constants_{model}_0.json', doc['constants'])
    if doc['adapted']: write(out / 'adapt' / f'machine_constants_refined_{model}_0.json', doc['constants'])
    if doc['rules']: write(out / 'adapt' / 'extraction_rules.json', doc['rules'])
    if doc['ledger']: write(out / 'adapt' / f'hypotheses_{model}.json', doc['ledger'])
