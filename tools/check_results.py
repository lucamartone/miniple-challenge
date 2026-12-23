"""Check archived Track A metrics against the comparison table (standard library only)."""
import csv
import hashlib
import json
from pathlib import Path
from math import isclose

root = Path(__file__).resolve().parents[1]
for entry in (root / 'EVIDENCE.sha256').read_text().splitlines():
    digest, path = entry.split('  ', 1)
    if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
        raise ValueError(path)

models = ['baseline', 'mlp3328', 'mlp3584', 'gated-bigram', 'nonuniform-mlp']
tasks = ['hellaswag', 'piqa', 'arc_easy', 'arc_challenge']
with (root / 'comparison.csv').open(newline='') as stream:
    rows = list(csv.reader(stream))[1:]
if len(rows) != len(models):
    raise ValueError('Expected five model rows')
for model, row in zip(models, rows):
    folder = root / 'experiments' / model
    if model == 'mlp3328':
        print(model, 'summary only, no raw evaluation')
        continue
    val = json.loads((folder / 'validation.json').read_text())
    bench = json.loads((folder / 'benchmarks/evaluation.json').read_text())
    if not bench['zero_shot'] or bench['limit'] is not None:
        raise ValueError(model)
    values = [val['loss'], val['perplexity']]
    for task in tasks:
        metric = 'acc_norm,none' if task in ('hellaswag', 'arc_challenge') else 'acc,none'
        values.append(100 * bench['results'][task][metric])
    for measured, reported in zip(values, row[5:11]):
        if not isclose(measured, float(reported), rel_tol=1e-10):
            raise ValueError((model, measured, reported))
    print(model, 'OK')
