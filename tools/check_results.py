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

with (root / 'figures/validation.csv').open(newline='') as stream:
    validation = list(csv.DictReader(stream))
curves = {}
for model in models:
    records = (root / 'logs' / model / 'metrics.jsonl').read_text().splitlines()
    curve = {(x['step'], x['tokens']): x['loss'] for x in map(json.loads, records)
             if x['event'] == 'validation'}
    plotted = {(int(x['update']), int(x['scheduled_tokens'])): float(x['ce_nats'])
               for x in validation if x['model'] == model and x['source'] == 'trainer'}
    if curve != plotted or len(curve) != 74 or curve.keys() != curves.get('baseline', curve).keys():
        raise ValueError(f'Validation curve mismatch for {model}')
    curves[model] = curve

mid = curves['mlp3328']
wins = sum(loss < curves['baseline'][k] for k, loss in mid.items())
between = sum(curves['mlp3584'][k] < loss < curves['baseline'][k] for k, loss in mid.items())
if (wins, between) != (74, 72):
    raise ValueError('MLP3328 validation comparison changed')
print('MLP3328 beats baseline at 74/74 steps and falls between the controls at 72/74.')
