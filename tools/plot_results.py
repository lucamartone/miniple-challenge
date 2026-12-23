"""Rebuild the Track A figures from the delivered CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

figures = Path(__file__).resolve().parents[1] / 'figures'
models = dict(zip(
    ['baseline', 'mlp3328', 'mlp3584', 'gated-bigram', 'nonuniform-mlp'],
    ['Baseline', 'MLP3328', 'MLP3584', 'Gated Bigram', 'Nonuniform MLP'],
))
colors = dict(zip(models, ['#64748b', '#a33272', '#176b9b', '#b45d24', '#21834b']))

def read(name):
    with (figures / name).open(newline='') as stream:
        return list(csv.DictReader(stream))

def tokens(rows):
    return [int(row['scheduled_tokens']) / 1e9 for row in rows]

def boundaries(axis):
    for point in (1.4999552, 2.09993728):
        axis.axvline(point, color='0.7', linestyle=':', linewidth=1)
    axis.grid(alpha=.18)
    axis.set_xlabel('Scheduled tokens (billions)')

validation = read('validation.csv')
figure, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
for axis in axes:
    for model, label in models.items():
        rows = [r for r in validation if r['model'] == model and r['source'] == 'trainer']
        final = next(r for r in validation if r['model'] == model and r['source'] != 'trainer')
        if rows:
            axis.plot(tokens(rows), [float(r['ce_nats']) for r in rows], color=colors[model], label=label)
        axis.scatter(tokens([final]), [float(final['ce_nats'])], color=colors[model], marker='D' if rows else 'x',
                     zorder=5, label=None if rows else 'MLP3328 (branch summary)')
    boundaries(axis)
    axis.axhline(3.0082439556717873, color='0.25', linestyle='--', linewidth=1, label='Baseline target')
    axis.set_ylabel('Full-vocabulary CE (nats)')
axes[0].set_title('Frozen validation')
axes[0].legend(fontsize=8)
axes[1].set(xlim=(2.45, 3.03), ylim=(2.975, 3.11), title='Final-budget detail')
figure.savefig(figures / 'validation_ce_vs_tokens.png', dpi=170)
plt.close(figure)

training = read('training.csv')
objectives = {'10240': '#2b7a78', '14336': '#9e6d05', '32768': '#6d4c91'}
figure, axes = plt.subplots(1, 5, figsize=(17, 4.5), sharey=True, layout='constrained')
for axis, (model, label) in zip(axes, models.items()):
    for candidates, color in objectives.items():
        rows = [r for r in training if r['model'] == model and r['candidate_min'] == r['candidate_max'] == candidates]
        axis.plot(tokens(rows), [float(r['loss']) for r in rows], color=color, linewidth=.9)
    boundaries(axis)
    axis.set(xlim=(0, 3.03), title=label)
    if model == 'mlp3328':
        axis.text(.5, .5, 'Raw training\nmetrics unavailable', ha='center', va='center', transform=axis.transAxes)
axes[0].set_ylabel('Training loss')
figure.legend([Line2D([0], [0], color=c) for c in objectives.values()],
              ['Sampled P=10,240', 'Sampled P=14,336', 'Full softmax'],
              loc='outside upper center', ncols=3, frameon=False)
figure.savefig(figures / 'training_objectives.png', dpi=170)
plt.close(figure)

benchmarks = read('benchmarks.csv')
figure, axis = plt.subplots(figsize=(11, 4.8), layout='constrained')
for index, (model, label) in enumerate(models.items()):
    rows = [r for r in benchmarks if r['model'] == model]
    axis.bar([j + (index - 2) * .16 for j in range(4)], [float(r['percent']) for r in rows],
             width=.15, label=label if model != 'mlp3328' else 'MLP3328 (branch summary)',
             color=colors[model], hatch='//' if model == 'mlp3328' else None)
axis.set_xticks(range(4), ['HellaSwag\nacc_norm', 'PIQA\nacc', 'ARC-Easy\nacc', 'ARC-Challenge\nacc_norm'])
axis.set(ylabel='Accuracy (%)', ylim=(0, 75), title='Zero-shot benchmark suite')
axis.legend(fontsize=8)
axis.grid(axis='y', alpha=.18)
figure.savefig(figures / 'benchmarks.png', dpi=170)
