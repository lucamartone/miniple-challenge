# Feed-forward capacity allocation in MiniPLE

Luca Martone, Marco Valerio Quinti and Riccardo Vitali  
Foundations of Data Science, Sapienza University of Rome, 2026–27 · Track A

How much does widening the feed-forward networks (FFNs) improve next-token prediction at a fixed training budget? We compared four variants with the official 3B baseline. Each run scheduled 18,310 updates of 163,840 targets, or 2,999,910,400 targets in total.

**MLP3584 achieved the lowest validation cross-entropy (CE)** on the public split. Increasing the hidden width from 3,072 to 3,584 in every layer reduced CE by 0.01889 (0.628%) with 8.05% more parameters. At the same parameter count, allocating more width to the final layers gave a slightly higher CE (+0.00133). We used one seed (1337), so the small gap needs replication.

## Results

Model names link to the experiment records. CE and perplexity (PPL) are lower when predictions improve. The last four columns show zero-shot scores in percent, with normalized accuracy for HellaSwag and ARC-Challenge.

| Model | Parameters | CE | PPL | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline ufficiale](experiments/baseline/) | 146,496,016 | 3.008244 | 20.25 | 32.60 | 64.85 | 54.63 | 26.37 |
| [MLP3328](experiments/mlp3328/) | 152,394,256 | 3.000247 | 20.09 | 32.85 | 64.04 | 53.58 | 26.02 |
| [MLP3584](experiments/mlp3584/) | 158,292,496 | 2.989352 | 19.87 | 33.77 | 65.02 | 52.78 | 26.37 |
| [Gated Bigram](experiments/gated-bigram/) | 160,472,209 | 2.991545 | 19.92 | 33.25 | 63.49 | 53.79 | 26.45 |
| [Nonuniform MLP](experiments/nonuniform-mlp/) | 158,292,496 | 2.990679 | 19.90 | 33.28 | 64.91 | 54.29 | 25.43 |

MLP3584 gained 1.17 percentage points on HellaSwag and lost 1.85 on ARC-Easy relative to the baseline. Its lower CE did not translate into gains on every task.

**Evidence for MLP3328.** The [experiment summary](experiments/mlp3328/branch-summary.md) reports rounded final scores. The raw training log, intermediate evaluations and benchmark JSON were unavailable for this release. The chart shows only its reported endpoint. The other four rows have validation and benchmark JSON in [experiments](experiments/).

![Full-vocabulary validation CE by scheduled tokens](figures/validation_ce_vs_tokens.png)

## Architectures and source code

The root training files retain the starter implementation. Use the linked revisions for each variant. The revisions identify source snapshots, including post-training reconstructions.

| Source | Change from the baseline |
|---|---|
| [Baseline ufficiale](https://github.com/spindro/miniple-challenge/tree/v1.1.0) | Official control with FFN width 3,072 across 18 layers |
| [MLP3328](https://github.com/lucamartone/miniple-challenge/tree/cd878a4c924ef2c1c2bcbc9c59af143e47cfba68) | Uniform width 3,328 (+256 per layer) |
| [MLP3584](https://github.com/lucamartone/miniple-challenge/tree/439ac6c90db8cd4b9ab82326606cd1efd9b1c2b7) | Uniform width 3,584 (+512 per layer) |
| [Gated Bigram](https://github.com/lucamartone/miniple-challenge/tree/bed47877c85d74cb1c1f74e76f6af8f222fb498d) | MLP3584 plus a gated lookup over consecutive token pairs |
| [Nonuniform MLP](https://github.com/lucamartone/miniple-challenge/tree/70a5bd5b46636b14258c905418df6c9c5f8c3401) | Widths 3,072, 3,584 and 4,096 in successive groups of six layers |

The separate depth-width proposal is outside the evaluated set.

## Reproduction and data

- [Evaluation and training instructions](REPRODUCE.md) and [comparison CSV](comparison.csv)
- [Training logs](logs/), [data manifests](datasets/official/), [source and environment records](provenance/) and [checksums](EVIDENCE.sha256)
- [Training objectives](figures/training_objectives.png), [benchmark comparison](figures/benchmarks.png) and [plot data](figures/)
- [Experiment ledger including failed attempts](ledger/experimental-ledger.txt), [MLP3328 addendum](ledger/mlp3328-addendum.json) and [compute accounting](ledger/compute-summary.md)

The selected checkpoint is MLP3584. Its [manifest](experiments/mlp3584/checkpoint-manifest.json) records the archived file and checksum. Model weights and the training corpus are external to this repository.

---

<details>
<summary>Original MiniPLE challenge instructions</summary>

# MiniPLE: small language models, measurable improvements

Build and test an improvement to a **146,496,016-parameter language model** on **one NVIDIA RTX 3090 (24 GB)**. Choose one main track, state a hypothesis, run controlled experiments, and explain what the evidence supports. A well-explained negative result is a valid research outcome.

**3B and 50B refer to training tokens, not model parameters.** Both supplied checkpoints have the same 146.5M-parameter architecture. The default command trains a new model from random initialization for approximately 3B tokens. It does not load either supplied checkpoint.

## Source code and optional checkpoints

Get the source from the public [spindro/miniple-challenge repository](https://github.com/spindro/miniple-challenge) and the optional checkpoints from [release v1.0](https://github.com/spindro/miniple-challenge/releases/tag/v1.0). The source checkout includes code, documents, historical results, and the **frozen validation file and tokenizer**. The two full training checkpoints are separate release assets. **Scratch training needs neither checkpoint.** Training data is reconstructed locally and is not distributed.

Start with **source release v1.0.2** and follow [the installation guide](docs/SETUP.md): create the environment, verify the bundled references, prepare the training data, and launch your first experiment. The supplied requirements include the verified data-preparation dependency, `datasets==5.0.1`.

Follow [the download and distribution guide](docs/DISTRIBUTION.md). No GitHub account or invitation is required to download the public assignment. Download only what your experiment uses:

```bash
# Reference evaluation: download only the 3B-token checkpoint.
python3 scripts/download_checkpoints.py --checkpoint 3b
python3 scripts/verify_artifacts.py --checkpoints 3b

# E/F adaptation: use --checkpoint 50b and verify --checkpoints 50b instead.
```

The downloader reads its repository and release tag from `distribution.json` and verifies each checkpoint against the supplied SHA256 manifest before installing it.

## Choose a track

| Track | Main question | Starting point | Primary result |
|---|---|---|---|
| A — Quality at equal tokens | Can you learn a better model from the same token budget? | Random initialization | Lower fixed held-out next-token loss at 2,999,910,400 tokens |
| B — Token efficiency | Can you reach the baseline quality with fewer tokens? | Random initialization | Fewer tokens to validation loss ≤ 3.0081611946225166 |
| C — Training speed | Can you reach that quality sooner on one 3090? | Random initialization | Less elapsed training time to the same target |
| D — Data mixtures | Can better data selection or ordering improve learning? | Random initialization | A declared A, B, or C objective, with the model recipe controlled |
| E — Instruction tuning | Can you turn the 50B base model into a useful instruction follower? | Supplied 50B checkpoint | Held-out instruction-following quality and retained base capabilities |
| F — Italian | Can you produce a useful Italian model? | 50B checkpoint for adaptation, or a separately reported 3B scratch run | Italian quality, token efficiency, and English retention |

Architecture, optimizer, and systems ideas include MoEs, n-gram features, learning-rate or optimizer changes, training-speedrun techniques, and multi-token prediction. These are options, not a required checklist. See [the complete track briefs](docs/TRACKS.md).

## Start here

1. Read [setup and commands](docs/SETUP.md), then inspect [the baseline](docs/BASELINE.md).
2. Read [comparison rules](docs/PROTOCOL.md) before choosing your metric.
3. Study [how the code works](docs/CODE_GUIDE.md) and the [reading guide](docs/READING.md).
4. Fill in [your experiment proposal](templates/PROPOSAL.md) and make one small, testable change.
5. Submit the [report](templates/REPORT.md), raw results, code, and model artifacts described in [deliverables](docs/DELIVERABLES.md).

Agents working in this folder should read [AGENTS.md](AGENTS.md). Course staff should read [INSTRUCTOR.md](docs/INSTRUCTOR.md).

The [classroom presentation](presentation/README.md) includes an editable PowerPoint with speaker notes and a PDF copy.

## First commands

On the allocated Linux machine, clone the assignment and prepare the environment and data:

```bash
git clone --branch v1.0.2 https://github.com/spindro/miniple-challenge.git
cd miniple-challenge
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

After preparation completes, start the baseline on your allocated GPU:

```bash
GPU_ID=0 OUT_DIR=runs/my_baseline_3b bash scripts/train.sh
```

Preparation uses CPU, network, and disk; it can take substantial time before token progress appears. The training command starts the roughly 11-hour historical workload on a 3090. Follow the course GPU allocation and [setup guide](docs/SETUP.md). Run an unchanged control on your prepared corpus before attributing improvements to architecture: the historical run used different training slices.

## Supplied reference results

| Reference | Parameters | Predicted training tokens | Fixed L2 validation CE ↓ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| 3B | 146,496,016 | 2,999,910,400 | 3.008161 | 20.250130 |
| 50B | 146,496,016 | 49,999,872,000 | 2.799718 | 16.440013 |

![Original 3B training and validation curves](baselines/3b/losses.png)

The training plot includes sampled-softmax objectives with different candidate counts. Their losses are diagnostic curves; **the common comparison metric is full-vocabulary next-token cross-entropy on the frozen validation set**. Auxiliary MTP or MoE losses must be reported separately.

## Folder contents

```text
AGENTS.md                 Instructions for coding agents
docs/                     Track briefs, protocol, setup, background, readings
templates/                Proposal, report, and machine-readable result template
model.py, train.py, ...   Editable training implementation
scripts/                  Install, train, check, evaluate, generate
distribution.json         Repository and release used by the checkpoint downloader
tests/                    Small CPU checks for the added loss evaluator
data/ultrafineweb_3b/      Created locally by prepare_data.py; not distributed
baselines/3b/             Original results/provenance; optional downloaded checkpoint
baselines/50b/            Original results/provenance; optional downloaded checkpoint
baselines/validation/     Frozen validation set and tokenizer, included in Git
runs/                     Your experiments; create a fresh directory for each run
```

The default size band is **131,846,415–161,145,617 total parameters** (±10%). Every stored expert and learned lookup entry counts. See the protocol for tied weights, auxiliary heads, and adaptation tracks. Dates, team size, and the available GPU-hour budget are supplied by the instructor; no deadline or allocation is implied by these files.

</details>
