# Reproducing the Track A comparison

## Check the archived results on CPU

From a fresh clone on main, run the following commands. The first check uses only the Python standard library. The plot script reads the CSVs and writes PNGs into figures/.

```bash
python3 tools/check_results.py
python3 -m venv .plot-env
.plot-env/bin/python -m pip install -r tools/requirements-plots.txt
.plot-env/bin/python tools/plot_results.py
```

The check verifies file hashes and compares CE, perplexity and all four task scores against raw evaluations for all five models. It also checks the 74 matched validation steps. The checkpoint manifests describe separate storage. Paths in original logs, hardware records and result metadata refer to the training or archival environment and may not exist in this clone.

## Evaluate MLP3584 on CUDA

Start in the root of main. Use a separate worktree for the selected model so the evidence remains available. Follow the [setup guide](docs/SETUP.md) and the worktree's install script on a compatible Linux GPU machine. The evaluation used PyTorch 2.8.0+cu128, BF16, FlashAttention and Liger. See the [package snapshot](provenance/mlp3584/evaluation-environment.txt).

```bash
export PROJECT="$PWD"
git worktree add --detach ../miniple-3584 439ac6c90db8cd4b9ab82326606cd1efd9b1c2b7
cd ../miniple-3584
bash scripts/install.sh
```

Obtain the external MLP3584 checkpoint from the authors. Set CHECKPOINT to its absolute path. The file is 1,501,645,703 bytes. No training corpus is needed for validation.

```bash
export CHECKPOINT=/path/to/final_l3_mix.pt
printf '%s  %s\n' a78c2488ee57da9da17b527e92b0c09a7d05cd6b8cf87a7c3e25bfc62debfe40 "$CHECKPOINT" | sha256sum -c -
.venv/bin/python scripts/evaluate_loss.py --checkpoint "$CHECKPOINT" \
  --data-dir baselines/validation --batch-size 20 --device cuda --dtype bf16 \
  --out /tmp/mlp3584-validation.json
```

Expected CE is 2.989352 over 262,144 frozen targets, with perplexity 19.87279. Compare with [validation.json](experiments/mlp3584/validation.json). For the full zero-shot suite install the evaluation dependencies and use the dataset revisions in [evaluation.json](experiments/mlp3584/benchmarks/evaluation.json).

```bash
.venv/bin/python scripts/evaluate.py --checkpoint "$CHECKPOINT" \
  --data-dir baselines/validation --batch-size 4 --out /tmp/mlp3584-benchmarks.json
```

## Training

Use a separate clean worktree for each [source revision](README.md#architectures-and-source-code). Install dependencies there. Set PREPARED_DATA to the absolute path of the prepared corpus. Use the downloader from the MLP3328 revision if needed. Check the corpus before launching a run.

```bash
(cd "$PREPARED_DATA" && sha256sum -c "$PROJECT/datasets/official/data.sha256")
.venv/bin/python train.py --data-dir "$PREPARED_DATA" --validate-data-only
```

Choose one command in the matching worktree. The MLP3584 and Gated Bigram scripts reconstruct successful segments from recorded arguments. They cannot recover every historical environment override.

- MLP3584: `bash "$PROJECT/experiments/mlp3584/reconstructed-commands.sh"`
- Gated Bigram: `bash "$PROJECT/experiments/gated-bigram/reconstructed-commands.sh"`
- MLP3328: `DATA_DIR="$PREPARED_DATA" OUT_DIR=runs/mlp3328_3b bash scripts/train.sh` ([run configuration](experiments/mlp3328/config.json)).
- Nonuniform: `MODEL_VARIANT=nonuniform-mlp DATA_DIR="$PREPARED_DATA" OUT_DIR=runs/nonuniform-mlp bash scripts/train.sh` starts a fresh run. The recorded experiment resumed after a 250-step pilot. See [configuration](experiments/nonuniform-mlp/config.json).

The baseline uses the course control. Training schedules count targets and do not establish unique exposure across restarts. The [ledger](ledger/) separates failed attempts and partial cost estimates. Different hosts and incomplete timing records preclude a speed ranking.
