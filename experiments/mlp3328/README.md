# mlp3328

Trained. Dose-response ablation for MLP3584: FFN width 3328, halfway between the baseline (3072) and MLP3584 (3584). The only change is `MiniPLEConfig.d_ff` in `model.py` (3072 -> 3328). Parent: 99aa2da1d91f8873be886a2662cdc4d8d21f2547 (course commit). The other experiment branches start from 9d61d15; between the two course commits the Python training code differs only by removed comments. Parameter count: 152394256 (+5898240, +4.03% over the baseline, half the MLP3584 increase). Same prepared corpus, tokenizer, batch 20x4x2048, seed 1337, optimizer, schedule and frozen validation. Initialized from scratch.

All six data, tokenizer and validation files match the canonical SHA256 manifest. Run on one RTX 3090:

```bash
OUT_DIR=runs/mlp3328_3b bash scripts/train.sh
```

One uninterrupted segment, 18310 updates, 2999910400 scheduled tokens, no resume and no replayed tokens. An earlier launch of the same run stopped when rental credit ran out; its compute is not measured. Trainer window 11.28 h; peak allocated memory 20.05 GiB. Hardware differs from the other runs: no speed comparison.

Final evaluation with `scripts/evaluate_loss.py` (full vocabulary, 128x2048 frozen targets, batch 20, BF16) and `scripts/evaluate.py` (four tasks, no `--limit`):

| Metric | Value |
|---|---:|
| Validation CE | 3.000247 (baseline 3.008244, -0.007997) |
| Perplexity | 20.09 |
| HellaSwag acc_norm | 32.85 |
| PIQA acc | 64.04 |
| ARC-Easy acc | 53.58 |
| ARC-Challenge acc_norm | 26.02 |

Checkpoint `final_l3_mix.pt` SHA256: 1144c56e7adac27dca043f16c2fb1fb84ea1c68fb40fac4d4e198562ccd69f58 (not committed).

Run evidence in `run/`: `run_config.json` (arguments, model config and schedule from the start event of `metrics.jsonl`), `metrics.jsonl`, `train.log`, `prepare.log`, `status`, `validation_frozen.json`/`.log`, `evaluation.json`/`.log`, `hardware.txt`, `environment.txt`, `data_sha256_check.txt` and `SHA256SUMS`. Checkpoints are not committed.

Single seed and public development set. Benchmark differences from the baseline are within one standard error. The gain grows with FFN width but is not a parameter-matched comparison: it supports added capacity, not an FFN-specific effect.
