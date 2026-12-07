# depth-width

Proposed, not trained. Parent: 439ac6c90db8cd4b9ab82326606cd1efd9b1c2b7. Target parameter count: 158138968. Same prepared corpus, tokenizer, batch, seed 1337, optimizer, schedule and frozen validation. No initialization from the previous checkpoint.

CPU checks: python3 scripts/check_starter.py; python -m unittest discover -s tests -v. Confirm frozen references, corpus hashes and GPU allocation before running. The pilot continues on the original schedule; do not restart from scratch and conceal its compute.

On the allocated Linux host only, after checks:

```bash
MODEL_VARIANT=depth-width OUT_DIR=runs/depth-width STOP_AT_STEP=250 bash scripts/train.sh
OUT_DIR=runs/depth-width bash scripts/train.sh --resume runs/depth-width/latest.pt
```

Record real token exposures, failures, GPU hours and peak memory, validation CE and the four official benchmarks. No result or speedup claimed. Compare to MLP3584 as well as the matched baseline. Do not select or tune on the downstream benchmarks.
