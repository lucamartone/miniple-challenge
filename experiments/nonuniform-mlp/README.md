# Nonuniform MLP

Completed Track A run, seed 1337. At 18,310 updates and 2,999,910,400 scheduled targets, full-vocabulary validation CE was **2.990679** and perplexity was 19.8992.

We assigned widths 3,072, 3,584 and 4,096 to successive groups of six layers. With the same parameter count as MLP3584, CE was 0.00133 higher in this run.

[Validation and benchmarks](https://github.com/lucamartone/miniple-challenge/tree/main/experiments/nonuniform-mlp) · [Training logs](https://github.com/lucamartone/miniple-challenge/tree/main/logs/nonuniform-mlp) · [Comparison and replication guide](https://github.com/lucamartone/miniple-challenge/tree/main/)

Checkpoint SHA256: `d80c18e8e86c432b6e6ac6c15aee897529f5cf0ee2e725909cd058735ab4fa98`

## Original experiment plan

Parent: 439ac6c90db8cd4b9ab82326606cd1efd9b1c2b7. Target parameter count: 158292496. Same prepared corpus, tokenizer, batch, seed 1337, optimizer, schedule and frozen validation. No initialization from the previous checkpoint.

CPU checks: python3 scripts/check_starter.py; python -m unittest discover -s tests -v. Confirm frozen references, corpus hashes and GPU allocation before running. The pilot continues on the original schedule; do not restart from scratch and conceal its compute.

On the allocated Linux host only, after checks:

```bash
MODEL_VARIANT=nonuniform-mlp OUT_DIR=runs/nonuniform-mlp STOP_AT_STEP=250 bash scripts/train.sh
OUT_DIR=runs/nonuniform-mlp bash scripts/train.sh --resume runs/nonuniform-mlp/latest.pt
```

Record real token exposures, failures, GPU hours and peak memory, validation CE and the four official benchmarks. No result or speedup claimed. Compare to MLP3584 as well as the matched baseline. Do not select or tune on the downstream benchmarks.
