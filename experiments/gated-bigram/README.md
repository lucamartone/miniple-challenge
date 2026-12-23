# Gated Bigram

Completed Track A run, seed 1337. At 18,310 updates and 2,999,910,400 scheduled targets, full-vocabulary validation CE was **2.991545** and perplexity was 19.9164.

Adding a gated bigram lookup to MLP3584 increased parameter count by 2,179,713. Validation CE rose by 0.00219 relative to MLP3584. The added mechanism did not improve the primary metric in this run.

[Validation and benchmarks](https://github.com/lucamartone/miniple-challenge/tree/main/experiments/gated-bigram) · [Training logs](https://github.com/lucamartone/miniple-challenge/tree/main/logs/gated-bigram) · [Comparison and replication guide](https://github.com/lucamartone/miniple-challenge/tree/main/)

Checkpoint SHA256: `3e67c3e8f9017f91392a7018885d33ae708ae44dff27a70e62c8d8e95e41c2bd`

## Original experiment plan

Start from the MLP3584 architecture with random weights, not the existing trained checkpoint. Add a hashed 16,384 x 128 embedding table, bias-free projection to 640 dimensions and scalar sigmoid gate. Mask the first position of a context; cached decoding carries the last token between chunks. All ordinary next-token objectives and evaluation remain unchanged. Theoretical total 160472209 parameters, including every lookup entry and gate. Hash collisions are expected and may limit quality. Hypothesis: explicit local lexical memory improves fixed-budget validation CE. The completed MLP3584 run is the direct architectural removal control: keep the MLP width fixed and add only the causal bigram mechanism. The candidate adds 2,179,713 parameters (+1.38% relative to MLP3584), so a gain cannot be attributed solely to the mechanism independently of capacity. Both models are inside the official size band. The alternative width-3488 design was considered but not trained; retain it in Git history, not as measured evidence. Primary success: lower final frozen full-vocabulary CE than MLP3584 at exactly 2,999,910,400 targets; compare also with the official baseline CE 3.0082439556717873. Stop after the scheduled 250-step pilot and inspect finite loss, memory, correctness and remaining authorized budget; resume the same checkpoint and schedule if proceeding. No tuning on downstream tasks.

CPU checks: python3 scripts/check_starter.py; python -m unittest discover -s tests -v. Confirm frozen references, existing corpus fingerprints, allocation, and cached-vs-uncached logits on the allocated GPU before a full run. The pilot continues on the original schedule; do not discard its cost.

On the allocated Linux host only:

```bash
MODEL_VARIANT=gated-bigram OUT_DIR=runs/gated-bigram STOP_AT_STEP=250 bash scripts/train.sh
OUT_DIR=runs/gated-bigram bash scripts/train.sh --resume runs/gated-bigram/latest.pt
```

Record actual token exposures, failures, GPU hours and memory, validation CE and the four official benchmarks. No measured improvement yet. Compare to the matched baseline and MLP3584.
