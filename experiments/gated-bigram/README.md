# Gated causal bigram embeddings

Proposed, not trained. Start from random weights, not the existing trained checkpoint. Reduce the uniform MLP width from 3584 to 3488 to approximately match the completed MLP3584 control's parameter budget. Add a hashed 16,384 x 128 embedding table, bias-free projection to 640 dimensions and scalar sigmoid gate. Mask the first position of a context; cached decoding carries the last token between chunks. All ordinary next-token objectives and evaluation remain unchanged. Theoretical total 158260369 parameters, including every lookup entry and gate. Hash collisions are expected and may limit quality. Hypothesis: explicit local lexical memory improves fixed-budget validation CE. The candidate has 32,127 fewer parameters than the 158,292,496-parameter MLP3584 control (0.0203%). This tests parameter reallocation from the MLP to causal bigrams, not a pure fixed-width removal ablation. The previous 3584-wide bigram design was CPU-tested only, never trained; the revised design must be retested. Primary success: lower final frozen full-vocabulary CE than MLP3584 at exactly 2,999,910,400 targets; compare also with the official baseline CE 3.0082439556717873. Stop after the scheduled 250-step pilot and inspect finite loss, memory, correctness and remaining authorized budget; resume the same checkpoint and schedule if proceeding. No tuning on downstream tasks.

CPU checks: python3 scripts/check_starter.py; python -m unittest discover -s tests -v. Confirm frozen references, existing corpus fingerprints, allocation, and cached-vs-uncached logits on the allocated GPU before a full run. The pilot continues on the original schedule; do not discard its cost.

On the allocated Linux host only:

```bash
MODEL_VARIANT=gated-bigram OUT_DIR=runs/gated-bigram STOP_AT_STEP=250 bash scripts/train.sh
OUT_DIR=runs/gated-bigram bash scripts/train.sh --resume runs/gated-bigram/latest.pt
```

Record actual token exposures, failures, GPU hours and memory, validation CE and the four official benchmarks. No measured improvement yet. Compare to the matched baseline and MLP3584.
