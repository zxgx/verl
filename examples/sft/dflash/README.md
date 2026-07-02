# DFlash drafter SFT (offline, from scratch)

This directory trains the **DFlash diffusion drafter** with the standard verl SFT
trainer (`verl.trainer.sft_trainer`) as an *offline* stage that precedes RL
co-training. It exists so the drafter can be SFT'd **from scratch per loss type**
(CE / KL / TV / e2e-TV) instead of always warm-starting from the official
(CE-trained) DFlash checkpoint — a fairer setup for comparing supervision
objectives, since each arm's drafter is born and raised under one objective.

## How it works

The DFlash training logic (`verl/models/transformers/dflash`, `draft_loss.py`)
is wired into **both** the veomni engine (already used for RL co-training) and the
FSDP engine, gated on `model.dflash.*`. Use **veomni** for the real runs — it is
the same engine as the co-train and the only one with **expert parallelism** for
MoE bases (Qwen3.5-35B-A3B); the FSDP path is a veomni-free option for dense bases
/ local testing (no EP). Enabling `model.dflash.*` on an SFT run:

- attaches an FSDP2-sharded `dflash_draft` submodule to the base model and adds a
  dedicated optimizer param group for it (own `dflash.lr`);
- with `model.dflash.freeze_base=true`, **freezes the base verifier** — its forward
  still runs (the draft consumes its detached hidden states) but it is never
  updated, so the SFT trains *only* the drafter;
- adds the gradient-isolated DFlash loss (`actor/dflash_loss`) on top of the
  (now no-grad) base SFT loss; watch `actor/dflash/loss`, `actor/dflash/accuracy`,
  and `actor/dflash/acceptance_length`;
- on checkpoint save, exports a self-contained, vLLM-/HF-loadable drafter under
  `<save_path>/.../dflash/`.

`freeze_base` also gates the warm-start guardrail: with `freeze_base=true` a
weightless `draft_model_path` is allowed (train from scratch), whereas RL
co-training and frozen rollout still require real draft weights and fail loudly on
a missing/mistyped path.

Requirements: `data.pad_mode=no_padding`, `model.use_remove_padding=true`, and —
for the FSDP engine — `engine.strategy=fsdp2` (the draft is attached after wrapping
and relies on in-place `fully_shard`).

## The draft config (`dflash.draft_model_path`)

`dflash.draft_model_path` must point at a directory containing a `config.json`
with a `dflash_config` block (block_size, mask_token_id, target_layer_ids) that
defines the draft architecture. Weights are **optional**:

- no weights present → the draft is **randomly initialized** (train from scratch);
- weights present → the draft is **warm-started** from them.

## Two-phase workflow

```bash
# Phase 1 — SFT the drafter from scratch with a chosen loss (this dir)
DFLASH_LOSS_TYPE=tv bash run_qwen3_5_4b_dflash_sft.sh 8 /tmp/dflash-sft-tv

# Phase 2 — RL co-train, warm-starting the drafter from phase 1 and using the
# *same* loss type (see examples/rl_spec/run_qwen3_5_4b_dflash_veomni.sh)
dflash_draft_path=/tmp/dflash-sft-tv/global_step_*/dflash \
  dflash_loss_type=tv \
  bash ../../rl_spec/run_qwen3_5_4b_dflash_veomni.sh
```

Run the CE arm the same way with `DFLASH_LOSS_TYPE=ce` / `dflash_loss_type=ce` for
the matched comparison.
