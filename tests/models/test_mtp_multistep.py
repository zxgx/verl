# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Correctness tests for the multi-step (TTT) MTP training forward.

``mtp_train_forward`` unrolls the MTP head over ``num_steps`` speculative depths,
chaining the previous depth's hidden output into the next, and supervises depth
``d`` against ``input_ids[t + 2 + d]``. The training-loop logic (token shifting,
per-depth masking, decay-weighted loss accumulation, gradient chaining, greedy
acceptance length, and the ``ce`` / ``kl`` / ``tv`` / ``e2e_tv`` loss variants) is
independent of the (GPU-only, flash-attn) attention internals, so the bulk of the
correctness is checked on CPU with a lightweight stand-in module that honours the
same ``forward`` contract. The real :class:`Qwen3_5MTPModule` (warm-start +
end-to-end forward/backward) is exercised in the GPU-gated tests at the bottom.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from verl.models.transformers.mtp.online import _aggregate_e2e_tv, _shift_ids, mtp_train_forward

HIDDEN = 32
VOCAB = 128


class _StubMTP(nn.Module):
    """A position-wise stand-in honouring the ``Qwen3_5MTPModule.forward`` contract.

    Output depends on both ``next_embedding`` and ``target_hidden`` (so gradients
    chain across depths) and on its own parameters (so the optimizer has work),
    but it skips attention so it runs on CPU without flash-attn.
    """

    def __init__(self, h=HIDDEN):
        super().__init__()
        self.pre_e = nn.LayerNorm(h)
        self.pre_h = nn.LayerNorm(h)
        self.fc = nn.Linear(2 * h, h, bias=False)
        self.proj = nn.Linear(h, h, bias=False)

    def forward(
        self, next_embedding, target_hidden, cu_seqlens, max_seqlen, position_ids=None, sp_size=1, sp_rank=0, sp_group=None
    ):
        x = self.fc(torch.cat([self.pre_e(next_embedding), self.pre_h(target_hidden)], dim=-1))
        return self.proj(torch.tanh(x))


def _make_inputs(device="cpu", seed=0):
    torch.manual_seed(seed)
    # two packed samples: lens 10 and 8; responses on the tails.
    cu_seqlens = torch.tensor([0, 10, 18], dtype=torch.long, device=device)
    total_nnz = 18
    input_ids = torch.randint(0, VOCAB, (total_nnz,), device=device)
    loss_mask = torch.zeros(total_nnz, device=device)
    loss_mask[4:10] = 1.0
    loss_mask[14:18] = 1.0
    target_hidden = torch.randn(total_nnz, HIDDEN, device=device)
    return input_ids, loss_mask, cu_seqlens, target_hidden


def _frozen_embed_and_lm(device="cpu", seed=1):
    torch.manual_seed(seed)
    embed = nn.Embedding(VOCAB, HIDDEN).to(device)
    lm_w = torch.randn(VOCAB, HIDDEN, device=device) * 0.02
    for p in embed.parameters():
        p.requires_grad_(False)

    def embed_fn(ids):
        with torch.no_grad():
            return embed(ids)

    def logits_fn(h):
        return F.linear(h, lm_w.detach().to(h.dtype))

    return embed_fn, logits_fn, lm_w


# --------------------------------------------------------------------------- #
# 1. token-shift helper                                                       #
# --------------------------------------------------------------------------- #


def test_shift_ids():
    ids = torch.arange(5)
    torch.testing.assert_close(_shift_ids(ids, 0), ids)
    torch.testing.assert_close(_shift_ids(ids, 1), torch.tensor([1, 2, 3, 4, 4]))
    torch.testing.assert_close(_shift_ids(ids, 2), torch.tensor([2, 3, 4, 4, 4]))
    # offset >= length clamps everything to the last token.
    torch.testing.assert_close(_shift_ids(ids, 9), torch.full((5,), 4))


# --------------------------------------------------------------------------- #
# 2. single-step parity with the documented t+2 objective                     #
# --------------------------------------------------------------------------- #


def test_single_step_metrics_and_acceptance():
    device = "cpu"
    mtp = _StubMTP()
    embed_fn, logits_fn, _ = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()

    loss, metrics = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn, num_steps=1
    )
    assert torch.isfinite(loss)
    for key in ("mtp/loss", "mtp/ce", "mtp/accuracy", "mtp/acceptance_length", "mtp/acc_next_2", "mtp/loss_next_2"):
        assert key in metrics
    # single draft token: acceptance in [1, 2], == 1 + depth-0 accuracy.
    assert 1.0 <= metrics["mtp/acceptance_length"] <= 2.0
    assert abs(metrics["mtp/acceptance_length"] - (1.0 + metrics["mtp/accuracy"])) < 1e-6


# --------------------------------------------------------------------------- #
# 3. multi-step unroll equivalence (the core correctness check)               #
# --------------------------------------------------------------------------- #


def _manual_ce_loss(mtp, embed_fn, logits_fn, input_ids, target_hidden, loss_mask, cu_seqlens, num_steps, gamma=None):
    """Re-implement the unrolled CE objective independently of the module under test."""
    device = input_ids.device
    total_nnz = input_ids.shape[0]
    lens = cu_seqlens.diff()
    seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
    seg_len = torch.repeat_interleave(lens, lens)
    rel_pos = torch.arange(total_nnz, device=device) - seg_start
    arange = torch.arange(total_nnz, device=device)

    numer = target_hidden.new_zeros(())
    denom = 0.0
    prev = target_hidden
    for d in range(num_steps):
        emb = embed_fn(_shift_ids(input_ids, d + 1))
        h = mtp(emb, prev, cu_seqlens, int(seg_len.max()), None)
        off = d + 2
        label_idx = (arange + off).clamp(max=total_nnz - 1)
        valid = (rel_pos < (seg_len - off)) & (loss_mask[label_idx] > 0.5)
        keep = torch.nonzero(valid, as_tuple=False).flatten()
        decay = 1.0 if not gamma else float(torch.exp(torch.tensor(-d / gamma)))
        if keep.numel() > 0:
            logits = logits_fn(h.index_select(0, keep))
            ce = F.cross_entropy(logits, input_ids[label_idx].index_select(0, keep), reduction="none")
            numer = numer + decay * ce.sum()
            denom += decay * ce.numel()
        prev = h
    return numer / (denom + 1e-6)


@pytest.mark.parametrize("num_steps", [1, 2, 3])
@pytest.mark.parametrize("gamma", [None, 2.0])
def test_multistep_unroll_matches_manual(num_steps, gamma):
    torch.manual_seed(7)
    mtp = _StubMTP()
    embed_fn, logits_fn, _ = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()

    loss, metrics = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn,
        num_steps=num_steps, loss_decay_gamma=gamma, loss_type="ce",
    )
    expected = _manual_ce_loss(
        mtp, embed_fn, logits_fn, input_ids, target_hidden, loss_mask, cu_seqlens, num_steps, gamma
    )
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-6)

    # per-depth metric keys present; acceptance length within [1, 1 + num_steps].
    for d in range(num_steps):
        assert f"mtp/acc_next_{d + 2}" in metrics
    assert 1.0 <= metrics["mtp/acceptance_length"] <= 1.0 + num_steps + 1e-6


@pytest.mark.parametrize("backend", ["torch", "chunked"])
@pytest.mark.parametrize("num_steps", [1, 3])
def test_ce_loss_backend_matches_native(backend, num_steps):
    """With an explicit ``lm_head_weight`` (the production wiring), CE flows through
    the configurable ``loss_backend`` (torch / chunked) and stays numerically equal
    to the native ``F.cross_entropy`` reference -- so the backend switch genuinely
    takes effect for CE, not just KL/TV."""
    torch.manual_seed(7)
    mtp = _StubMTP()
    embed_fn, logits_fn, lm_w = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()

    loss, _ = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn,
        num_steps=num_steps, loss_type="ce",
        lm_head_weight=lm_w.detach(), loss_backend=backend, loss_chunk_size=8,
    )
    expected = _manual_ce_loss(
        mtp, embed_fn, logits_fn, input_ids, target_hidden, loss_mask, cu_seqlens, num_steps
    )
    torch.testing.assert_close(loss, expected, rtol=1e-4, atol=1e-5)


def test_multistep_chains_gradients_through_all_depths():
    """Every depth contributes gradient to the shared MTP params (deep supervision)."""
    torch.manual_seed(3)
    mtp = _StubMTP()
    embed_fn, logits_fn, _ = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()

    mtp.zero_grad(set_to_none=True)
    loss, _ = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn, num_steps=3
    )
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mtp.parameters())
    # proj sits at the output of every depth; fc feeds the chained recurrence.
    assert mtp.proj.weight.grad.abs().sum() > 0
    assert mtp.fc.weight.grad.abs().sum() > 0


def test_decay_changes_loss():
    torch.manual_seed(11)
    mtp = _StubMTP()
    embed_fn, logits_fn, _ = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()
    fwd = dict(
        mtp_module=mtp, input_ids=input_ids, target_hidden=target_hidden, loss_mask=loss_mask,
        cu_seqlens=cu_seqlens, embed_fn=embed_fn, logits_fn=logits_fn, num_steps=3, loss_type="ce",
    )
    loss_uniform, _ = mtp_train_forward(loss_decay_gamma=None, **fwd)
    loss_decay, _ = mtp_train_forward(loss_decay_gamma=1.0, **fwd)
    assert not torch.allclose(loss_uniform, loss_decay)


def test_no_supervised_positions_returns_zero():
    mtp = _StubMTP()
    embed_fn, logits_fn, _ = _frozen_embed_and_lm()
    input_ids, _, cu_seqlens, target_hidden = _make_inputs()
    loss_mask = torch.zeros_like(input_ids, dtype=torch.float32)  # nothing supervised
    loss, metrics = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn, num_steps=2
    )
    assert float(loss) == 0.0
    assert metrics["mtp/acceptance_length"] == 1.0


# --------------------------------------------------------------------------- #
# 4. loss variants (ce / kl / tv / e2e_tv) + gradient isolation               #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("loss_type", ["ce", "kl", "tv", "e2e_tv", "gac", "e2e_gac"])
@pytest.mark.parametrize("num_steps", [1, 3])
def test_loss_variants_forward_backward(loss_type, num_steps):
    torch.manual_seed(5)
    mtp = _StubMTP()
    embed_fn, logits_fn, lm_w = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()
    torch.manual_seed(123)
    target_final_hidden = torch.randn(input_ids.shape[0], HIDDEN)

    # Provide the shared lm_head + teacher for every loss type (incl. ce) so the
    # rejection-sampling TV acceptance metrics can be computed.
    kwargs = dict(
        num_steps=num_steps, loss_type=loss_type, loss_backend="chunked", loss_chunk_size=16,
        lm_head_weight=lm_w.detach(), target_final_hidden=target_final_hidden,
    )

    mtp.zero_grad(set_to_none=True)
    loss, metrics = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn, **kwargs
    )
    assert torch.isfinite(loss)

    # Rejection-sampling (TV-based) metrics are emitted for EVERY loss type here (a
    # teacher is provided), reusing the loss's own vocab sweep.
    sampling_keys = ["mtp/sampling_accuracy", "mtp/sampling_est_acceptance_length"]
    sampling_keys += [f"mtp/sampling_acc_next_{d + 2}" for d in range(num_steps)]
    for key in sampling_keys:
        assert key in metrics
    assert 0.0 <= metrics["mtp/sampling_accuracy"] <= 1.0
    assert 1.0 <= metrics["mtp/sampling_est_acceptance_length"] <= 1.0 + num_steps + 1e-6

    loss.backward()

    grad = sum(p.grad.abs().sum().item() for p in mtp.parameters() if p.grad is not None)
    assert grad > 0, f"{loss_type}: MTP head received no gradient"
    # teacher / shared lm_head is fed detached -> must never accumulate grad.
    assert lm_w.grad is None


def test_e2e_tv_reduce_granularity_block_vs_token():
    """block == mean over anchor blocks; token == gamma-weighted (per-step) mean.

    Two anchors with different valid-step counts (gamma=3 and gamma=1) must give a
    different reduction under the two granularities, and the token numerator must
    equal ``sum_b gamma_b * e2e_b`` (a mean over every valid step-prefix).
    """
    from verl.models.transformers.draft_loss import e2e_multi_step_tv

    # (total_nnz=2 anchors, K=3 steps). Anchor 0 fully valid (gamma=3), anchor 1
    # only its depth-0 step valid (gamma=1).
    tv_cols = [
        torch.tensor([0.2, 0.4]),
        torch.tensor([0.5, 0.9]),  # anchor 1's depth-1 TV is masked out (invalid)
        torch.tensor([0.3, 0.7]),
    ]
    valid_grid = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    e2e, gamma = e2e_multi_step_tv(torch.stack(tv_cols, dim=1), valid_grid)
    assert [float(g) for g in gamma] == [3.0, 1.0]

    num_b, w_b = _aggregate_e2e_tv(tv_cols, valid_grid, granularity="block")
    num_t, w_t = _aggregate_e2e_tv(tv_cols, valid_grid, granularity="token")

    torch.testing.assert_close(num_b, e2e.sum())
    torch.testing.assert_close(w_b, torch.tensor(2.0))
    torch.testing.assert_close(num_t, (gamma * e2e).sum())
    torch.testing.assert_close(w_t, torch.tensor(4.0))  # 3 + 1 valid steps
    # The differing gamma weights make the two reduced losses genuinely disagree.
    assert abs(float(num_b / w_b) - float(num_t / w_t)) > 1e-4


def test_e2e_tv_token_granularity_forward_backward():
    """The MTP forward runs and backprops correctly under token granularity."""
    torch.manual_seed(5)
    mtp = _StubMTP()
    embed_fn, logits_fn, lm_w = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()
    target_final_hidden = torch.randn(input_ids.shape[0], HIDDEN)

    mtp.zero_grad(set_to_none=True)
    loss, _ = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn,
        num_steps=3, loss_type="e2e_tv", loss_backend="chunked", loss_chunk_size=16,
        lm_head_weight=lm_w.detach(), target_final_hidden=target_final_hidden,
        e2e_tv_reduce_granularity="token",
    )
    assert torch.isfinite(loss)
    loss.backward()
    grad = sum(p.grad.abs().sum().item() for p in mtp.parameters() if p.grad is not None)
    assert grad > 0
    assert lm_w.grad is None


def test_kl_tv_require_teacher_signal():
    mtp = _StubMTP()
    embed_fn, logits_fn, lm_w = _frozen_embed_and_lm()
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs()
    with pytest.raises(ValueError):
        mtp_train_forward(
            mtp, input_ids, target_hidden, loss_mask, cu_seqlens, embed_fn, logits_fn,
            num_steps=2, loss_type="kl", lm_head_weight=lm_w.detach(), target_final_hidden=None,
        )


# --------------------------------------------------------------------------- #
# 5. real Qwen3_5MTPModule end-to-end (GPU / flash-attn)                       #
# --------------------------------------------------------------------------- #


def _real_text_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        hidden_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=256, vocab_size=VOCAB, max_position_embeddings=512, head_dim=64,
        mtp_num_hidden_layers=1, rms_norm_eps=1e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real MTP forward needs flash-attn / GPU")
@pytest.mark.parametrize("num_steps", [1, 3])
def test_real_module_multistep_forward_backward(num_steps):
    from verl.models.transformers.mtp.mtp_model import Qwen3_5MTPModule

    device = "cuda"
    dtype = torch.bfloat16
    H = 256
    mtp = Qwen3_5MTPModule(_real_text_config()).to(device, dtype)

    # int64 on purpose: the engine passes nested-tensor offsets (int64); the module
    # must coerce them for flash-attn (regression guard for "cu_seqlens_q must be int32").
    cu = torch.tensor([0, 10, 18], device=device, dtype=torch.int64)
    total = 18
    input_ids = torch.randint(0, VOCAB, (total,), device=device)
    loss_mask = torch.zeros(total, device=device)
    loss_mask[4:10] = 1.0
    loss_mask[14:18] = 1.0
    target_hidden = torch.randn(total, H, device=device, dtype=dtype)
    pos = torch.cat([torch.arange(10), torch.arange(8)]).to(device).view(1, total).expand(4, total).contiguous()

    W_emb = torch.randn(VOCAB, H, device=device, dtype=dtype) * 0.02
    W_lm = torch.randn(VOCAB, H, device=device, dtype=dtype) * 0.02
    embed_fn = lambda ids: F.embedding(ids, W_emb)  # noqa: E731
    logits_fn = lambda h: h.to(dtype) @ W_lm.t()  # noqa: E731

    mtp.zero_grad(set_to_none=True)
    loss, metrics = mtp_train_forward(
        mtp, input_ids, target_hidden, loss_mask, cu, embed_fn, logits_fn,
        position_ids=pos, num_steps=num_steps, loss_type="ce",
    )
    assert torch.isfinite(loss)
    loss.backward()
    n_grad = sum(1 for p in mtp.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert n_grad == len(list(mtp.parameters()))
    assert 1.0 <= metrics["mtp/acceptance_length"] <= 1.0 + num_steps + 1e-3
