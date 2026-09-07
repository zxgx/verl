# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Unified draft-supervision losses (CE / KL / TV) for speculative draft modules.

A draft module (the *student*) -- e.g. the DFlash drafter or an MTP head --
predicts, at each position, the token the base policy (the *teacher*) emits.
Three per-token objectives are supported, all sharing one signature so the loss
can be swapped via config (e.g. ``DFlashConfig.loss_type``):

* ``ce``  -- hard-label cross-entropy against the realized next token
  ``y``: ``L = -log p_s(y)``. This is the original DFlash SFT objective and the
  default; it needs no teacher distribution.
* ``kl``  -- KL divergence between the student and teacher next-token
  distributions. ``direction="forward"`` (default) uses the mode-covering
  ``KL(p_t || p_s)`` (gradient ``p_s - p_t``), which matches the speculative
  acceptance target; ``direction="reverse"`` uses the mode-seeking
  ``KL(p_s || p_t)``.
* ``tv``  -- total-variation distance ``(1/2) * ||p_s - p_t||_1``. Under
  speculative sampling the per-token acceptance probability is exactly
  ``1 - TV(p_s, p_t)``, so TV directly optimizes acceptance and (unlike the
  log-ratio in KL) has a logit-gradient bounded by 1 with no tail blow-up.
* ``gac`` -- greedy-acceptance loss ``1 - A_tau`` with the temperature-relaxed
  greedy acceptance ``A_tau = sum_v softmax(z_s / tau)_v * p_t(v)``. Unlike ``tv``
  (which is the *sampled*-draft acceptance) this targets the acceptance of a
  **greedy** (argmax) drafter under the verifier's rejection sampling: as
  ``tau -> 0`` it recovers the exact serving objective ``p_t(arg max p_s)``. Its
  gradient is a softmax policy-gradient concentrated on the head candidates that
  compete for the argmax slot (see :func:`gac_reference`). Returned as the distance
  ``1 - A_tau`` so it composes into the multi-step chain exactly like ``tv``.

All functions operate on the packed format::

    student_hidden  (M, H)   gradient-bearing draft hidden states (one row per
                             supervised position)
    lm_head_weight  (V, H)   the (detached) shared base output projection; the
                             student logits are ``student_hidden @ lm_head_weight.T``
    target_ids      (M,)     realized next-token ids (``ce`` only)
    teacher_hidden  (M, H)   detached base final hidden state that produced the
                             teacher next-token distribution (``kl`` / ``tv``)
    teacher_weight  (V, H)   teacher output projection (defaults to ``lm_head_weight``)

and return a per-token loss vector ``(M,)`` in fp32. The caller is responsible
for the position-decay weighting, masking and normalization (see
``dflash_train_forward``).

Three interchangeable backends are provided and verified equal in the unit tests:

* ``backend="torch"`` -- a compact reference that materializes the ``(M, V)``
  logits and relies on autograd. Simplest and the golden reference.
* ``backend="chunked"`` -- a custom ``autograd.Function`` (adapted from the
  full-vocab reverse-KL/TV reference) that streams the vocab in chunks and
  recomputes logits in the backward, so the ``(M, V)`` slab is never
  materialized globally. Memory-efficient for large vocabularies.
* ``backend="triton"`` -- a fused Triton kernel for the softmax / divergence /
  per-logit gradient math (see ``_draft_loss_kernel``); falls back with a clear
  error when Triton or CUDA is unavailable. Validated against the references in
  ``tests/models/test_draft_loss.py``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - triton present in the CI image
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

__all__ = [
    "DRAFT_LOSS_TYPES",
    "ce_reference",
    "kl_reference",
    "tv_reference",
    "gac_reference",
    "ce_loss",
    "kl_loss",
    "tv_loss",
    "gac_loss",
    "ce_loss_triton",
    "kl_loss_triton",
    "tv_loss_triton",
    "gac_loss_triton",
    "is_triton_available",
    "compute_token_loss",
    "compute_token_loss_with_metrics",
    "student_argmax_and_ce",
    "student_teacher_tv",
    "e2e_multi_step_tv",
    "scheduled_temperature",
    "TEMPERATURE_SCHEDULERS",
    "TEMPERATURE_FLOOR",
]

DRAFT_LOSS_TYPES = ("ce", "kl", "tv", "gac")

_DEFAULT_CHUNK = 1024

# Supported schedules for the annealed student softmax temperature (see
# :func:`scheduled_temperature`).
TEMPERATURE_SCHEDULERS = ("constant", "cosine")

# Hard floor on the student softmax temperature ``tau``. The ``gac`` / ``e2e_gac``
# per-logit gradient scales as ``1 / tau`` (``d_logit = p_s * (A_tau - p_t) / tau``,
# see :func:`gac_reference`), so ``tau == 0`` would divide by zero, and ``tau -> 0``
# collapses ``softmax(z / tau)`` to a one-hot whose gradient is identically zero --
# the update then vanishes regardless of correctness. Clamping ``tau`` at this floor
# keeps the ``1 / tau`` scaling finite and leaves a usable (non-collapsed) gradient
# even when the annealing target ``loss_temperature_min`` is configured at ~0.
TEMPERATURE_FLOOR = 1e-2


def scheduled_temperature(
    initial: float,
    minimum: float,
    scheduler: str,
    step: int,
    total_steps: int,
    floor: float = TEMPERATURE_FLOOR,
) -> float:
    r"""Anneal the student softmax temperature ``tau`` as the global step advances.

    Mirrors an LR schedule but for the ``gac`` / ``e2e_gac`` greedy-acceptance loss's
    student temperature ``loss_temperature`` (the ``tau`` in
    ``A_tau = sum_v softmax(z_s / tau)_v p_t(v)``). Two schedules are supported:

    * ``"constant"``: always returns ``initial`` (the legacy static behavior).
    * ``"cosine"``: half-cosine decay from ``initial`` at ``step == 0`` down to
      ``minimum`` at ``step >= total_steps``::

          tau(t) = minimum + (initial - minimum) * 0.5 * (1 + cos(pi * t / total_steps))

      Annealing ``tau`` high -> low sharpens the relaxed acceptance ``A_tau`` toward
      the true greedy (argmax) serving objective ``p_t(arg max p_s)`` over training,
      while the warm (high-``tau``) start keeps the early gradient well-conditioned.

    The returned temperature is clamped at ``floor`` (see :data:`TEMPERATURE_FLOOR`)
    so ``tau`` stays strictly positive even when ``minimum`` is ~0: the gac gradient
    scales as ``1 / tau`` and a zero (or vanishing) ``tau`` would blow up / kill it.

    Args:
        initial: temperature at the start of training (the configured
            ``loss_temperature``).
        minimum: floor the cosine schedule anneals toward (``loss_temperature_min``).
            Ignored by the constant schedule.
        scheduler: ``"constant"`` or ``"cosine"``.
        step: current global training step (0-indexed progress along the schedule).
        total_steps: total scheduled steps (the cosine period). Non-positive values
            degrade gracefully to ``initial``.
        floor: hard lower bound applied to the result.

    Returns:
        The temperature ``tau`` to use for this step (float, ``>= floor``).
    """
    if scheduler not in TEMPERATURE_SCHEDULERS:
        raise ValueError(f"loss_temperature_scheduler must be one of {TEMPERATURE_SCHEDULERS}, got {scheduler!r}")
    if scheduler == "cosine" and total_steps > 0:
        progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        tau = minimum + (initial - minimum) * cosine
    else:  # constant, or a degenerate (<=0) horizon we cannot anneal over
        tau = initial
    return max(float(tau), float(floor))


def _logits_chunk(h: torch.Tensor, w: torch.Tensor, tau: float) -> torch.Tensor:
    """``(h @ w.T) / tau`` for one token chunk, returned in fp32.

    The matmul runs in the operands' (possibly bf16) dtype; the result is
    upcast to fp32 because the downstream log-sum-exp / softmax arithmetic is
    numerically sensitive. ``tau == 1.0`` skips the divide.
    """
    if h.dtype == torch.float32 and w.dtype == torch.float32:
        logits = h @ w.T
    else:
        h_cast = h.to(w.dtype) if h.dtype != w.dtype else h
        logits = (h_cast @ w.T).float()
    logits = logits.float()
    if tau != 1.0:
        logits = logits / tau
    return logits


# --------------------------------------------------------------------------- #
# Reference (materialized) implementations -- golden, autograd-friendly        #
# --------------------------------------------------------------------------- #


def ce_reference(
    s_h: torch.Tensor,
    s_w: torch.Tensor,
    target_ids: torch.Tensor,
    s_tau: float = 1.0,
) -> torch.Tensor:
    """Per-token hard-label cross-entropy ``-log p_s(y)``. Returns ``(M,)`` fp32."""
    logits = _logits_chunk(s_h, s_w, s_tau)
    return F.cross_entropy(logits, target_ids.reshape(-1).to(torch.long), reduction="none")


def kl_reference(
    s_h: torch.Tensor,
    s_w: torch.Tensor,
    t_h: torch.Tensor,
    t_w: torch.Tensor,
    direction: str = "forward",
    s_tau: float = 1.0,
    t_tau: float = 1.0,
) -> torch.Tensor:
    """Per-token KL between student/teacher distributions. Returns ``(M,)`` fp32.

    ``direction="forward"`` -> ``KL(p_t || p_s)`` (mode-covering);
    ``direction="reverse"`` -> ``KL(p_s || p_t)`` (mode-seeking). The teacher
    tensors are detached.
    """
    s_logits = _logits_chunk(s_h, s_w, s_tau)
    with torch.no_grad():
        t_logits = _logits_chunk(t_h.detach(), t_w.detach(), t_tau)
        t_logp = t_logits.log_softmax(dim=-1)
    s_logp = s_logits.log_softmax(dim=-1)
    if direction == "forward":
        t_p = t_logp.exp()
        return (t_p * (t_logp - s_logp)).sum(dim=-1)
    elif direction == "reverse":
        s_p = s_logp.exp()
        return (s_p * (s_logp - t_logp)).sum(dim=-1)
    raise ValueError(f"kl direction must be 'forward' or 'reverse', got {direction!r}")


def tv_reference(
    s_h: torch.Tensor,
    s_w: torch.Tensor,
    t_h: torch.Tensor,
    t_w: torch.Tensor,
    s_tau: float = 1.0,
    t_tau: float = 1.0,
) -> torch.Tensor:
    """Per-token total-variation ``(1/2) ||p_s - p_t||_1``. Returns ``(M,)`` fp32."""
    s_logits = _logits_chunk(s_h, s_w, s_tau)
    with torch.no_grad():
        t_logits = _logits_chunk(t_h.detach(), t_w.detach(), t_tau)
        t_p = t_logits.softmax(dim=-1)
    s_p = s_logits.softmax(dim=-1)
    return 0.5 * (s_p - t_p).abs().sum(dim=-1)


def gac_reference(
    s_h: torch.Tensor,
    s_w: torch.Tensor,
    t_h: torch.Tensor,
    t_w: torch.Tensor,
    s_tau: float = 1.0,
    t_tau: float = 1.0,
) -> torch.Tensor:
    r"""Per-token greedy-acceptance (GAC) loss ``1 - A_tau``. Returns ``(M,)`` fp32.

    ``A_tau = sum_v softmax(z_s / s_tau)_v * p_t(v)`` is the temperature-relaxed
    *greedy-draft* acceptance rate (arXiv:2606.12370): as ``s_tau -> 0`` the student
    softmax collapses to ``onehot(argmax z_s)`` and ``A_tau -> p_t(arg max p_s)`` -- the
    exact single-step acceptance of a **greedy** drafter under the verifier's rejection
    sampling (one-hot proposal ``q(x*) = 1`` makes ``min(1, p_t/q) = p_t(x*)``). This
    differs from ``tv`` (``1 - d_TV = sum_v min(p_s, p_t)``), which is the *sampled*-draft
    acceptance. The gradient (w.r.t. the pre-tau logit ``z_j``) is the softmax
    policy-gradient with baseline ``A_tau``::

        d(1 - A_tau) / d z_j = (g_j / s_tau) * (A_tau - p_t(j)),   g = softmax(z_s / s_tau)

    so only head candidates (non-negligible ``g_j``) that beat the current expected
    acceptance are pushed. The loss is returned as the "distance" ``1 - A_tau`` (like
    ``d_TV``) so it composes into the multi-step acceptance chain via
    :func:`e2e_multi_step_tv` (``alpha = 1 - (1 - A_tau) = A_tau``). Teacher tensors are
    detached.
    """
    s_logits = _logits_chunk(s_h, s_w, s_tau)
    with torch.no_grad():
        t_p = _logits_chunk(t_h.detach(), t_w.detach(), t_tau).softmax(dim=-1)
    g = s_logits.softmax(dim=-1)
    return 1.0 - (g * t_p).sum(dim=-1)


# --------------------------------------------------------------------------- #
# Chunked autograd Functions -- memory-efficient, no global (M, V) slab        #
#                                                                              #
# Each Function streams the M tokens in chunks. The forward computes the       #
# per-token loss and discards the (chunk, V) logits; the backward recomputes   #
# them in a no_grad block, derives the analytical per-logit gradient and       #
# accumulates d_s_h / d_s_w one chunk at a time. The per-logit gradient        #
# templates (teacher detached) are:                                            #
#                                                                              #
#   CE          dL/dz_v = (p_s,v - 1[v=y]) / s_tau                             #
#   KL forward  dL/dz_v = (p_s,v - p_t,v) / s_tau                              #
#   KL reverse  dL/dz_v = p_s,v * ((log p_s,v - log p_t,v) - KL) / s_tau       #
#   TV          dL/dz_v = p_s,v * (g_v - <g>_p) / s_tau,  g = (1/2) sign(...)   #
#                                                                              #
# where z = s_h @ s_w.T (pre-tau logits) so dz/d s_h = s_w, dz/d s_w = s_h.    #
# --------------------------------------------------------------------------- #


def _accumulate_hidden_weight_grads(
    d_logit: torch.Tensor,  # (T_c, V) fp32, grad w.r.t. pre-tau logits * upstream
    s_h_chunk: torch.Tensor,  # (T_c, H)
    s_w: torch.Tensor,  # (V, H)
    d_s_h: Optional[torch.Tensor],
    d_s_h_chunk_slice: slice,
    d_s_w_acc: Optional[torch.Tensor],
) -> None:
    """Backprop one chunk's logit-gradient into the hidden / weight buffers."""
    d_logit_cast = d_logit.to(s_w.dtype)
    if d_s_h is not None:
        d_h_chunk = d_logit_cast @ s_w  # (T_c, V) @ (V, H) = (T_c, H)
        d_s_h[d_s_h_chunk_slice] = d_h_chunk.to(d_s_h.dtype)
    if d_s_w_acc is not None:
        d_s_w_acc += (d_logit_cast.t() @ s_h_chunk.to(s_w.dtype)).float()


class _CEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_h, s_w, target_ids, s_tau, chunk_size):  # type: ignore[override]
        M, _ = s_h.shape
        V = s_w.shape[0]
        target_ids = target_ids.reshape(-1).to(torch.long).clamp(0, V - 1)
        loss = s_h.new_zeros(M, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                logits = _logits_chunk(s_h[start:end], s_w, s_tau)
                lse = torch.logsumexp(logits, dim=-1)
                tgt = logits.gather(-1, target_ids[start:end, None]).squeeze(-1)
                loss[start:end] = lse - tgt
        ctx.save_for_backward(s_h, s_w, target_ids)
        ctx.s_tau = float(s_tau)
        ctx.chunk_size = int(chunk_size)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):  # type: ignore[override]
        s_h, s_w, target_ids = ctx.saved_tensors
        s_tau, chunk_size = ctx.s_tau, ctx.chunk_size
        M, H = s_h.shape
        V = s_w.shape[0]
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return None, None, None, None, None
        d_s_h = torch.zeros_like(s_h) if need_dh else None
        d_s_w_acc = torch.zeros(V, H, device=s_w.device, dtype=torch.float32) if need_dw else None
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                logits = _logits_chunk(s_h[start:end], s_w, s_tau)
                p_s = logits.softmax(dim=-1)
                # d(-log p_s[y])/dz = p_s - onehot(y); subtract 1 at the target column.
                p_s.scatter_add_(-1, target_ids[start:end, None], p_s.new_full((end - start, 1), -1.0))
                d_logit = p_s * (grad_loss[start:end, None] / s_tau)
                _accumulate_hidden_weight_grads(d_logit, s_h[start:end], s_w, d_s_h, slice(start, end), d_s_w_acc)
        d_s_w = d_s_w_acc.to(s_w.dtype) if d_s_w_acc is not None else None
        return d_s_h, d_s_w, None, None, None


class _KLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_h, s_w, t_h, t_w, direction, s_tau, t_tau, chunk_size):  # type: ignore[override]
        M = s_h.shape[0]
        loss = s_h.new_zeros(M, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_logp = _logits_chunk(s_h[start:end], s_w, s_tau).log_softmax(dim=-1)
                t_logp = _logits_chunk(t_h[start:end], t_w, t_tau).log_softmax(dim=-1)
                if direction == "forward":
                    loss[start:end] = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
                else:
                    loss[start:end] = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)
        ctx.save_for_backward(s_h, s_w, t_h, t_w)
        ctx.direction = str(direction)
        ctx.s_tau, ctx.t_tau, ctx.chunk_size = float(s_tau), float(t_tau), int(chunk_size)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):  # type: ignore[override]
        s_h, s_w, t_h, t_w = ctx.saved_tensors
        direction, s_tau, t_tau, chunk_size = ctx.direction, ctx.s_tau, ctx.t_tau, ctx.chunk_size
        M, H = s_h.shape
        V = s_w.shape[0]
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return None, None, None, None, None, None, None, None
        d_s_h = torch.zeros_like(s_h) if need_dh else None
        d_s_w_acc = torch.zeros(V, H, device=s_w.device, dtype=torch.float32) if need_dw else None
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_logp = _logits_chunk(s_h[start:end], s_w, s_tau).log_softmax(dim=-1)
                t_logp = _logits_chunk(t_h[start:end], t_w, t_tau).log_softmax(dim=-1)
                p_s = s_logp.exp()
                if direction == "forward":
                    d_logit = p_s - t_logp.exp()
                else:
                    rkl = (p_s * (s_logp - t_logp)).sum(dim=-1, keepdim=True)
                    d_logit = p_s * ((s_logp - t_logp) - rkl)
                d_logit = d_logit * (grad_loss[start:end, None] / s_tau)
                _accumulate_hidden_weight_grads(d_logit, s_h[start:end], s_w, d_s_h, slice(start, end), d_s_w_acc)
        d_s_w = d_s_w_acc.to(s_w.dtype) if d_s_w_acc is not None else None
        return d_s_h, d_s_w, None, None, None, None, None, None


class _TVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_h, s_w, t_h, t_w, s_tau, t_tau, chunk_size):  # type: ignore[override]
        M = s_h.shape[0]
        loss = s_h.new_zeros(M, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_p = _logits_chunk(s_h[start:end], s_w, s_tau).softmax(dim=-1)
                t_p = _logits_chunk(t_h[start:end], t_w, t_tau).softmax(dim=-1)
                loss[start:end] = 0.5 * (s_p - t_p).abs().sum(dim=-1)
        ctx.save_for_backward(s_h, s_w, t_h, t_w)
        ctx.s_tau, ctx.t_tau, ctx.chunk_size = float(s_tau), float(t_tau), int(chunk_size)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):  # type: ignore[override]
        s_h, s_w, t_h, t_w = ctx.saved_tensors
        s_tau, t_tau, chunk_size = ctx.s_tau, ctx.t_tau, ctx.chunk_size
        M, H = s_h.shape
        V = s_w.shape[0]
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return None, None, None, None, None, None, None
        d_s_h = torch.zeros_like(s_h) if need_dh else None
        d_s_w_acc = torch.zeros(V, H, device=s_w.device, dtype=torch.float32) if need_dw else None
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_p = _logits_chunk(s_h[start:end], s_w, s_tau).softmax(dim=-1)
                t_p = _logits_chunk(t_h[start:end], t_w, t_tau).softmax(dim=-1)
                # sign(0) = 0 is the correct subgradient at p_s == p_t.
                g = 0.5 * torch.sign(s_p - t_p)
                g_bar = (s_p * g).sum(dim=-1, keepdim=True)
                d_logit = s_p * (g - g_bar)
                d_logit = d_logit * (grad_loss[start:end, None] / s_tau)
                _accumulate_hidden_weight_grads(d_logit, s_h[start:end], s_w, d_s_h, slice(start, end), d_s_w_acc)
        d_s_w = d_s_w_acc.to(s_w.dtype) if d_s_w_acc is not None else None
        return d_s_h, d_s_w, None, None, None, None, None


class _GACFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_h, s_w, t_h, t_w, s_tau, t_tau, chunk_size):  # type: ignore[override]
        M = s_h.shape[0]
        loss = s_h.new_zeros(M, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                g = _logits_chunk(s_h[start:end], s_w, s_tau).softmax(dim=-1)
                t_p = _logits_chunk(t_h[start:end], t_w, t_tau).softmax(dim=-1)
                loss[start:end] = 1.0 - (g * t_p).sum(dim=-1)
        ctx.save_for_backward(s_h, s_w, t_h, t_w)
        ctx.s_tau, ctx.t_tau, ctx.chunk_size = float(s_tau), float(t_tau), int(chunk_size)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):  # type: ignore[override]
        s_h, s_w, t_h, t_w = ctx.saved_tensors
        s_tau, t_tau, chunk_size = ctx.s_tau, ctx.t_tau, ctx.chunk_size
        M, H = s_h.shape
        V = s_w.shape[0]
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return None, None, None, None, None, None, None
        d_s_h = torch.zeros_like(s_h) if need_dh else None
        d_s_w_acc = torch.zeros(V, H, device=s_w.device, dtype=torch.float32) if need_dw else None
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                g = _logits_chunk(s_h[start:end], s_w, s_tau).softmax(dim=-1)
                t_p = _logits_chunk(t_h[start:end], t_w, t_tau).softmax(dim=-1)
                # d(1 - A_tau)/d(z/s_tau)_j = g_j * (A_tau - p_t(j)); the / s_tau below
                # converts the softmax-input gradient to the pre-tau logit gradient.
                a_tau = (g * t_p).sum(dim=-1, keepdim=True)
                d_logit = g * (a_tau - t_p)
                d_logit = d_logit * (grad_loss[start:end, None] / s_tau)
                _accumulate_hidden_weight_grads(d_logit, s_h[start:end], s_w, d_s_h, slice(start, end), d_s_w_acc)
        d_s_w = d_s_w_acc.to(s_w.dtype) if d_s_w_acc is not None else None
        return d_s_h, d_s_w, None, None, None, None, None


# --------------------------------------------------------------------------- #
# Triton fast path                                                             #
#                                                                              #
# A single fused kernel computes, per token row, the student (and teacher)     #
# log-sum-exp via an online reduction, then the per-token loss and the         #
# per-logit gradient ``d_logit`` into a caller-provided ``(chunk, V)`` buffer. #
# The ``logits = hidden @ weight.T`` matmul and the gradient matmuls stay in   #
# PyTorch (cuBLAS), chunked exactly like the native autograd.Function so no     #
# global ``(M, V)`` slab is ever allocated -- only the softmax / divergence    #
# math is offloaded to Triton.                                                 #
# --------------------------------------------------------------------------- #

# Loss selector passed to the kernel as a compile-time constant.
_MODE_CE = 0
_MODE_KL_FWD = 1
_MODE_KL_REV = 2
_MODE_TV = 3
_MODE_GAC = 4


def is_triton_available() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


def _require_triton():
    if not is_triton_available():
        raise RuntimeError(
            "Triton loss backend requires triton + CUDA. "
            "Use backend='chunked' (or 'torch') on CPU / when triton is missing."
        )


if _TRITON_AVAILABLE:

    @triton.jit
    def _sign(x):
        return (x > 0).to(tl.float32) - (x < 0).to(tl.float32)

    @triton.jit
    def _draft_loss_kernel(
        s_logit_ptr,  # (T, V) fp32 student logits (already / s_tau)
        t_logit_ptr,  # (T, V) fp32 teacher logits (already / t_tau); unused for CE
        target_ptr,  # (T,) int64 hard labels; unused for KL/TV (but read for metrics)
        grad_out_ptr,  # (T,) fp32 upstream grad on the per-token loss
        loss_ptr,  # (T,) fp32 per-token loss output
        d_logit_ptr,  # (T, V) fp32 grad w.r.t. *student* pre-tau logits output
        argmax_ptr,  # (T,) int64 student argmax index output (metrics only)
        metric_ce_ptr,  # (T,) fp32 hard-label CE at temperature 1 output (metrics only)
        metric_tv_ptr,  # (T,) fp32 per-token TV distance d_TV(p_s, p_t) output (COMPUTE_TV only)
        T,
        V,
        s_tau,
        stride_t,
        MODE: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        COMPUTE_METRICS: tl.constexpr,
        COMPUTE_TV: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= T:
            return
        s_row = s_logit_ptr + row * stride_t
        t_row = t_logit_ptr + row * stride_t

        # --- pass 1: student (and teacher) log-sum-exp, online over vocab tiles ---
        s_max = -float("inf")
        s_sum = 0.0
        t_max = -float("inf")
        t_sum = 0.0
        # Metrics (computed from the *raw* logits z = s * s_tau, i.e. temperature 1)
        # are folded into this same vocab sweep so no second lm_head projection is
        # needed: ``z_max`` / ``z_sum`` give the raw log-sum-exp for the hard-label
        # CE, and ``am_*`` track the raw argmax (== student argmax, tau-invariant).
        z_max = -float("inf")
        z_sum = 0.0
        am_val = -float("inf")
        am_idx = 0
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            s = tl.load(s_row + cols, mask=mask, other=-float("inf"))
            blk_max = tl.max(s, axis=0)
            new_max = tl.maximum(s_max, blk_max)
            s_sum = s_sum * tl.exp(s_max - new_max) + tl.sum(tl.exp(s - new_max), axis=0)
            s_max = new_max
            if COMPUTE_METRICS:
                z = s * s_tau
                blk_zmax = tl.max(z, axis=0)
                new_zmax = tl.maximum(z_max, blk_zmax)
                z_sum = z_sum * tl.exp(z_max - new_zmax) + tl.sum(tl.exp(z - new_zmax), axis=0)
                z_max = new_zmax
                blk_aidx = tl.argmax(s, axis=0)
                take = blk_max > am_val
                am_val = tl.where(take, blk_max, am_val)
                am_idx = tl.where(take, off + blk_aidx, am_idx)
            # Teacher LSE is needed for the loss (MODE != CE) and for the TV metric
            # (COMPUTE_TV, which also covers CE where the teacher is otherwise unused).
            if MODE != 0 or COMPUTE_TV:
                t = tl.load(t_row + cols, mask=mask, other=-float("inf"))
                blk_tmax = tl.max(t, axis=0)
                new_tmax = tl.maximum(t_max, blk_tmax)
                t_sum = t_sum * tl.exp(t_max - new_tmax) + tl.sum(tl.exp(t - new_tmax), axis=0)
                t_max = new_tmax
        s_lse = s_max + tl.log(s_sum)
        t_lse = t_max + tl.log(t_sum)
        go = tl.load(grad_out_ptr + row)

        if COMPUTE_METRICS:
            # Hard-label CE at temperature 1: logsumexp(z) - z[target], with z raw.
            tgt_m = tl.load(target_ptr + row)
            raw_lse = z_max + tl.log(z_sum)
            tgt_raw = tl.load(s_row + tgt_m) * s_tau
            tl.store(metric_ce_ptr + row, raw_lse - tgt_raw)
            tl.store(argmax_ptr + row, am_idx.to(tl.int64))

        if MODE == 0:  # CE: loss = lse - logit[target]
            tgt = tl.load(target_ptr + row)
            tl.store(loss_ptr + row, s_lse - tl.load(s_row + tgt))

        # reverse-KL needs RKL = sum_v p_s (log p_s - log p_t) for its gradient.
        rkl = 0.0
        if (MODE == 2) and COMPUTE_GRAD:
            for off in range(0, V, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                mask = cols < V
                s = tl.load(s_row + cols, mask=mask, other=0.0)
                t = tl.load(t_row + cols, mask=mask, other=0.0)
                lp_s = s - s_lse
                p_s = tl.exp(lp_s)
                rkl += tl.sum(tl.where(mask, p_s * (lp_s - (t - t_lse)), 0.0), axis=0)

        # TV needs <g>_p = sum_v p_s * g for its gradient.
        g_bar = 0.0
        if (MODE == 3) and COMPUTE_GRAD:
            for off in range(0, V, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                mask = cols < V
                p_s = tl.exp(tl.load(s_row + cols, mask=mask, other=-float("inf")) - s_lse)
                p_t = tl.exp(tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse)
                g = 0.5 * _sign(p_s - p_t)
                g_bar += tl.sum(tl.where(mask, p_s * g, 0.0), axis=0)

        # GAC needs A_tau = sum_v p_s * p_t for its gradient (the REINFORCE baseline),
        # a full-row reduction like TV's g_bar / reverse-KL's rkl.
        a_gac = 0.0
        if (MODE == 4) and COMPUTE_GRAD:
            for off in range(0, V, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                mask = cols < V
                p_s = tl.exp(tl.load(s_row + cols, mask=mask, other=-float("inf")) - s_lse)
                p_t = tl.exp(tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse)
                a_gac += tl.sum(tl.where(mask, p_s * p_t, 0.0), axis=0)

        # --- pass 2: loss accumulation (KL/TV/GAC) + per-logit gradient ---
        # The rejection-sampling acceptance metric rides this same sweep when
        # COMPUTE_TV: tv_acc = 0.5 * sum_v |p_s - p_t| = d_TV(p_s, p_t) (== 1 - accept).
        # For KL it reuses the teacher probs already loaded for the loss; for CE it loads
        # the teacher only here. COMPUTE_TV is never set for MODE == TV (the loss is the
        # TV distance, reused directly by the caller), so no branch is needed there.
        loss_acc = 0.0
        tv_acc = 0.0
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            lp_s = tl.load(s_row + cols, mask=mask, other=-float("inf")) - s_lse
            p_s = tl.exp(lp_s)
            if MODE == 0:  # CE
                if COMPUTE_TV:
                    p_t = tl.exp(tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse)
                    tv_acc += tl.sum(tl.where(mask, 0.5 * tl.abs(p_s - p_t), 0.0), axis=0)
                tgt = tl.load(target_ptr + row)
                d = p_s - (cols == tgt).to(tl.float32)
            elif MODE == 1:  # forward KL: sum p_t (log p_t - log p_s)
                lp_t = tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse
                p_t = tl.exp(lp_t)
                loss_acc += tl.sum(tl.where(mask, p_t * (lp_t - lp_s), 0.0), axis=0)
                if COMPUTE_TV:
                    tv_acc += tl.sum(tl.where(mask, 0.5 * tl.abs(p_s - p_t), 0.0), axis=0)
                d = p_s - p_t
            elif MODE == 2:  # reverse KL: sum p_s (log p_s - log p_t)
                lp_t = tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse
                loss_acc += tl.sum(tl.where(mask, p_s * (lp_s - lp_t), 0.0), axis=0)
                if COMPUTE_TV:
                    p_t = tl.exp(lp_t)
                    tv_acc += tl.sum(tl.where(mask, 0.5 * tl.abs(p_s - p_t), 0.0), axis=0)
                d = p_s * ((lp_s - lp_t) - rkl)
            elif MODE == 3:  # TV: 0.5 sum |p_s - p_t|
                p_t = tl.exp(tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse)
                loss_acc += tl.sum(tl.where(mask, 0.5 * tl.abs(p_s - p_t), 0.0), axis=0)
                d = p_s * (0.5 * _sign(p_s - p_t) - g_bar)
            else:  # GAC: A_tau = sum p_s * p_t ; loss = 1 - A_tau
                p_t = tl.exp(tl.load(t_row + cols, mask=mask, other=-float("inf")) - t_lse)
                loss_acc += tl.sum(tl.where(mask, p_s * p_t, 0.0), axis=0)
                if COMPUTE_TV:
                    tv_acc += tl.sum(tl.where(mask, 0.5 * tl.abs(p_s - p_t), 0.0), axis=0)
                d = p_s * (a_gac - p_t)
            if COMPUTE_GRAD:
                tl.store(d_logit_ptr + row * stride_t + cols, (d * go) / s_tau, mask=mask)

        if MODE == 4:  # GAC loss is 1 - A_tau (A_tau accumulated into loss_acc above)
            tl.store(loss_ptr + row, 1.0 - loss_acc)
        elif MODE != 0:
            tl.store(loss_ptr + row, loss_acc)
        if COMPUTE_TV:
            tl.store(metric_tv_ptr + row, tv_acc)


def _launch(mode, s_logits, t_logits, target_ids, grad_out, compute_grad, s_tau, compute_metrics=False, compute_tv=False):
    """Run the fused kernel over one ``(T, V)`` logit chunk.

    Returns ``(loss, d_logit, (argmax, metric_ce, metric_tv))`` -- ``d_logit`` is
    ``None`` when ``compute_grad`` is False; ``argmax`` / ``metric_ce`` are ``None``
    when ``compute_metrics`` is False; ``metric_tv`` is ``None`` unless ``compute_tv``.
    The metrics (student argmax + hard-label CE at temperature 1, and the per-token TV
    distance ``d_TV(p_s, p_t)``) are produced inside the same kernel sweep that computes
    the loss, so they cost no extra ``lm_head`` projection (for CE the TV metric only
    adds a teacher load, since CE's loss has no teacher term). ``compute_tv`` requires a
    real ``t_logits``.

    All pointer inputs are forced contiguous: the kernel addresses rows / labels
    with unit stride, but the upstream grad handed to ``backward`` is often a
    stride-0 broadcast (e.g. from ``loss.sum()``), which would otherwise make
    ``grad_out_ptr + row`` read out of bounds.
    """
    s_logits = s_logits.contiguous()
    T, V = s_logits.shape
    loss = torch.empty(T, dtype=torch.float32, device=s_logits.device)
    d_logit = torch.empty_like(s_logits) if compute_grad else s_logits
    if t_logits is None:
        t_logits = s_logits  # CE (no TV): pointer must be valid but is never read
    else:
        t_logits = t_logits.contiguous()
    if target_ids is None:
        target_ids = torch.zeros(T, dtype=torch.int64, device=s_logits.device)
    else:
        target_ids = target_ids.contiguous()
    if grad_out is None:
        grad_out = torch.ones(T, dtype=torch.float32, device=s_logits.device)
    else:
        grad_out = grad_out.contiguous()
    if compute_metrics:
        argmax = torch.empty(T, dtype=torch.int64, device=s_logits.device)
        metric_ce = torch.empty(T, dtype=torch.float32, device=s_logits.device)
    else:
        # Unused placeholders (never dereferenced: the metric stores are compiled
        # out when COMPUTE_METRICS is False).
        argmax = target_ids
        metric_ce = loss
    metric_tv = torch.empty(T, dtype=torch.float32, device=s_logits.device) if compute_tv else loss
    block_v = min(triton.next_power_of_2(V), 8192)
    _draft_loss_kernel[(T,)](
        s_logits,
        t_logits,
        target_ids,
        grad_out,
        loss,
        d_logit,
        argmax,
        metric_ce,
        metric_tv,
        T,
        V,
        float(s_tau),
        s_logits.stride(0),
        MODE=mode,
        COMPUTE_GRAD=compute_grad,
        COMPUTE_METRICS=compute_metrics,
        COMPUTE_TV=compute_tv,
        BLOCK_V=block_v,
    )
    metrics = (
        argmax if compute_metrics else None,
        metric_ce if compute_metrics else None,
        metric_tv if compute_tv else None,
    )
    return loss, (d_logit if compute_grad else None), metrics


class _TritonFn(torch.autograd.Function):
    """Chunked student/teacher loss using the Triton softmax/divergence kernel.

    ``t_h`` / ``t_w`` are ignored for CE (``mode == _MODE_CE``); ``target_ids`` is
    ignored for KL / TV. Both are still passed (as valid tensors) so the autograd
    graph has stable, hashable inputs.
    """

    @staticmethod
    def forward(ctx, s_h, s_w, t_h, t_w, target_ids, mode, s_tau, t_tau, chunk_size):  # type: ignore[override]
        _require_triton()
        M = s_h.shape[0]
        is_ce = mode == _MODE_CE
        loss = s_h.new_zeros(M, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_logits = _logits_chunk(s_h[start:end], s_w, s_tau)
                t_logits = None if is_ce else _logits_chunk(t_h[start:end], t_w, t_tau)
                tgt = target_ids[start:end] if is_ce else None
                chunk_loss, _, _ = _launch(mode, s_logits, t_logits, tgt, None, False, s_tau)
                loss[start:end] = chunk_loss
        ctx.save_for_backward(s_h, s_w, t_h, t_w, target_ids)
        ctx.mode = int(mode)
        ctx.is_ce = bool(is_ce)
        ctx.s_tau, ctx.t_tau, ctx.chunk_size = float(s_tau), float(t_tau), int(chunk_size)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):  # type: ignore[override]
        s_h, s_w, t_h, t_w, target_ids = ctx.saved_tensors
        mode, s_tau, t_tau, chunk_size = ctx.mode, ctx.s_tau, ctx.t_tau, ctx.chunk_size
        M, H = s_h.shape
        V = s_w.shape[0]
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return None, None, None, None, None, None, None, None, None
        d_s_h = torch.zeros_like(s_h) if need_dh else None
        d_s_w_acc = torch.zeros(V, H, device=s_w.device, dtype=torch.float32) if need_dw else None
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_logits = _logits_chunk(s_h[start:end], s_w, s_tau)
                t_logits = None if ctx.is_ce else _logits_chunk(t_h[start:end], t_w, t_tau)
                tgt = target_ids[start:end] if ctx.is_ce else None
                _, d_logit, _ = _launch(mode, s_logits, t_logits, tgt, grad_loss[start:end], True, s_tau)
                d_logit_cast = d_logit.to(s_w.dtype)
                if d_s_h is not None:
                    d_s_h[start:end] = (d_logit_cast @ s_w).to(d_s_h.dtype)
                if d_s_w_acc is not None:
                    d_s_w_acc += (d_logit_cast.t() @ s_h[start:end].to(s_w.dtype)).float()
        d_s_w = d_s_w_acc.to(s_w.dtype) if d_s_w_acc is not None else None
        return d_s_h, d_s_w, None, None, None, None, None, None, None


class _TritonLossMetricsFn(torch.autograd.Function):
    """Like :class:`_TritonFn`, but the fused kernel *also* returns the no-grad
    metrics (student argmax-correctness + hard-label CE at temperature 1, and -- when
    ``compute_tv`` -- the per-token TV distance ``d_TV(p_s, p_t)``) computed from the
    very same logit sweep, so the metrics no longer cost a second ``lm_head`` projection
    (the old ``student_argmax_and_ce`` pass). For CE the TV metric only adds a teacher
    load to the sweep (CE's loss itself has no teacher term).

    Returns ``(loss, correct, ce, tv)``; ``correct`` / ``ce`` / ``tv`` are marked
    non-differentiable (``tv`` is a zeros placeholder when ``compute_tv`` is False). The
    backward is identical to :class:`_TritonFn` -- only the loss carries gradient.
    """

    @staticmethod
    def forward(ctx, s_h, s_w, t_h, t_w, target_ids, mode, s_tau, t_tau, chunk_size, compute_tv):  # type: ignore[override]
        _require_triton()
        M = s_h.shape[0]
        V = s_w.shape[0]
        is_ce = mode == _MODE_CE
        # Teacher logits are read for the loss (KL/TV) and for the TV metric (all modes).
        need_teacher = (not is_ce) or bool(compute_tv)
        safe_tgt = target_ids.reshape(-1).to(torch.int64).clamp(0, V - 1)
        loss = s_h.new_zeros(M, dtype=torch.float32)
        ce = s_h.new_zeros(M, dtype=torch.float32)
        argmax = torch.zeros(M, dtype=torch.int64, device=s_h.device)
        tv = s_h.new_zeros(M, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_logits = _logits_chunk(s_h[start:end], s_w, s_tau)
                t_logits = _logits_chunk(t_h[start:end], t_w, t_tau) if need_teacher else None
                chunk_loss, _, (chunk_argmax, chunk_ce, chunk_tv) = _launch(
                    mode, s_logits, t_logits, safe_tgt[start:end], None, False, s_tau,
                    compute_metrics=True, compute_tv=bool(compute_tv),
                )
                loss[start:end] = chunk_loss
                ce[start:end] = chunk_ce
                argmax[start:end] = chunk_argmax
                if compute_tv:
                    tv[start:end] = chunk_tv
        correct = argmax == safe_tgt
        ctx.save_for_backward(s_h, s_w, t_h, t_w, safe_tgt)
        ctx.mode = int(mode)
        ctx.is_ce = bool(is_ce)
        ctx.s_tau, ctx.t_tau, ctx.chunk_size = float(s_tau), float(t_tau), int(chunk_size)
        ctx.mark_non_differentiable(correct, ce, tv)
        return loss, correct, ce, tv

    @staticmethod
    def backward(ctx, grad_loss, grad_correct, grad_ce, grad_tv):  # type: ignore[override]
        # Only ``loss`` is differentiable; ``correct`` / ``ce`` / ``tv`` are metrics.
        s_h, s_w, t_h, t_w, target_ids = ctx.saved_tensors
        mode, s_tau, t_tau, chunk_size = ctx.mode, ctx.s_tau, ctx.t_tau, ctx.chunk_size
        M, H = s_h.shape
        V = s_w.shape[0]
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return None, None, None, None, None, None, None, None, None, None
        d_s_h = torch.zeros_like(s_h) if need_dh else None
        d_s_w_acc = torch.zeros(V, H, device=s_w.device, dtype=torch.float32) if need_dw else None
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                s_logits = _logits_chunk(s_h[start:end], s_w, s_tau)
                t_logits = None if ctx.is_ce else _logits_chunk(t_h[start:end], t_w, t_tau)
                tgt = target_ids[start:end] if ctx.is_ce else None
                _, d_logit, _ = _launch(mode, s_logits, t_logits, tgt, grad_loss[start:end], True, s_tau)
                d_logit_cast = d_logit.to(s_w.dtype)
                if d_s_h is not None:
                    d_s_h[start:end] = (d_logit_cast @ s_w).to(d_s_h.dtype)
                if d_s_w_acc is not None:
                    d_s_w_acc += (d_logit_cast.t() @ s_h[start:end].to(s_w.dtype)).float()
        d_s_w = d_s_w_acc.to(s_w.dtype) if d_s_w_acc is not None else None
        return d_s_h, d_s_w, None, None, None, None, None, None, None, None


def _empty_teacher_like(s_h, s_w):
    """Placeholder teacher tensors for the CE path (never read by the kernel)."""
    return s_h.new_zeros((0, s_h.shape[1])), s_w


def ce_loss_triton(s_h, s_w, target_ids, s_tau=1.0, chunk_size=_DEFAULT_CHUNK):
    _require_triton()
    t_h, t_w = _empty_teacher_like(s_h, s_w)
    tgt = target_ids.reshape(-1).to(torch.int64).clamp(0, s_w.shape[0] - 1)
    return _TritonFn.apply(s_h, s_w, t_h, t_w, tgt, _MODE_CE, s_tau, 1.0, chunk_size)


def kl_loss_triton(s_h, s_w, t_h, t_w, direction="forward", s_tau=1.0, t_tau=1.0, chunk_size=_DEFAULT_CHUNK):
    _require_triton()
    mode = _MODE_KL_FWD if direction == "forward" else _MODE_KL_REV
    dummy_tgt = torch.zeros(s_h.shape[0], dtype=torch.int64, device=s_h.device)
    return _TritonFn.apply(s_h, s_w, t_h, t_w, dummy_tgt, mode, s_tau, t_tau, chunk_size)


def tv_loss_triton(s_h, s_w, t_h, t_w, s_tau=1.0, t_tau=1.0, chunk_size=_DEFAULT_CHUNK):
    _require_triton()
    dummy_tgt = torch.zeros(s_h.shape[0], dtype=torch.int64, device=s_h.device)
    return _TritonFn.apply(s_h, s_w, t_h, t_w, dummy_tgt, _MODE_TV, s_tau, t_tau, chunk_size)


def gac_loss_triton(s_h, s_w, t_h, t_w, s_tau=1.0, t_tau=1.0, chunk_size=_DEFAULT_CHUNK):
    _require_triton()
    dummy_tgt = torch.zeros(s_h.shape[0], dtype=torch.int64, device=s_h.device)
    return _TritonFn.apply(s_h, s_w, t_h, t_w, dummy_tgt, _MODE_GAC, s_tau, t_tau, chunk_size)


# --------------------------------------------------------------------------- #
# Public per-loss wrappers                                                     #
# --------------------------------------------------------------------------- #


def ce_loss(s_h, s_w, target_ids, s_tau=1.0, chunk_size=_DEFAULT_CHUNK, backend="chunked"):
    if backend == "torch":
        return ce_reference(s_h, s_w, target_ids, s_tau)
    if backend == "triton":
        return ce_loss_triton(s_h, s_w, target_ids, s_tau, chunk_size)
    return _CEFn.apply(s_h, s_w, target_ids, s_tau, chunk_size)


def kl_loss(s_h, s_w, t_h, t_w, direction="forward", s_tau=1.0, t_tau=1.0, chunk_size=_DEFAULT_CHUNK, backend="chunked"):
    if backend == "torch":
        return kl_reference(s_h, s_w, t_h, t_w, direction, s_tau, t_tau)
    if backend == "triton":
        return kl_loss_triton(s_h, s_w, t_h.detach(), t_w.detach(), direction, s_tau, t_tau, chunk_size)
    return _KLFn.apply(s_h, s_w, t_h.detach(), t_w.detach(), direction, s_tau, t_tau, chunk_size)


def tv_loss(s_h, s_w, t_h, t_w, s_tau=1.0, t_tau=1.0, chunk_size=_DEFAULT_CHUNK, backend="chunked"):
    if backend == "torch":
        return tv_reference(s_h, s_w, t_h, t_w, s_tau, t_tau)
    if backend == "triton":
        return tv_loss_triton(s_h, s_w, t_h.detach(), t_w.detach(), s_tau, t_tau, chunk_size)
    return _TVFn.apply(s_h, s_w, t_h.detach(), t_w.detach(), s_tau, t_tau, chunk_size)


def gac_loss(s_h, s_w, t_h, t_w, s_tau=1.0, t_tau=1.0, chunk_size=_DEFAULT_CHUNK, backend="chunked"):
    if backend == "torch":
        return gac_reference(s_h, s_w, t_h, t_w, s_tau, t_tau)
    if backend == "triton":
        return gac_loss_triton(s_h, s_w, t_h.detach(), t_w.detach(), s_tau, t_tau, chunk_size)
    return _GACFn.apply(s_h, s_w, t_h.detach(), t_w.detach(), s_tau, t_tau, chunk_size)


def compute_token_loss(
    loss_type: str,
    student_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    target_ids: Optional[torch.Tensor] = None,
    teacher_hidden: Optional[torch.Tensor] = None,
    teacher_weight: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    teacher_temperature: float = 1.0,
    kl_direction: str = "forward",
    chunk_size: int = _DEFAULT_CHUNK,
    backend: str = "chunked",
) -> torch.Tensor:
    """Dispatch the per-token DFlash loss by ``loss_type``. Returns ``(M,)`` fp32.

    Args:
        loss_type: one of ``"ce"`` / ``"kl"`` / ``"tv"``.
        student_hidden: ``(M, H)`` gradient-bearing draft hidden states.
        lm_head_weight: ``(V, H)`` shared output projection (caller detaches it).
        target_ids: ``(M,)`` next-token ids; required for ``ce``.
        teacher_hidden: ``(M, H)`` detached teacher final hidden; required for
            ``kl`` / ``tv``.
        teacher_weight: ``(V, H)`` teacher projection; defaults to
            ``lm_head_weight``.
        temperature / teacher_temperature: student / teacher softmax temperatures.
        kl_direction: ``"forward"`` (``KL(p_t||p_s)``) or ``"reverse"``.
        chunk_size: token chunk for the memory-efficient backends.
        backend: ``"chunked"`` (default) / ``"torch"`` / ``"triton"``.
    """
    if student_hidden.shape[0] == 0:
        return student_hidden.new_zeros(0, dtype=torch.float32)

    if loss_type == "ce":
        if target_ids is None:
            raise ValueError("loss_type='ce' requires target_ids")
        return ce_loss(student_hidden, lm_head_weight, target_ids, temperature, chunk_size, backend)

    if teacher_hidden is None:
        raise ValueError(f"loss_type={loss_type!r} requires teacher_hidden")
    t_w = teacher_weight if teacher_weight is not None else lm_head_weight

    if loss_type == "kl":
        return kl_loss(
            student_hidden,
            lm_head_weight,
            teacher_hidden,
            t_w,
            kl_direction,
            temperature,
            teacher_temperature,
            chunk_size,
            backend,
        )
    if loss_type == "tv":
        return tv_loss(
            student_hidden, lm_head_weight, teacher_hidden, t_w, temperature, teacher_temperature, chunk_size, backend
        )
    if loss_type == "gac":
        return gac_loss(
            student_hidden, lm_head_weight, teacher_hidden, t_w, temperature, teacher_temperature, chunk_size, backend
        )
    raise ValueError(f"Unknown draft loss_type {loss_type!r}; expected one of {DRAFT_LOSS_TYPES}")


def compute_token_loss_with_metrics(
    loss_type: str,
    student_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    target_ids: torch.Tensor,
    teacher_hidden: Optional[torch.Tensor] = None,
    teacher_weight: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    teacher_temperature: float = 1.0,
    kl_direction: str = "forward",
    chunk_size: int = _DEFAULT_CHUNK,
    backend: str = "chunked",
    compute_tv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Per-token loss **and** the logging metrics in one shot.

    Returns ``(loss, correct, ce, tv)`` where ``loss`` is the same gradient-bearing
    ``(M,)`` vector as :func:`compute_token_loss`, ``correct`` is the per-token
    ``(student_argmax == target)`` boolean, ``ce`` is the hard-label cross-entropy at
    temperature 1 -- i.e. exactly what :func:`student_argmax_and_ce` returns, but
    computed *without a second* ``lm_head`` projection -- and ``tv`` is the per-token
    total-variation distance ``d_TV(p_s, p_t)`` between the student and teacher
    next-token distributions (the rejection-sampling per-step acceptance is
    ``1 - d_TV``; Bebop, arXiv:2606.12370). ``tv`` is ``None`` unless ``compute_tv`` is
    set and a teacher distribution is available.

    For ``backend="triton"`` the metrics are folded into the fused loss kernel's
    existing vocab sweep (the optimization): for ``kl`` / ``tv`` the TV metric reuses
    the teacher probabilities the loss already streams, and for ``ce`` it only adds a
    teacher load (``tv`` loss reuses the loss value directly). For ``"chunked"`` /
    ``"torch"`` (and CPU / no-triton) it transparently falls back to
    ``compute_token_loss`` followed by ``student_argmax_and_ce`` (+ a chunked TV pass)
    -- identical numbers, just not fused.

    ``target_ids`` is required for *all* loss types here (the metrics always need the
    realized next token), unlike :func:`compute_token_loss` where ``kl`` / ``tv`` do
    not consume it for the loss itself.
    """
    if target_ids is None:
        raise ValueError("compute_token_loss_with_metrics requires target_ids for the metrics")
    if loss_type not in DRAFT_LOSS_TYPES:
        raise ValueError(f"Unknown draft loss_type {loss_type!r}; expected one of {DRAFT_LOSS_TYPES}")

    M = student_hidden.shape[0]
    if M == 0:
        empty = student_hidden.new_zeros(0, dtype=torch.float32)
        tv = empty.clone() if compute_tv else None
        return empty, torch.zeros(0, dtype=torch.bool, device=student_hidden.device), empty.clone(), tv

    if loss_type != "ce" and teacher_hidden is None:
        raise ValueError(f"loss_type={loss_type!r} requires teacher_hidden")

    # The rejection-sampling TV metric needs both distributions. It is available when
    # the loss is TV itself (reuse) or a teacher distribution is supplied.
    want_tv = compute_tv and (loss_type == "tv" or teacher_hidden is not None)
    # For the ``tv`` loss the per-token loss *is* d_TV, so reuse it (never recompute).
    reuse_tv_from_loss = want_tv and loss_type == "tv"

    # Fused fast path: the triton kernel emits the metrics alongside the loss.
    if backend == "triton" and is_triton_available():
        if loss_type == "ce":
            mode = _MODE_CE
            if want_tv:
                t_w = (teacher_weight if teacher_weight is not None else lm_head_weight).detach()
                t_h = teacher_hidden.detach()
                kernel_tv = True
            else:
                t_h, t_w = _empty_teacher_like(student_hidden, lm_head_weight)
                kernel_tv = False
        else:
            t_w = (teacher_weight if teacher_weight is not None else lm_head_weight).detach()
            t_h = teacher_hidden.detach()
            if loss_type == "kl":
                mode = _MODE_KL_FWD if kl_direction == "forward" else _MODE_KL_REV
            elif loss_type == "gac":
                mode = _MODE_GAC
            else:  # tv
                mode = _MODE_TV
            kernel_tv = want_tv and not reuse_tv_from_loss  # tv loss reuses the loss value
        loss, correct, ce, tv_raw = _TritonLossMetricsFn.apply(
            student_hidden, lm_head_weight, t_h, t_w, target_ids, mode,
            temperature, teacher_temperature, chunk_size, kernel_tv,
        )
        if reuse_tv_from_loss:
            tv = loss.detach()
        elif kernel_tv:
            tv = tv_raw
        else:
            tv = None
        return loss, correct, ce, tv

    # Fallback: unfused but identical numbers (the loss backend + the separate
    # metrics pass). Used on CPU / when triton is unavailable, and for the
    # ``torch`` / ``chunked`` reference backends.
    loss = compute_token_loss(
        loss_type,
        student_hidden,
        lm_head_weight,
        target_ids=target_ids,
        teacher_hidden=teacher_hidden,
        teacher_weight=teacher_weight,
        temperature=temperature,
        teacher_temperature=teacher_temperature,
        kl_direction=kl_direction,
        chunk_size=chunk_size,
        backend=backend,
    )
    correct, ce = student_argmax_and_ce(student_hidden, lm_head_weight, target_ids, chunk_size)
    if reuse_tv_from_loss:
        tv = loss.detach()
    elif want_tv:
        tv = student_teacher_tv(
            student_hidden,
            lm_head_weight,
            teacher_hidden,
            teacher_weight if teacher_weight is not None else lm_head_weight,
            temperature,
            teacher_temperature,
            chunk_size,
        )
    else:
        tv = None
    return loss, correct, ce, tv


@torch.no_grad()
def student_argmax_and_ce(
    s_h: torch.Tensor,
    s_w: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = _DEFAULT_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token ``(argmax == target)`` correctness and hard-label CE, no grad.

    Used for the DFlash metrics (accuracy / acceptance length / per-position CE)
    independently of the training loss type, so the metrics stay comparable
    across the ``ce`` / ``kl`` / ``tv`` runs. Streams the vocab in chunks to
    avoid a global ``(M, V)`` slab.
    """
    M = s_h.shape[0]
    V = s_w.shape[0]
    target_ids = target_ids.reshape(-1).to(torch.long)
    correct = torch.zeros(M, dtype=torch.bool, device=s_h.device)
    ce = s_h.new_zeros(M, dtype=torch.float32)
    safe_targets = target_ids.clamp(0, V - 1)
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        logits = _logits_chunk(s_h[start:end], s_w, 1.0)
        lse = torch.logsumexp(logits, dim=-1)
        tgt = logits.gather(-1, safe_targets[start:end, None]).squeeze(-1)
        ce[start:end] = lse - tgt
        correct[start:end] = logits.argmax(dim=-1) == safe_targets[start:end]
    return correct, ce


@torch.no_grad()
def student_teacher_tv(
    s_h: torch.Tensor,
    s_w: torch.Tensor,
    t_h: torch.Tensor,
    t_w: torch.Tensor,
    s_tau: float = 1.0,
    t_tau: float = 1.0,
    chunk_size: int = _DEFAULT_CHUNK,
) -> torch.Tensor:
    """Per-token TV distance ``0.5 * ||p_s - p_t||_1``, no grad, streamed in chunks.

    The unfused metrics fallback (CPU / no-triton / ``torch`` / ``chunked`` backends)
    for the rejection-sampling acceptance metric. Numerically identical to
    :func:`tv_reference` but computed without materializing a global ``(M, V)`` slab.
    """
    M = s_h.shape[0]
    tv = s_h.new_zeros(M, dtype=torch.float32)
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        p_s = _logits_chunk(s_h[start:end], s_w, s_tau).softmax(dim=-1)
        p_t = _logits_chunk(t_h[start:end], t_w, t_tau).softmax(dim=-1)
        tv[start:end] = 0.5 * (p_s - p_t).abs().sum(dim=-1)
    return tv


def e2e_multi_step_tv(
    tv: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""End-to-end multi-step TV loss per block (Bebop, arXiv:2606.12370 Eq. 13).

    For a ``\gamma``-step draft block the expected acceptance length under rejection
    sampling is ``E[L] = \sum_{j=1}^{\gamma} \prod_{i=1}^{j} \alpha_i`` with the
    per-step acceptance ``\alpha_i = 1 - d_TV(p_i, q_i)``. Optimizing the averaged
    per-step TV ``(1/\gamma) \sum_i d_TV_i`` ignores this multiplicative coupling;
    the e2e loss instead directly maximizes the normalized acceptance length::

        L_e2e = 1 - (1 / \gamma) * \sum_{j=1}^{\gamma} \prod_{i=1}^{j} (1 - d_TV_i).

    Earlier steps are weighted more heavily (they appear in more product terms) and
    the weighting is *dynamic*: a step that currently limits acceptance shrinks the
    products of all later steps, so the gradient automatically concentrates there.

    Args:
        tv: ``(N, K)`` per-step TV distances ``d_TV(p_i, q_i)`` for ``N`` blocks of
            up to ``K`` draft steps. Differentiable w.r.t. the draft.
        valid: ``(N, K)`` ``{0, 1}`` step-validity mask. Verification accepts a
            contiguous prefix, so only the leading run of valid steps counts: the
            cumulative product of ``valid`` drops every step at/after the first
            invalid one, and ``\gamma`` is that contiguous valid-prefix length.

    Returns:
        ``(e2e, gamma)``: per-block e2e TV loss ``(N,)`` and the contiguous
        valid-step count ``(N,)`` (``gamma == 0`` blocks return loss ``1.0`` and
        should be masked out / zero-weighted by the caller).
    """
    valid = valid.to(tv.dtype)
    # alpha = 1 - d_TV on valid steps; 1 (transparent in the product) elsewhere.
    alpha = 1.0 - tv * valid
    cum_alpha = torch.cumprod(alpha, dim=1)  # prod_{i<=j} alpha_i
    prefix = torch.cumprod(valid, dim=1)  # 1 only on the contiguous valid prefix
    gamma = prefix.sum(dim=1)
    acc_len = (prefix * cum_alpha).sum(dim=1)  # sum_j prod_{i<=j} alpha_i over the prefix
    e2e = 1.0 - acc_len / gamma.clamp(min=1.0)
    return e2e, gamma
