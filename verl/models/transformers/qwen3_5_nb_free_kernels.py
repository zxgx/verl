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

"""Token-count-independent drop-in replacements for FLA's GatedDeltaNet kernels.

Qwen3.5's linear-attention (``GatedDeltaNet``) layers dispatch to three families of
FLA Triton kernels: L2-norm (``l2norm_fwd/bwd``), the fused gated (RMS)Norm
(``layer_norm_gated_fwd/bwd``, exposed as ``rms_norm_gated``) and the varlen causal
conv1d (``causal_conv1d_fwd/bwd``). Each of those kernels declares an ``NB``
``tl.constexpr`` argument and lists it in the ``@triton.autotune(key=[...])``:

    l2norm / layer_norm_gated : ``NB = triton.cdiv(T, 2048)``
    causal_conv1d             : ``NB = triton.cdiv(B * T, 1024)``

where ``T`` (``B * T`` for conv) is the **total packed token count** of the micro
batch. Crucially ``NB`` is *never referenced inside the kernel bodies* — it only
feeds the autotune key. Because it is a ``constexpr``, Triton additionally emits a
**separate compiled specialization for every distinct ``NB`` value**, independent
of the autotune key. Under RL (``use_dynamic_bsz=False``, fixed number of
sequences per micro-batch) the token count varies every micro-batch, so ``NB``
keeps crossing bucket boundaries and the kernels re-autotune + recompile long past
warmup (observed at step 7/8 in production traces).

This module provides wrapper functions with the **same signatures** as the FLA
wrappers, reusing FLA's exact (unchanged) kernel bodies, but pinning ``NB`` to a
single constant :data:`_NB_CONST`. Since ``NB`` is unused, this is numerically
identical to FLA (verified by the precision benchmark) while collapsing autotune
and JIT specialization to a single entry — the kernels compile/autotune once and
never again, regardless of sequence length.

:func:`apply_qwen3_5_nb_free_kernel_patch` installs these wrappers at the exact
call sites FLA uses for Qwen3.5's ``chunk_gated_delta_rule`` path.
"""

import logging

import torch
import triton

from fla.modules import convolution as _convmod
from fla.modules import fused_norm_gate as _fngmod
from fla.modules import l2norm as _l2mod

logger = logging.getLogger(__file__)

# ``NB`` is an unused ``tl.constexpr``; any fixed value collapses autotune + JIT
# specialization to one entry. Using 1 (never 0) to stay safely in-range for any
# defensive checks a future FLA revision might add.
_NB_CONST = 1


# ======================================================================
# L2 normalization (fla.modules.l2norm)
# ======================================================================
def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: "torch.dtype | None" = None,
):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    if D <= 512:
        def grid(meta):
            return (triton.cdiv(T, meta["BT"]),)

        _l2mod.l2norm_fwd_kernel[grid](
            x=x,
            y=y,
            rstd=rstd,
            eps=eps,
            T=T,
            D=D,
            BD=BD,
            NB=_NB_CONST,
        )
    else:
        _l2mod.l2norm_fwd_kernel1[(T,)](
            x=x,
            y=y,
            rstd=rstd,
            eps=eps,
            D=D,
            BD=BD,
        )
    return y.view(x_shape_og), rstd.view(x_shape_og[:-1])


def l2norm_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-6,
):
    y_shape_og = y.shape
    y = y.view(-1, dy.shape[-1])
    dy = dy.view(-1, dy.shape[-1])
    assert dy.shape == y.shape
    dx = torch.empty_like(y)
    T, D = y.shape[0], y.shape[-1]
    MAX_FUSED_SIZE = 65536 // y.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    if D <= 512:
        def grid(meta):
            return (triton.cdiv(T, meta["BT"]),)

        _l2mod.l2norm_bwd_kernel[grid](
            y=y,
            rstd=rstd,
            dy=dy,
            dx=dx,
            eps=eps,
            T=T,
            D=D,
            BD=BD,
            NB=_NB_CONST,
        )
    else:
        _l2mod.l2norm_bwd_kernel1[(T,)](
            y=y,
            rstd=rstd,
            dy=dy,
            dx=dx,
            eps=eps,
            D=D,
            BD=BD,
        )

    return dx.view(y_shape_og)


# ======================================================================
# Fused gated (RMS)Norm (fla.modules.fused_norm_gate)
# ======================================================================
def layer_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
):
    if residual is not None:
        residual_dtype = residual.dtype
    T, D = x.shape
    if residual is not None:
        assert residual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)
    y = torch.empty_like(x, dtype=x.dtype if out_dtype is None else out_dtype)
    if residual is not None or (residual_dtype is not None and residual_dtype != x.dtype):
        residual_out = torch.empty(T, D, device=x.device, dtype=residual_dtype)
    else:
        residual_out = None
    mean = torch.empty((T,), dtype=torch.float, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((T,), dtype=torch.float, device=x.device)
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    if D <= 512:
        def grid(meta):
            return (triton.cdiv(T, meta["BT"]),)

        _fngmod.layer_norm_gated_fwd_kernel[grid](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            T=T,
            D=D,
            BD=BD,
            NB=_NB_CONST,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
        )
    else:
        _fngmod.layer_norm_gated_fwd_kernel1[(T,)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            D=D,
            BD=BD,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
        )
    return y, mean, rstd, residual_out if residual_out is not None else x


def layer_norm_gated_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    mean: torch.Tensor = None,
    rstd: torch.Tensor = None,
    dresidual: torch.Tensor = None,
    has_residual: bool = False,
    is_rms_norm: bool = False,
    x_dtype: torch.dtype = None,
    recompute_output: bool = False,
):
    T, D = x.shape
    assert dy.shape == (T, D)
    if dresidual is not None:
        assert dresidual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)
    dx = torch.empty_like(x) if x_dtype is None else torch.empty(T, D, dtype=x_dtype, device=x.device)
    dg = torch.empty_like(g) if x_dtype is None else torch.empty(T, D, dtype=x_dtype, device=x.device)
    dresidual_in = torch.empty_like(x) if has_residual and dx.dtype != x.dtype else None
    y = torch.empty(T, D, dtype=dy.dtype, device=dy.device) if recompute_output else None

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    NS = _fngmod.get_multiprocessor_count(x.device.index)
    import math

    BS = math.ceil(T / NS)

    dw = torch.empty((NS, D), dtype=torch.float, device=weight.device) if weight is not None else None
    db = torch.empty((NS, D), dtype=torch.float, device=bias.device) if bias is not None else None
    grid = (NS,)

    if D <= 512:
        _fngmod.layer_norm_gated_bwd_kernel[grid](
            x=x,
            g=g,
            w=weight,
            b=bias,
            y=y,
            dy=dy,
            dx=dx,
            dg=dg,
            dw=dw,
            db=db,
            dresidual=dresidual,
            dresidual_in=dresidual_in,
            mean=mean,
            rstd=rstd,
            T=T,
            D=D,
            BS=BS,
            BD=BD,
            NB=_NB_CONST,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            STORE_DRESIDUAL=dresidual_in is not None,
        )
    else:
        _fngmod.layer_norm_gated_bwd_kernel1[grid](
            x=x,
            g=g,
            w=weight,
            b=bias,
            y=y,
            dy=dy,
            dx=dx,
            dg=dg,
            dw=dw,
            db=db,
            dresidual=dresidual,
            dresidual_in=dresidual_in,
            mean=mean,
            rstd=rstd,
            T=T,
            D=D,
            BS=BS,
            BD=BD,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            STORE_DRESIDUAL=dresidual_in is not None,
        )
    dw = dw.sum(0).to(weight.dtype) if weight is not None else None
    db = db.sum(0).to(bias.dtype) if bias is not None else None
    if has_residual and dx.dtype == x.dtype:
        dresidual_in = dx
    return (dx, dg, dw, db, dresidual_in) if not recompute_output else (dx, dg, dw, db, dresidual_in, y)


# ======================================================================
# Varlen causal conv1d (fla.modules.convolution)
# ======================================================================
@_convmod.input_guard
def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    initial_state: "torch.Tensor | None" = None,
    output_final_state: bool = False,
    activation: "str | None" = None,
    cu_seqlens: "torch.LongTensor | None" = None,
    chunk_indices: "torch.LongTensor | None" = None,
) -> torch.Tensor:
    from einops import rearrange

    shape = x.shape
    if x.shape[-1] != weight.shape[0]:
        x = rearrange(x, "b t ... -> b t (...)")
    B, T, D, W = *x.shape, weight.shape[1]
    BT = min(64, triton.next_power_of_2(triton.cdiv(max(16, B * T), _convmod.get_multiprocessor_count(x.device.index))))
    BW = triton.next_power_of_2(W)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _convmod.prepare_chunk_indices(cu_seqlens, BT)
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    y = torch.empty_like(x)

    def grid(meta):
        return (triton.cdiv(D, meta["BD"]), NT, B)

    _convmod.causal_conv1d_fwd_kernel[grid](
        x=x,
        y=y,
        weight=weight,
        bias=bias,
        residual=residual,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        D=D,
        W=W,
        BT=BT,
        BW=BW,
        NB=_NB_CONST,
        ACTIVATION=activation,
    )
    final_state = None
    if output_final_state:
        final_state = _convmod.causal_conv1d_update_states(
            x=x,
            state_len=W,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
        )
    return y.view(shape), final_state


def causal_conv1d_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    dht: torch.Tensor,
    weight: "torch.Tensor | None" = None,
    bias: "torch.Tensor | None" = None,
    residual: "torch.Tensor | None" = None,
    initial_state: "torch.Tensor | None" = None,
    activation: "str | None" = None,
    cu_seqlens: "torch.Tensor | None" = None,
    chunk_indices: "torch.LongTensor | None" = None,
):
    from einops import rearrange

    shape = x.shape
    if x.shape[-1] != weight.shape[0]:
        x = rearrange(x, "b t ... -> b t (...)")
    B, T, D = x.shape
    W = weight.shape[1] if weight is not None else None
    BT = min(64, triton.next_power_of_2(triton.cdiv(max(16, B * T), _convmod.get_multiprocessor_count(x.device.index))))
    BW = triton.next_power_of_2(W)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _convmod.prepare_chunk_indices(cu_seqlens, BT)
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    y = None
    if activation is not None:
        y, _ = causal_conv1d_fwd(
            x=x,
            weight=weight,
            bias=bias,
            residual=None,
            initial_state=initial_state,
            activation=None,
            cu_seqlens=cu_seqlens,
            output_final_state=False,
        )
    dx = torch.empty_like(x)
    dw = weight.new_empty(B * NT, *weight.shape, dtype=torch.float) if weight is not None else None
    db = bias.new_empty(B * NT, *bias.shape, dtype=torch.float) if bias is not None else None
    dr = dy if residual is not None else None
    dh0 = initial_state.new_zeros(min(NT, triton.cdiv(W, BT)), *initial_state.shape) if initial_state is not None else None

    def grid(meta):
        return (triton.cdiv(D, meta["BD"]), NT, B)

    _convmod.causal_conv1d_bwd_kernel[grid](
        x=x,
        y=y,
        weight=weight,
        initial_state=initial_state,
        dh0=dh0,
        dht=dht,
        dy=dy,
        dx=dx,
        dw=dw,
        db=db,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        D=D,
        W=W,
        BT=BT,
        BW=BW,
        NB=_NB_CONST,
        ACTIVATION=activation,
    )
    if weight is not None:
        dw = dw.sum(0).to(weight)
    if bias is not None:
        db = db.sum(0).to(bias)
    if initial_state is not None:
        dh0 = dh0.sum(0, dtype=torch.float32).to(initial_state)

    return dx.view(shape), dw, db, dr, dh0


# ======================================================================
# Patch installation
# ======================================================================
_PATCH_TARGETS = (
    # (module, attribute, replacement)
    (_l2mod, "l2norm_fwd", l2norm_fwd),
    (_l2mod, "l2norm_bwd", l2norm_bwd),
    (_fngmod, "layer_norm_gated_fwd", layer_norm_gated_fwd),
    (_fngmod, "layer_norm_gated_bwd", layer_norm_gated_bwd),
    (_convmod, "causal_conv1d_fwd", causal_conv1d_fwd),
    (_convmod, "causal_conv1d_bwd", causal_conv1d_bwd),
)

_applied = False
_originals: dict = {}


def apply_qwen3_5_nb_free_kernel_patch() -> list[str]:
    """Install the NB-free GatedDeltaNet kernel wrappers into FLA (idempotent).

    Rebinds ``l2norm_fwd/bwd`` at ``fla.ops.gated_delta_rule.chunk`` (which imports
    them by name and is the site Qwen3.5's ``chunk_gated_delta_rule`` uses), plus
    ``layer_norm_gated_fwd/bwd`` and ``causal_conv1d_fwd/bwd`` in their defining
    modules (used via module-global lookup by the respective autograd Functions).

    Returns a human-readable list of the rebinds performed (empty if already
    applied).
    """
    global _applied
    if _applied:
        return []

    # ``chunk.py`` does ``from fla.modules.l2norm import l2norm_bwd, l2norm_fwd`` at
    # import time, so the base-module rebind alone would not reach it.
    import fla.ops.gated_delta_rule.chunk as _chunk

    rebinds: list[tuple] = list(_PATCH_TARGETS)
    rebinds.append((_chunk, "l2norm_fwd", l2norm_fwd))
    rebinds.append((_chunk, "l2norm_bwd", l2norm_bwd))

    applied: list[str] = []
    for mod, attr, repl in rebinds:
        key = (mod.__name__, attr)
        if key not in _originals:
            _originals[key] = getattr(mod, attr)
        setattr(mod, attr, repl)
        applied.append(f"{mod.__name__}.{attr}")

    _applied = True
    logger.info("Applied Qwen3.5 NB-free kernel patch: %s", ", ".join(applied))
    return applied


def revert_qwen3_5_nb_free_kernel_patch() -> None:
    """Restore the original FLA bindings (for tests / benchmarks)."""
    global _applied
    if not _applied:
        return
    import fla.ops.gated_delta_rule.chunk as _chunk

    lookup = {
        _l2mod.__name__: _l2mod,
        _fngmod.__name__: _fngmod,
        _convmod.__name__: _convmod,
        _chunk.__name__: _chunk,
    }
    for (mod_name, attr), orig in _originals.items():
        setattr(lookup[mod_name], attr, orig)
    _applied = False
