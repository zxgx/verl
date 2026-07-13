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
"""FlashAttention-4 (``BACKEND="FLASH"``) equivalence for the DFlash draft mask.

The DFlash draft runs FlexAttention over a packed, non-causal anchor-block mask
(:func:`create_dflash_block_mask_packed`). ``model.dflash.flex_kernel_backend=flash``
swaps the underlying flex kernel from the default Triton path to the FA4 cute-dsl
kernel while keeping the same ``BlockMask`` semantics.

This test guards the operator swap: on the *same* DFlash block mask, the FA4 flex
kernel must match the Triton flex kernel on both the forward output and the
``dq/dk/dv`` gradients (bf16 tolerance), and both must match an fp32 dense-mask
reference. It also exercises the clamp-free mask (FA4 rejects ``minimum``/``maximum``
in the mask subgraph), so a regression that reintroduces ``clamp`` fails here.

Skipped unless the FA4 kernel can actually run: CUDA + Hopper/Blackwell (SM90/100)
+ an importable ``flash_attn.cute`` with ``block_sparsity`` (flash-attn main).
"""

from functools import partial

import pytest
import torch

from verl.models.transformers.dflash.online import (
    create_dflash_block_mask_packed,
    create_dflash_sdpa_mask_packed,
)


def _fa4_unavailable_reason() -> str:
    if not torch.cuda.is_available():
        return "CUDA not available"
    major = torch.cuda.get_device_capability()[0]
    if major not in (9, 10):
        return f"FA4 requires compute capability 9.x/10.x, got sm{major}0"
    try:
        import flash_attn.cute.interface  # noqa: F401
        from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch  # noqa: F401
    except Exception as e:  # pragma: no cover - environment dependent
        return f"flash_attn.cute (main, with block_sparsity) unavailable: {type(e).__name__}: {e}"
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa: F401
    except Exception as e:  # pragma: no cover
        return f"torch flex_attention unavailable: {e}"
    return ""


_SKIP_REASON = _fa4_unavailable_reason()
pytestmark = pytest.mark.skipif(bool(_SKIP_REASON), reason=_SKIP_REASON)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / (b.norm() + 1e-6)).item()


def _run_flash(q, k, v, block_mask, grad_out, scaling):
    # Exercise the exact helper the draft uses (return_lse=False so the FA4
    # backward never hits the unsupported dLSE path).
    from verl.models.transformers.dflash.dflash_model import _flex_flash_forward

    out = _flex_flash_forward(q, k, v, block_mask, scaling)
    out.backward(grad_out)
    return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()


def _run_triton(q, k, v, block_mask, grad_out, scaling):
    from torch.nn.attention.flex_attention import flex_attention

    fn = torch.compile(partial(flex_attention, kernel_options={"BACKEND": "TRITON"}), dynamic=False)
    out = fn(q, k, v, block_mask=block_mask, scale=scaling)
    out.backward(grad_out)
    return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()


def test_fa4_flex_matches_triton_on_dflash_mask():
    """FA4 flex == Triton flex == fp32 dense reference on the DFlash block mask."""
    device = "cuda"
    torch.manual_seed(0)

    block_size = 16
    total_nnz = 96
    # two packed samples; anchors in each sample's response region
    anchor_abs = torch.tensor([20, 40, 70, 85], device=device)
    sample_start = torch.tensor([0, 0, 56, 56], device=device)
    keep = torch.tensor([True, True, True, True], device=device)
    n = anchor_abs.numel()
    q_len = n * block_size
    kv_len = total_nnz + q_len
    n_heads, head_dim = 8, 128

    block_mask = create_dflash_block_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device)
    dense_mask = create_dflash_sdpa_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device)

    def make_qkv(seed):
        gen = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn(1, n_heads, q_len, head_dim, device=device, dtype=torch.bfloat16, generator=gen)
        k = torch.randn(1, n_heads, kv_len, head_dim, device=device, dtype=torch.bfloat16, generator=gen)
        v = torch.randn(1, n_heads, kv_len, head_dim, device=device, dtype=torch.bfloat16, generator=gen)
        return [t.requires_grad_(True) for t in (q, k, v)]

    scaling = 1.0 / (head_dim**0.5)
    q_f, k_f, v_f = make_qkv(1)
    grad_out = torch.randn(1, n_heads, q_len, head_dim, device=device, dtype=torch.bfloat16)
    o_flash, dq_flash, dk_flash, dv_flash = _run_flash(q_f, k_f, v_f, block_mask, grad_out, scaling)

    # identical inputs/grad through the Triton flex kernel
    q_t, k_t, v_t = (t.detach().clone().requires_grad_(True) for t in (q_f, k_f, v_f))
    o_tri, dq_tri, dk_tri, dv_tri = _run_triton(q_t, k_t, v_t, block_mask, grad_out, scaling)

    # fp32 dense-mask reference (ground truth for the mask semantics)
    qf, kf, vf = q_f.detach().float(), k_f.detach().float(), v_f.detach().float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scaling
    scores = scores.masked_fill(~dense_mask, float("-inf"))
    o_ref = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0) @ vf

    # bf16 flex-vs-flex agreement (the operator swap)
    assert _rel(o_flash, o_tri) < 0.02, f"forward FLASH vs TRITON rel={_rel(o_flash, o_tri)}"
    assert _rel(dq_flash, dq_tri) < 0.02, f"dq FLASH vs TRITON rel={_rel(dq_flash, dq_tri)}"
    assert _rel(dk_flash, dk_tri) < 0.02, f"dk FLASH vs TRITON rel={_rel(dk_flash, dk_tri)}"
    assert _rel(dv_flash, dv_tri) < 0.02, f"dv FLASH vs TRITON rel={_rel(dv_flash, dv_tri)}"

    # both match the fp32 dense-mask reference (mask semantics are correct)
    assert _rel(o_flash, o_ref) < 0.03, f"forward FLASH vs fp32 ref rel={_rel(o_flash, o_ref)}"
    assert _rel(o_tri, o_ref) < 0.03, f"forward TRITON vs fp32 ref rel={_rel(o_tri, o_ref)}"
