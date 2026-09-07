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

"""Apply veomni's fused kernels (Liger RMSNorm / SwiGLU) to the DFlash drafter.

The DFlash drafter (:mod:`verl.models.transformers.dflash.dflash_model`) is a
hand-written stack of *stock* ``transformers`` Qwen3 modules. veomni only patches
its own code-generated base model (``build_foundation_model`` runs
``apply_ops_config`` which binds ``OpSlot``s inside the generated modeling file),
so ``engine.rms_norm_implementation`` / ``engine.swiglu_mlp_implementation`` have
**no effect** on the drafter — it runs the eager ``Qwen3RMSNorm`` (which upcasts
the full hidden state to fp32 and saves it for backward) and the eager
``Qwen3MLP``.

This module bridges that gap while *following veomni's dispatch mechanism*: it
resolves the exact same functional Liger kernels veomni binds into the base model
from :data:`veomni.ops.kernel_registry.KERNEL_REGISTRY`, then swaps them onto the
drafter's ``Qwen3RMSNorm`` / ``Qwen3MLP`` **instances** by replacing only their
``forward`` method. Parameters, submodule names and ``state_dict`` keys are left
untouched, so the exported checkpoint format (defined in ``dflash_model.py`` and
rebuilt from a plain ``state_dict`` in ``builder.export_dflash_checkpoint``) is
unchanged — the patch is a pure runtime-training optimization.

The on/off switch is synced with the base model: callers pass the same
``engine.rms_norm_implementation`` / ``engine.swiglu_mlp_implementation`` values.

Note on the RMSNorm variant: the stock ``Qwen3RMSNorm`` uses the *standard*
formulation (``weight * normed`` with weight initialized to ones, Llama-style
casting), NOT the base Qwen3.5 ``(1 + weight)`` "gemma" variant. We therefore
resolve the ``"standard"`` RMSNorm variant so the math is identical to eager.
"""

import logging
from types import MethodType
from typing import Optional

from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm

logger = logging.getLogger(__file__)

# Values that mean "keep the eager HuggingFace reference" (no patch).
_EAGER_VALUES = frozenset({None, "", "eager"})


def _resolve_veomni_kernel(op_name: str, variant: str, impl_name: str):
    """Resolve a functional kernel from veomni's registry (or ``None`` for eager).

    Importing :mod:`veomni.ops` triggers the (idempotent) registration of the
    Liger/NPU kernels into ``KERNEL_REGISTRY``. Returns ``None`` when the impl is
    eager; raises (KeyError / RuntimeError) for an unknown backend or unsatisfied
    hardware, mirroring ``OpSlot.bind`` so misconfiguration fails loudly instead
    of silently downgrading.
    """
    import veomni.ops  # noqa: F401  (import side-effect: registers KERNEL_REGISTRY entries)
    from veomni.ops.kernel_registry import KERNEL_REGISTRY

    return KERNEL_REGISTRY.resolve(op_name, variant, impl_name)


def _make_rms_norm_forward(kernel):
    """Build a ``forward(self, hidden_states)`` calling the functional RMSNorm kernel.

    The stock ``Qwen3RMSNorm`` stores its epsilon on ``self.variance_epsilon``.
    """

    def forward(self, hidden_states):
        return kernel(hidden_states, self.weight, self.variance_epsilon)

    return forward


def apply_drafter_kernel_patches(
    module: nn.Module,
    *,
    rms_norm_implementation: Optional[str] = "eager",
    swiglu_mlp_implementation: Optional[str] = "eager",
) -> list[str]:
    """Swap fused Liger kernels onto the DFlash drafter's Qwen3 submodules.

    Only ``forward`` methods are replaced (no parameter/structure changes), so the
    exported checkpoint format is unaffected.

    Args:
        module: the DFlash drafter body (``DFlashDraftTransformer``) or any module
            tree containing stock ``Qwen3RMSNorm`` / ``Qwen3MLP`` submodules.
        rms_norm_implementation: backend for RMSNorm (e.g. ``"liger_kernel"`` /
            ``"eager"``). Synced with ``engine.rms_norm_implementation``.
        swiglu_mlp_implementation: backend for the SwiGLU MLP. Synced with
            ``engine.swiglu_mlp_implementation``.

    Returns:
        Human-readable list of applied patches (empty when everything is eager).
    """
    rms_kernel = None
    if rms_norm_implementation not in _EAGER_VALUES:
        # Stock Qwen3RMSNorm == standard variant (offset 0.0, Llama casting).
        rms_kernel = _resolve_veomni_kernel("rms_norm", "standard", rms_norm_implementation)

    swiglu_kernel = None
    if swiglu_mlp_implementation not in _EAGER_VALUES:
        swiglu_kernel = _resolve_veomni_kernel("swiglu_mlp", "standard", swiglu_mlp_implementation)

    n_rms = 0
    n_mlp = 0
    for sub in module.modules():
        if rms_kernel is not None and isinstance(sub, Qwen3RMSNorm):
            sub.forward = MethodType(_make_rms_norm_forward(rms_kernel), sub)
            n_rms += 1
        elif swiglu_kernel is not None and isinstance(sub, Qwen3MLP):
            # The functional SwiGLU kernel already has a ``(self, x)`` signature
            # and reads self.gate_proj / up_proj / down_proj, so bind it directly.
            sub.forward = MethodType(swiglu_kernel, sub)
            n_mlp += 1

    applied: list[str] = []
    if rms_kernel is not None:
        applied.append(f"RMSNorm ({rms_norm_implementation}) x{n_rms}")
    if swiglu_kernel is not None:
        applied.append(f"SwiGLU ({swiglu_mlp_implementation}) x{n_mlp}")
    if applied:
        logger.info("Applied DFlash drafter kernel patches: %s", ", ".join(applied))
    return applied
