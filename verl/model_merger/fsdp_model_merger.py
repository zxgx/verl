# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import torch
from torch.distributed._tensor import Placement

try:
    # for torch 2.5+
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor

from tqdm import tqdm

from .base_model_merger import BaseModelMerger


class FSDPModelMerger(BaseModelMerger):
    """
    Model merger for FSDP (Fully Sharded Data Parallel) checkpoints.

    This class handles the conversion of FSDP distributed checkpoints into HuggingFace format.
    FSDP shards model parameters across multiple processes, and this merger reconstructs
    the full model by loading and concatenating the sharded parameters from all ranks.

    The merger supports various FSDP configurations including:
    - Pure FSDP (single dimension sharding)
    - FSDP + DDP (data parallel + fully sharded data parallel)
    - DTensor-based sharding with custom device meshes

    Key features:
    - Automatic detection of world size from checkpoint filenames
    - Support for DTensor and non-DTensor checkpoints
    - Parallel loading of checkpoint shards for efficiency
    - Validation against reference HuggingFace models

    Example:
        To merge FSDP checkpoints:
        ```python
        config = ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir="path/to/fsdp/checkpoints",
            target_dir="path/to/output"
        )
        merger = FSDPModelMerger(config)
        merger.merge_and_save()
        ```
    """

    def _get_world_size(self) -> int:
        """_summary_
        From FSDP json config file, extract the world size.

        Returns:
            int: world size
        """
        config_path = Path(self.config.local_dir) / "fsdp_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config file {config_path} does not exist.")

        with open(config_path) as f:
            config = json.load(f)

        # Extract world size from the config
        world_size = config.get("world_size", None)
        if world_size is None:
            raise ValueError("World size not found in the config file.")

        return world_size

    def _load_rank_zero_state_dict(self, world_size: int) -> dict:
        return torch.load(
            Path(self.config.local_dir) / f"model_world_size_{world_size}_rank_0.pt",
            map_location="cpu",
            weights_only=False,
        )

    def _merge_by_placement(self, tensors: list[torch.Tensor], placement: Placement) -> torch.Tensor:
        """Merges a list of tensors based on their DTensor placement"""
        if placement.is_replicate():
            return tensors[0]
        elif placement.is_partial():
            raise NotImplementedError("Partial placement is not supported yet")
        elif placement.is_shard():
            return torch.cat(tensors, dim=placement.dim).contiguous()

        raise NotImplementedError(f"Unsupported placement: {placement}")

    @staticmethod
    def _is_expert_parallel_dim(mesh_dim_names: Optional[tuple[str, ...]]) -> bool:
        """True if a DTensor lives on the expert-parallel (``ep``/``ep_fsdp``) mesh.

        VeOmni shards MoE experts on a standalone ExtraParallel mesh that is
        *separate* from the main FSDP/SP mesh: experts are EP-sliced along the
        expert dim (dim 0) onto the ``ep`` mesh and then FSDP-sharded on the
        ``ep_fsdp`` sub-mesh. Crucially the EP slice is baked into each rank's
        local tensor and the *EP dimension is not recorded in the saved DTensor
        mesh* -- the device mesh only names ``ep_fsdp``. So these params need a
        dedicated reconstruction (the regular FSDP concat would only recover one
        EP group's expert slice).
        """
        return bool(mesh_dim_names) and any("ep" in name for name in mesh_dim_names)

    def _num_experts(self) -> Optional[int]:
        """Total expert count from the HF (text) config, used to derive ep_size."""
        cfg = self.model_config
        text_cfg = getattr(cfg, "text_config", None) or cfg
        for attr in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
            val = getattr(text_cfg, attr, None) or getattr(cfg, attr, None)
            if val:
                return int(val)
        return None

    def _merge_expert_parallel_param(
        self, local_shards: list[torch.Tensor], placement: Placement, world_size: int
    ) -> torch.Tensor:
        """Reconstruct a full fused-expert tensor from EP + FSDP sharded local shards.

        Each ``local_shards[g]`` is rank ``g``'s slice: ``(E_local, ...)`` experts,
        further FSDP-sharded along ``placement.dim`` over the ``ep_fsdp`` sub-mesh.
        VeOmni lays out the ``(ep, ep_fsdp)`` mesh with EP as the *outer-most* group
        of the FSDP-inner convention (``para_outside=False``), i.e. global rank
        ``g`` maps to ``ep_rank = g % ep_size`` and ``ep_fsdp_rank = g // ep_size``
        (see ``veomni.distributed.parallel_state.init_para_mesh_matrix``). We first
        gather the ``ep_fsdp`` shards within each EP group along ``placement.dim``,
        then concatenate the EP groups along the expert dim (dim 0), recovering the
        full ``(E, ...)`` fused expert tensor in expert-id order.
        """
        num_experts = self._num_experts()
        e_local = local_shards[0].shape[0]
        if not num_experts:
            raise ValueError(
                "Could not determine the model's total expert count from its config; cannot reconstruct "
                "expert-parallel checkpoints. Ensure the checkpoint's huggingface/ config exposes 'num_experts'."
            )
        assert num_experts % e_local == 0, (
            f"num_experts={num_experts} not divisible by per-rank expert count {e_local}"
        )
        ep_size = num_experts // e_local
        assert world_size % ep_size == 0, f"world_size={world_size} not divisible by ep_size={ep_size}"
        ep_fsdp_size = world_size // ep_size

        shard_dim = placement.dim if placement.is_shard() else None
        ep_group_tensors = []
        for ep_rank in range(ep_size):
            # ranks sharing this EP group, ordered by ep_fsdp_rank (para_outside=False)
            fsdp_shards = [local_shards[fsdp_rank * ep_size + ep_rank] for fsdp_rank in range(ep_fsdp_size)]
            if ep_fsdp_size == 1 or shard_dim is None:
                ep_group_tensors.append(fsdp_shards[0])
            else:
                ep_group_tensors.append(torch.cat(fsdp_shards, dim=shard_dim))
        return torch.cat(ep_group_tensors, dim=0).contiguous()

    def _load_and_merge_state_dicts(self, world_size: int) -> dict[str, torch.Tensor]:
        model_state_dict_lst = [None] * world_size

        def process_one_shard(rank: int, model_state_dict_lst: list):
            model_path = Path(self.config.local_dir) / f"model_world_size_{world_size}_rank_{rank}.pt"
            state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
            model_state_dict_lst[rank] = state_dict
            return state_dict

        with ThreadPoolExecutor(max_workers=min(32, os.cpu_count())) as executor:
            futures = [executor.submit(process_one_shard, rank, model_state_dict_lst) for rank in range(world_size)]
            for future in tqdm(futures, desc=f"Loading {world_size} FSDP shards", total=world_size):
                future.result()

        state_dict = {}
        for key in sorted(model_state_dict_lst[0].keys()):
            shards = [model_state_dict_lst[rank][key] for rank in range(world_size)]
            pivot = shards[0]
            if not isinstance(pivot, DTensor):
                # replicated (non-sharded) parameter / buffer
                state_dict[key] = pivot
                continue

            placements = tuple(pivot.placements)
            mesh_dim_names = pivot.device_mesh.mesh_dim_names
            # Preserve the stored dtype (VeOmni MoE/EP checkpoints keep params in
            # fp32); the save-time hf_model export does the same, so this matches
            # it exactly rather than silently down-casting to bf16.
            locals_ = [s._local_tensor for s in shards]

            if self._is_expert_parallel_dim(mesh_dim_names):
                # MoE experts on the standalone EP mesh -- EP-gather + FSDP-gather.
                assert len(placements) == 1, f"Unexpected EP placements {placements} for {key}"
                state_dict[key] = self._merge_expert_parallel_param(locals_, placements[0], world_size)
            elif len(placements) == 1:
                # Regular FSDP (optionally + SP, which is folded into the FSDP mesh
                # so every rank holds a shard): concat along the shard dim in rank
                # order. Replicated params collapse to a single copy.
                state_dict[key] = self._merge_by_placement(locals_, placements[0])
            else:
                raise NotImplementedError(
                    f"Multi-dimensional sharding (placements {placements} on mesh {mesh_dim_names}) is not "
                    f"supported by this merger for key {key!r}. HSDP (ddp+fsdp) / TP checkpoints should be "
                    "merged with scripts/legacy_model_merger.py."
                )

        del model_state_dict_lst
        return state_dict

    def merge_and_save(self):
        world_size = self._get_world_size()
        print(f"Merging {world_size} FSDP shards (per-key DTensor reconstruction, EP-aware)")

        merged_state_dict = self._load_and_merge_state_dicts(world_size)

        if self.config.operation == "test":
            if not self.config.test_hf_dir:
                raise ValueError("test_hf_dir must be provided for test operation")
            self._validate_state_dict(merged_state_dict)
        elif self.config.operation == "merge":
            self.save_hf_model_and_tokenizer(merged_state_dict)
            if self.config.hf_upload:
                self.upload_to_huggingface()
        else:
            raise ValueError(f"Unknown operation: {self.config.operation}")

    def _validate_state_dict(self, state_dict: dict[str, torch.Tensor]):
        auto_model_class = self.get_transformers_auto_model_class()

        hf_model = auto_model_class.from_pretrained(self.config.test_hf_dir, torch_dtype=torch.bfloat16)
        hf_state_dict = hf_model.state_dict()
        del hf_model

        hf_model_keys = set(hf_state_dict.keys())
        collected_keys = set(state_dict.keys())

        missing_keys = hf_model_keys - collected_keys
        assert len(missing_keys) == 0, f"Missing keys in collected state dict: {list(sorted(missing_keys))}"

        extra_keys = collected_keys - hf_model_keys
        assert len(extra_keys) == 0, f"Extra keys in collected state dict: {list(sorted(extra_keys))}"

        for key in hf_model_keys:
            hf_shape = hf_state_dict[key].shape
            collected_shape = state_dict[key].shape
            assert hf_shape == collected_shape, (
                f"Shape mismatch for key '{key}': original {hf_shape} vs collected {collected_shape}"
            )

            hf_dtype = hf_state_dict[key].dtype
            collected_dtype = state_dict[key].dtype
            assert hf_dtype == collected_dtype, (
                f"Dtype mismatch for key '{key}': original {hf_dtype} vs collected {collected_dtype}"
            )

            torch.testing.assert_close(hf_state_dict[key], state_dict[key], atol=1e-6, rtol=1e-6)

        print("FSDP checks passed: The merged state_dict matches the hf model saved by FSDPCheckpointManager.")

    def cleanup(self):
        """Cleanup temporary files if needed."""
        # FSDP merger does not create temporary files, so no cleanup is needed.
        pass
