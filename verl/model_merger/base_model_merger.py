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

import argparse
import inspect
import os
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import torch
import transformers
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForTokenClassification, GenerationConfig

from verl.utils import hf_processor, hf_tokenizer
from verl.utils.transformers_compat import drop_tied_target_keys, get_auto_model_for_vision2seq

AutoModelForVision2Seq = get_auto_model_for_vision2seq()

# Runtime submodule prefixes that patched speculative-drafter models add to the
# base state dict (see verl/models/transformers/{mtp,dflash}/monkey_patch.py).
# When merging such a checkpoint we reconcile them with the *input* layout:
#   - the native Qwen3.5 MTP head is re-keyed ``mtp_module.* -> mtp.*`` and kept
#     in the base safetensors (the head is embedded in the base checkpoint, as in
#     the pretrained Qwen3.5 model);
#   - the standalone DFlash draft is dropped from the base model -- the trainer
#     already exported it as a self-contained HF model under ``<ckpt>/dflash``
#     (matching the input ``*-DFlash`` directory), which the merger surfaces.
_MTP_RUNTIME_PREFIX = "mtp_module."
_MTP_NATIVE_PREFIX = "mtp."
_DFLASH_RUNTIME_PREFIX = "dflash_draft."


def parse_args():
    parser = argparse.ArgumentParser(description="verl model merger")
    subparsers = parser.add_subparsers(dest="operation", required=True, help="Specify 'merge' or 'test' operation.")

    base_op_parser = argparse.ArgumentParser(add_help=False)
    base_op_parser.add_argument(
        "--backend", type=str, required=True, choices=["fsdp", "megatron"], help="The backend of the model"
    )
    base_op_parser.add_argument("--local_dir", type=str, default=None, help="Path to the saved model checkpoints.")
    base_op_parser.add_argument(
        "--tie-word-embedding",
        action="store_true",
        help="Whether to tie word embedding weights (currently only Megatron supported)",
    )
    base_op_parser.add_argument("--trust-remote-code", action="store_true", help="Whether to trust remote code")
    base_op_parser.add_argument(
        "--is-value-model",
        action="store_true",
        help="Whether the model is a value model (currently only Megatron supported)",
    )
    base_op_parser.add_argument(
        "--use_cpu_initialization",
        action="store_true",
        help="Whether to use CPU initialization for the model. This is useful for large models that cannot "
        "fit into GPU memory during initialization.",
    )

    merge_parser = subparsers.add_parser("merge", parents=[base_op_parser], help="Merge model checkpoints and save.")
    merge_parser.add_argument(
        "--target_dir", default="tmp", type=str, help="Directory to save the merged huggingface model"
    )
    merge_parser.add_argument(
        "--hf_upload_path", default=None, type=str, help="Hugging Face repository ID to upload the model"
    )
    merge_parser.add_argument(
        "--private", action="store_true", help="Whether to upload the model to a private Hugging Face repository"
    )
    merge_parser.add_argument(
        "--save-original-format",
        dest="save_original_format",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write the checkpoint in the legacy layout that transformers reverts to on save (for MoE models, "
        "per-expert 'experts.{i}.gate_proj.weight' tensors). Pass --no-save-original-format to keep the runtime "
        "layout instead (fused 'experts.gate_up_proj'), which is what the pretrained Qwen3.5 checkpoints ship and "
        "what VeOmni requires for architectures with no per-expert fusing converter (e.g. qwen3_5_moe).",
    )

    test_parser = subparsers.add_parser(
        "test", parents=[base_op_parser], help="Test merged model against a reference Hugging Face model"
    )
    test_parser.add_argument(
        "--test_hf_dir", type=str, required=True, help="Path to the reference Hugging Face model directory for testing"
    )

    args = parser.parse_args()
    return args


@dataclass
class ModelMergerConfig:
    """Configuration for model merger operations.

    Args:
        operation (str): Operation type - 'merge' or 'test'.
        backend (str): Backend type for the model ('fsdp' or 'megatron').
        target_dir (Optional[str]): Directory to save the merged huggingface model. Defaults to "tmp".
        hf_upload_path (Optional[str]): Hugging Face repository ID to upload the model. Defaults to None.
        private (bool): Whether to upload the model to a private Hugging Face repository. Defaults to False.
        test_hf_dir (Optional[str]): Path to the reference Hugging Face model directory for testing. Defaults to None.
        tie_word_embedding (bool): Whether to tie word embedding weights (currently only Megatron
            supported). Defaults to False.
        trust_remote_code (bool): Whether to trust remote code. Defaults to False.
        is_value_model (bool): Whether the model is a value model (currently only Megatron
            supported). Defaults to False.
        local_dir (Optional[str]): Path to the saved model checkpoints. Defaults to None.
        hf_model_config_path (Optional[str]): Path to HuggingFace model configuration files. Defaults to None.
        hf_upload (bool): Whether to upload to HuggingFace (computed automatically). Not for initialization.
        use_cpu_initialization (bool): Whether to use CPU initialization for large models. Defaults to False.
        save_original_format (bool): Forwarded to ``PreTrainedModel.save_pretrained``. When True (the transformers
            default) the saved weights are reverted to the legacy layout, which unfuses MoE experts into per-expert
            tensors. Set False to persist the runtime layout with fused experts. Defaults to True.
    """

    operation: str  # 'merge' or 'test'
    backend: str
    target_dir: Optional[str] = "tmp"
    hf_upload_path: Optional[str] = None
    private: bool = False
    test_hf_dir: Optional[str] = None
    tie_word_embedding: bool = False
    trust_remote_code: bool = False
    is_value_model: bool = False
    local_dir: Optional[str] = None
    hf_model_config_path: Optional[str] = None
    hf_upload: bool = field(init=False)
    use_cpu_initialization: bool = False
    save_original_format: bool = True

    def __post_init__(self):
        self.hf_upload = self.operation == "merge" and bool(self.hf_upload_path)
        if self.operation == "test":
            self.target_dir = None
            self.hf_upload_path = None
            self.private = False


def _default_hf_model_config_path(backend: str, local_dir: str) -> str:
    """Return the default path to HuggingFace config/tokenizer artifacts.

    - FSDP: ``<local_dir>/huggingface`` (unchanged, single-tree layout).
    - Megatron (v2 layout): ``<local_dir>/model/huggingface`` — the HF tree
      is nested under ``model/`` alongside the optional ``model/dist_ckpt/``
      shards.  Checkpoints produced before the v2 refactor will therefore
      not resolve here; run ``scripts/migrate_megatron_checkpoint_layout.py``
      first.
    """
    if backend == "megatron":
        return os.path.join(local_dir, "model", "huggingface")
    return os.path.join(local_dir, "huggingface")


def generate_config_from_args(args: argparse.Namespace) -> ModelMergerConfig:
    common_config_args = {
        "operation": args.operation,
        "backend": args.backend,
        "tie_word_embedding": args.tie_word_embedding,
        "trust_remote_code": args.trust_remote_code,
        "is_value_model": args.is_value_model,
        "local_dir": args.local_dir,
        "hf_model_config_path": _default_hf_model_config_path(args.backend, args.local_dir),
        "use_cpu_initialization": args.use_cpu_initialization,
    }

    if args.operation == "merge":
        config = ModelMergerConfig(
            **common_config_args,
            target_dir=args.target_dir,
            hf_upload_path=args.hf_upload_path,
            private=args.private,
            test_hf_dir=None,
            save_original_format=args.save_original_format,
        )
        os.makedirs(config.target_dir, exist_ok=True)
    elif args.operation == "test":
        config = ModelMergerConfig(
            **common_config_args,
            test_hf_dir=args.test_hf_dir,
            # the following args are not used by test operation
            target_dir=None,
            hf_upload_path=None,
            private=False,
        )
    else:
        raise NotImplementedError(f"Unknown operation: {args.operation}")
    return config


class BaseModelMerger(ABC):
    """
    Abstract base class for merging distributed model checkpoints into HuggingFace format.

    This class provides common functionality for converting model checkpoints from different
    distributed training backends (FSDP, Megatron) into standard HuggingFace format that
    can be easily loaded and used for inference or further training.

    The merger supports two main operations:
    - merge: Convert and save checkpoints to HuggingFace format
    - test: Validate merged checkpoints against a reference model

    Args:
        config (ModelMergerConfig): Configuration object containing paths, backend type,
            and operation parameters.

    Attributes:
        config (ModelMergerConfig): The configuration object passed during initialization.
        hf_model_config_path (str): Path to the HuggingFace model configuration files.
        model_config (PretrainedConfig): Loaded HuggingFace model configuration.
    """

    def __init__(self, config: ModelMergerConfig):
        self.config = config
        self.hf_model_config_path = config.hf_model_config_path
        self.model_config = AutoConfig.from_pretrained(
            self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code
        )

    def get_transformers_auto_model_class(self):
        has_remote_code = hasattr(self.model_config, "auto_map") and any(
            self.model_config.architectures[0] in val for val in self.model_config.auto_map.values()
        )
        if has_remote_code:
            auto_class = next(
                k for k, v in self.model_config.auto_map.items() if self.model_config.architectures[0] in v
            )
            match auto_class:
                case "AutoModelForCausalLM":
                    return AutoModelForCausalLM
                case "AutoModelForTokenClassification":
                    return AutoModelForTokenClassification
                case "AutoModelForVision2Seq":
                    return AutoModelForVision2Seq
                case "AutoModelForImageTextToText":
                    return AutoModelForVision2Seq
                case _:
                    raise NotImplementedError(f"Unknown auto class {auto_class}")
        else:
            if "ForTokenClassification" in self.model_config.architectures[0]:
                return AutoModelForTokenClassification
            elif "ForCausalLM" in self.model_config.architectures[0]:
                return AutoModelForCausalLM
            elif "ForConditionalGeneration" in self.model_config.architectures[0]:
                return AutoModelForVision2Seq

            raise NotImplementedError(f"Unknown architecture {self.model_config.architectures}")

    def patch_model_generation_config(self, model):
        """
        The generation_config created from model config may be different to the pretrained model,
        this may lead to error when generating: https://github.com/verl-project/verl/issues/1246

        This function patch the generation_config created from model config to the pretrained model.
        """
        if model.can_generate():
            try:
                model.generation_config = GenerationConfig.from_pretrained(self.hf_model_config_path)
            except OSError:
                print(
                    f"Warning: Generation config file not found in {self.hf_model_config_path}, using a "
                    f"generation config created from the model config."
                )
        return model

    def _load_lora_train_meta(self) -> Optional[dict[str, object]]:
        if not self.config.local_dir:
            return None

        meta_path = os.path.join(self.config.local_dir, "lora_train_meta.json")
        if not os.path.exists(meta_path):
            return None

        import json

        try:
            with open(meta_path, encoding="utf-8") as f:
                lora_meta = json.load(f)
        except Exception as e:
            warnings.warn(f"Failed to read LoRA metadata from {meta_path}: {e}", stacklevel=2)
            return None

        result = {}
        if "r" in lora_meta:
            try:
                result["r"] = int(lora_meta["r"])
            except (TypeError, ValueError):
                warnings.warn(f"Invalid LoRA rank in {meta_path}: {lora_meta['r']}", stacklevel=2)

        if "lora_alpha" in lora_meta:
            try:
                result["lora_alpha"] = int(lora_meta["lora_alpha"])
            except (TypeError, ValueError):
                warnings.warn(f"Invalid lora_alpha in {meta_path}: {lora_meta['lora_alpha']}", stacklevel=2)

        if "task_type" in lora_meta:
            task_type = lora_meta["task_type"]
            if task_type is None:
                pass
            elif isinstance(task_type, str):
                result["task_type"] = task_type
            else:
                warnings.warn(f"Invalid task_type in {meta_path}: {task_type}", stacklevel=2)

        return result if len(result) > 0 else None

    def save_lora_adapter(self, state_dict: dict[str, torch.Tensor]):
        """
        Save lora adapter to safetensors.

        Returns:
            lora_path: str, the path to the lora adapter. None if no lora adapter found.

        Note:
            This function change the 'state_dict' in place.
        """
        lora_params_names = [name for name in state_dict.keys() if "lora_" in name]

        if len(lora_params_names) == 0:
            return None

        import json
        from typing import OrderedDict

        import peft
        from safetensors.torch import save_file

        lora_params = OrderedDict()
        target_modules = set()
        lora_key = None

        for name in lora_params_names:
            lora_key = name.replace(".default.weight", ".weight")
            target_modules.add(lora_key.split(".")[-3])
            lora_params[lora_key] = state_dict.pop(name)

        inferred_lora_rank = min(lora_params[lora_key].shape[0], lora_params[lora_key].shape[1])
        lora_meta = self._load_lora_train_meta()

        lora_rank = inferred_lora_rank
        lora_alpha = 0
        task_type = None

        if lora_meta is not None:
            meta_rank = lora_meta.get("r")
            if meta_rank is not None and meta_rank > 0:
                if meta_rank != inferred_lora_rank:
                    warnings.warn(
                        f"LoRA rank mismatch between metadata ({meta_rank}) and adapter weights "
                        f"({inferred_lora_rank}); using metadata rank.",
                        stacklevel=2,
                    )
                lora_rank = meta_rank

            meta_alpha = lora_meta.get("lora_alpha")
            if meta_alpha is not None:
                lora_alpha = meta_alpha

            meta_task_type = lora_meta.get("task_type")
            if meta_task_type is not None:
                task_type = meta_task_type

        if lora_alpha == 0:
            warnings.warn(
                "LoRA alpha metadata is missing or equals 0; falling back to lora_alpha=0. "
                "Please verify checkpoint LoRA metadata (lora_train_meta.json).",
                stacklevel=2,
            )

        peft_dict = {
            "r": lora_rank,
            "lora_alpha": lora_alpha,
            "target_modules": list(target_modules),
        }
        if task_type is not None:
            peft_dict["task_type"] = task_type
        peft_config = peft.LoraConfig(**peft_dict).to_dict()
        peft_config["task_type"] = (
            peft_config["task_type"].value
            if hasattr(peft_config["task_type"], "value")
            else (peft_config["task_type"] or None)
        )
        peft_config["peft_type"] = (
            peft_config["peft_type"].value
            if hasattr(peft_config["peft_type"], "value")
            else (peft_config["peft_type"] or None)
        )
        peft_config["target_modules"] = list(peft_config["target_modules"])

        lora_path = os.path.join(self.config.target_dir, "lora_adapter")
        os.makedirs(lora_path, exist_ok=True)
        with open(os.path.join(lora_path, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(peft_config, f, ensure_ascii=False, indent=4)
        save_file(lora_params, os.path.join(lora_path, "adapter_model.safetensors"))

        for name in list(state_dict.keys()):
            key = (
                name.replace("base_model.model.", "")
                .replace(".base_layer.weight", ".weight")
                .replace(".base_layer.bias", ".bias")
            )
            state_dict[key] = state_dict.pop(name)

        return lora_path

    def _reconcile_drafter_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Reconcile speculative-drafter weights with the input checkpoint layout.

        VeOmni/FSDP checkpoints that co-train a drafter store its parameters under
        the runtime submodule prefix (``mtp_module.*`` / ``dflash_draft.*``). This
        re-keys the native MTP head to ``mtp.*`` (so the merged model embeds it
        exactly like the pretrained Qwen3.5 checkpoint) and drops the standalone
        DFlash draft from the base model (it is exported separately, mirroring the
        input ``*-DFlash`` directory). No-op for ordinary (non-drafter) checkpoints.
        """
        has_mtp = any(k.startswith(_MTP_RUNTIME_PREFIX) for k in state_dict)
        has_dflash = any(k.startswith(_DFLASH_RUNTIME_PREFIX) for k in state_dict)
        if not (has_mtp or has_dflash):
            return state_dict

        from types import SimpleNamespace

        from verl.utils.checkpoint.fsdp_checkpoint_manager import remap_aux_module_state_dict_for_hf

        if has_mtp:
            # A MoE MTP head stores its experts fused (``...experts.{gate_up,down}_proj``)
            # but the input/HF layout is per-expert. Unfuse them here so the rename
            # below keeps them (the remap drops fused-expert keys, expecting the
            # complete per-expert form to be supplied -- which is what we do). The
            # base model's own experts stay fused and are unfused by save_pretrained's
            # @use_experts hook.
            self._unfuse_drafter_moe_experts(state_dict)
            n = sum(1 for k in state_dict if k.startswith(_MTP_RUNTIME_PREFIX))
            print(
                f"[model_merger] MTP head detected: re-keying {n} '{_MTP_RUNTIME_PREFIX}*' tensors to "
                f"'{_MTP_NATIVE_PREFIX}*' and embedding them in the base model (input checkpoint layout)."
            )
        if has_dflash:
            self._surface_dflash_drafter_dir()

        shim = SimpleNamespace(
            _aux_module_prefixes=(_MTP_RUNTIME_PREFIX, _DFLASH_RUNTIME_PREFIX),
            _hf_aux_rename_prefixes={_MTP_RUNTIME_PREFIX: _MTP_NATIVE_PREFIX},
        )
        return remap_aux_module_state_dict_for_hf(state_dict, shim)

    @staticmethod
    def _unfuse_drafter_moe_experts(state_dict: dict[str, torch.Tensor]) -> None:
        """In-place: split fused MTP-head experts into the per-expert HF layout.

        Mirrors ``verl.models.transformers.mtp.monkey_patch._unfuse_mtp_experts``
        (and the inverse of ``builder._fuse_moe_expert_state_dict``):

        * ``...experts.gate_up_proj`` ``(E, 2I, H)`` -> per-expert ``gate_proj`` /
          ``up_proj`` ``(I, H)``;
        * ``...experts.down_proj`` ``(E, H, I)`` -> per-expert ``down_proj`` ``(H, I)``.

        Only the runtime drafter prefix (``mtp_module.*``) is touched; the fused
        keys are removed and replaced by ``...experts.{e}.{proj}_proj.weight``.
        """
        fused_keys = [
            k
            for k in list(state_dict.keys())
            if k.startswith(_MTP_RUNTIME_PREFIX)
            and k.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj")
            and k.endswith("experts." + k.rsplit(".", 1)[-1])
        ]
        for key in fused_keys:
            fused = state_dict.pop(key)
            prefix, leaf = key.rsplit(".", 1)
            num_experts = fused.shape[0]
            if leaf == "gate_up_proj":
                half = fused.shape[1] // 2
                for e in range(num_experts):
                    state_dict[f"{prefix}.{e}.gate_proj.weight"] = fused[e, :half, :].contiguous()
                    state_dict[f"{prefix}.{e}.up_proj.weight"] = fused[e, half:, :].contiguous()
            elif leaf == "down_proj":
                for e in range(num_experts):
                    state_dict[f"{prefix}.{e}.down_proj.weight"] = fused[e].contiguous()

    def _surface_dflash_drafter_dir(self):
        """Copy the trainer-exported standalone DFlash drafter next to the merged model.

        The VeOmni engine writes a self-contained, HF/vLLM-loadable DFlash drafter
        to ``<local_dir>/dflash`` at save time (already in the input ``*-DFlash``
        layout). We copy it into ``<target_dir>/dflash`` so the merged output is
        self-contained; if it is absent we warn rather than fail.
        """
        import shutil

        if not self.config.local_dir:
            return
        src = os.path.join(self.config.local_dir, "dflash")
        if not os.path.isdir(src):
            warnings.warn(
                f"DFlash draft weights found in the checkpoint but no standalone drafter directory was "
                f"exported at {src!r}; the merged base model is clean (DFlash weights dropped), but the "
                "drafter could not be surfaced. Re-run training with mtp/dflash checkpoint saving to "
                "produce it, or load the drafter from the original checkpoint's 'dflash/' directory.",
                stacklevel=2,
            )
            return
        dst = os.path.join(self.config.target_dir, "dflash")
        print(f"[model_merger] Copying standalone DFlash drafter {src} -> {dst} (input *-DFlash layout).")
        shutil.copytree(src, dst, dirs_exist_ok=True)

    def _save_format_kwargs(self, model) -> dict:
        """``save_pretrained`` kwargs selecting the on-disk weight layout.

        ``save_original_format`` only exists in transformers>=5, and leaving it at its default there means MoE
        experts are unfused into per-expert tensors on the way out. Loaders that name-match the runtime (fused)
        parameters then silently drop every expert, so refuse to run rather than emit the layout the caller
        explicitly asked us not to produce.
        """
        if self.config.save_original_format:
            return {}
        if "save_original_format" not in inspect.signature(model.save_pretrained).parameters:
            raise RuntimeError(
                "--no-save-original-format requires a transformers version whose save_pretrained accepts "
                f"`save_original_format` (>=5.0); found {transformers.__version__}."
            )
        return {"save_original_format": False}

    def save_hf_model_and_tokenizer(self, state_dict: dict[str, torch.Tensor]):
        state_dict = self._reconcile_drafter_state_dict(state_dict)

        auto_model_class = self.get_transformers_auto_model_class()
        with init_empty_weights():
            model = auto_model_class.from_config(
                self.model_config, torch_dtype=torch.bfloat16, trust_remote_code=self.config.trust_remote_code
            )
        model.to_empty(device="cpu")
        model = self.patch_model_generation_config(model)

        lora_path = self.save_lora_adapter(state_dict)
        if lora_path:
            print(f"Saving lora adapter to {lora_path}")

        drop_tied_target_keys(state_dict, model, self.model_config)

        print(f"Saving model to {self.config.target_dir}")
        model.save_pretrained(self.config.target_dir, state_dict=state_dict, **self._save_format_kwargs(model))
        del state_dict
        del model

        processor = hf_processor(self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code)
        tokenizer = hf_tokenizer(self.hf_model_config_path, trust_remote_code=self.config.trust_remote_code)
        if processor is not None:
            print(f"Saving processor to {self.config.target_dir}")
            processor.save_pretrained(self.config.target_dir)
        if tokenizer is not None:
            print(f"Saving tokenizer to {self.config.target_dir}")
            tokenizer.save_pretrained(self.config.target_dir)

    def upload_to_huggingface(self):
        import requests
        from huggingface_hub import HfApi
        from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

        api = HfApi()
        try:
            # Attempt to create repository
            api.create_repo(repo_id=self.config.hf_upload_path, private=self.config.private, exist_ok=True)
        except HfHubHTTPError as e:
            # Handle authentication/API errors
            if e.response.status_code == 401:
                raise PermissionError(
                    "Hugging Face authentication failed. Verify your token is valid and has write permissions."
                ) from e
            elif e.response.status_code == 404:
                raise RepositoryNotFoundError(f"Repository path not found: {self.config.hf_upload_path}") from e
            else:
                raise ConnectionError(f"Failed to create repository ({e.response.status_code}): {e}") from e
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError("Network connection failed. Check your internet connection.") from e

        try:
            # Attempt folder upload
            api.upload_folder(folder_path=self.config.target_dir, repo_id=self.config.hf_upload_path, repo_type="model")
        except HfHubHTTPError as e:
            if e.response.status_code == 401:
                raise PermissionError("Authentication failed during upload. Token may have expired.") from e
            else:
                raise RuntimeError(f"Upload failed ({e.response.status_code}): {e}") from e
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError("Network interruption during upload. Try again with stable connection.") from e
        except OSError as e:
            raise FileNotFoundError(f"Local folder error: {self.config.target_dir} - {str(e)}") from e
        except Exception as e:
            raise RuntimeError(f"Unexpected error during upload: {str(e)}") from e

    @abstractmethod
    def merge_and_save(self):
        raise NotImplementedError("Subclasses should implement this method")

    @abstractmethod
    def cleanup(self):
        raise NotImplementedError("Subclasses should implement this method to clean up resources if needed")
