      
# Reproduce 800k DFlash SFT dataset from:
#   1. nvidia/Nemotron-Post-Training-Dataset-v2
#   2. sahil2801/CodeAlpaca-20k
# sample 780k from ds 1, 20k from ds 2
#
# Output format (per sample):
# {
#   "index":    "<src_dataset>-<src_index_in_split>",
#   "messages": [
#       {"role": str, "content": str, "loss_mask": 0|1},
#       ...
#   ]
# }
# loss_mask=1 iff role == "assistant" (assistant content is always AI generated:
# either by the source dataset's teacher model, or by the regeneration server).
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from datasets import Dataset, concatenate_datasets, load_from_disk
from openai import OpenAI
from tqdm import tqdm

DEFAULT_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "cache",
    "build_dflash",
)

NEMOTRON_KEPT_SPLITS = ["math", "code", "stem", "chat"]
NEMOTRON_SAMPLE_SIZE = 780_000
CODEALPACA_SAMPLE_SIZE = 20_000
PARQUET_SHARD_SIZE = 50_000

# OpenAI chat.completions.create first-class params we forward as-is.
_CREATE_API_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
        "n",
        "logprobs",
        "logit_bias",
        "response_format",
        "tool_choice",
        "tools",
    }
)

# vLLM/SGLang extensions that must ride in extra_body.
_EXTRA_BODY_PARAMS = frozenset(
    {
        "top_k",
        "min_p",
        "repetition_penalty",
        "length_penalty",
        "chat_template_kwargs",
        "include_stop_str_in_output",
        "ignore_eos",
        "min_tokens",
        "skip_special_tokens",
        "spaces_between_special_tokens",
        "truncate_prompt_tokens",
        "guided_json",
        "guided_regex",
        "guided_choice",
        "guided_grammar",
        "guided_decoding_backend",
    }
)

# Script-only keys accepted in --regen-generation-config JSON.
_SCRIPT_ONLY_PARAMS = frozenset({"enable_thinking"})

_PARAM_TYPES: Dict[str, Union[type, Tuple[type, ...]]] = {
    "temperature": (int, float),
    "top_p": (int, float),
    "top_k": int,
    "min_p": (int, float),
    "max_tokens": int,
    "presence_penalty": (int, float),
    "frequency_penalty": (int, float),
    "repetition_penalty": (int, float),
    "length_penalty": (int, float),
    "seed": int,
    "n": int,
    "logprobs": int,
    "min_tokens": int,
    "truncate_prompt_tokens": int,
    "enable_thinking": bool,
    "chat_template_kwargs": dict,
    "logit_bias": dict,
    "response_format": dict,
    "tool_choice": (str, dict),
    "tools": list,
    "stop": (str, list),
    "include_stop_str_in_output": bool,
    "ignore_eos": bool,
    "skip_special_tokens": bool,
    "spaces_between_special_tokens": bool,
    "guided_json": (str, dict),
    "guided_regex": str,
    "guided_choice": list,
    "guided_grammar": str,
    "guided_decoding_backend": str,
}


@dataclass
class RegenGenerationConfig:
    """Parsed regeneration request knobs.

    Only keys explicitly present in --regen-generation-config are populated.
    When the CLI flag is omitted entirely, both dicts stay empty so the server
    falls back to its own generation_config defaults.
    """

    create_kwargs: Dict[str, Any] = field(default_factory=dict)
    extra_body: Dict[str, Any] = field(default_factory=dict)
    enable_thinking: bool = False


def _validate_param(key: str, value: Any) -> Any:
    expected = _PARAM_TYPES.get(key)
    if expected is None:
        return value
    if not isinstance(value, expected):
        type_name = (
            expected.__name__
            if isinstance(expected, type)
            else " or ".join(t.__name__ for t in expected)
        )
        raise ValueError(
            f"Invalid type for '{key}' in --regen-generation-config: "
            f"expected {type_name}, got {type(value).__name__}"
        )
    if key == "chat_template_kwargs":
        enable_thinking = value.get("enable_thinking")
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(
                "chat_template_kwargs.enable_thinking must be a boolean"
            )
    return value


def parse_regen_generation_config(raw: Optional[str]) -> RegenGenerationConfig:
    if raw is None or not raw.strip():
        return RegenGenerationConfig()

    try:
        config = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON for --regen-generation-config: {e}"
        ) from e

    if not isinstance(config, dict):
        raise ValueError("--regen-generation-config must be a JSON object")

    allowed = _CREATE_API_PARAMS | _EXTRA_BODY_PARAMS | _SCRIPT_ONLY_PARAMS
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(
            "Unknown keys in --regen-generation-config: "
            f"{unknown}. Allowed keys: {sorted(allowed)}"
        )

    create_kwargs = {
        key: _validate_param(key, config[key])
        for key in _CREATE_API_PARAMS
        if key in config
    }
    extra_body = {
        key: _validate_param(key, config[key])
        for key in _EXTRA_BODY_PARAMS
        if key in config
    }

    enable_thinking = config.get("enable_thinking")
    if enable_thinking is not None:
        extra_body.setdefault("chat_template_kwargs", {})[
            "enable_thinking"
        ] = enable_thinking
        resolved_enable_thinking = enable_thinking
    else:
        chat_kwargs = extra_body.get("chat_template_kwargs", {})
        nested = chat_kwargs.get("enable_thinking")
        resolved_enable_thinking = bool(nested) if nested is not None else False

    return RegenGenerationConfig(
        create_kwargs=create_kwargs,
        extra_body=extra_body,
        enable_thinking=resolved_enable_thinking,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # Download the two official datasets and save them to persistent storage
    # via `dataset.save_to_disk` before running this script.
    parser.add_argument(
        "--nemotron_post_training_dataset_v2_path", type=str, required=True
    )
    parser.add_argument("--codealpaca_20k_path", type=str, required=True)
    parser.add_argument(
        "--openai_compatible_server",
        type=str,
        default=None,
        help="[DEPRECATED, use --openai_compatible_servers] Single OpenAI "
        "compatible endpoint, e.g. http://localhost:8000 (no trailing /v1).",
    )
    parser.add_argument(
        "--openai_compatible_servers",
        type=str,
        default=None,
        help="Comma-separated list of OpenAI compatible endpoints, e.g. "
        "'http://node0:8000,http://node1:8000'. Requests are round-robined "
        "across endpoints. Takes precedence over --openai_compatible_server.",
    )
    parser.add_argument(
        "--regen_model",
        type=str,
        default=None,
        help="Model name to send to the regen endpoint. If omitted, auto-detect "
        "from /v1/models.",
    )
    parser.add_argument(
        "--regen-generation-config",
        type=parse_regen_generation_config,
        default=None,
        help="JSON object of regeneration sampling params. Only the keys you set "
        "are forwarded to the server; omit this flag to let the server use its "
        "model generation_config defaults. Example: "
        '\'{"temperature": 0.6, "top_p": 0.95, "top_k": 20, '
        '"max_tokens": 4096, "enable_thinking": true}\'. '
        "Non-OpenAI fields (top_k, min_p, chat_template_kwargs, ...) are sent "
        "via extra_body.",
    )
    parser.add_argument(
        "--regen_concurrency",
        type=int,
        default=64,
        help="Number of in-flight requests to the regen endpoint.",
    )
    parser.add_argument(
        "--regen_timeout",
        type=float,
        default=600.0,
        help="HTTP timeout in seconds for each regen request.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for sub-sampling and shuffling the final dataset.",
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=int(os.environ.get("SPECFORGE_DATA_NUM_PROC", 8)),
        help="Worker processes used by `datasets.Dataset.map`.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help="Local directory for the .map() cache. Must be writable - the "
        "source datasets are typically on HDFS where .map() cannot write.",
    )
    parser.add_argument("--output_path", type=str, required=True)
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Per-dataset normalization to the common {index, messages[role,content,loss_mask]}
# ----------------------------------------------------------------------------
def codealpaca_process_fn(sample: Dict[str, Any], idx: int) -> Dict[str, Any]:
    query = []
    if sample.get("instruction"):
        query.append(sample.get("instruction"))
    if sample.get("input"):
        query.append(sample.get("input"))

    return {
        "index": f"codealpaca-{idx}",
        "messages": [
            {"role": "user", "content": "\n".join(query), "loss_mask": 0},
            {"role": "assistant", "content": sample.get("output"), "loss_mask": 1},
        ],
    }


def nemotron_process_fn(
    sample: Dict[str, Any], idx: int, split: str
) -> Dict[str, Any]:
    out_messages: List[Dict[str, Any]] = []
    for m in sample["messages"]:
        role = m["role"]
        content = m["content"] or ""

        out_messages.append(
            {
                "role": role,
                "content": content,
                "loss_mask": 1 if role == "assistant" else 0,
            }
        )
    return {"index": f"nemotron_{split}-{idx}", "messages": out_messages}


# ----------------------------------------------------------------------------
# Dataset builders
# ----------------------------------------------------------------------------
def _map_with_local_cache(
    ds: Dataset,
    fn,
    cache_file: str,
    num_proc: int,
    desc: str,
    **map_kwargs,
) -> Dataset:
    """Wrap Dataset.map() with an explicit local cache file. The source dataset
    may live on a read-only / non-POSIX filesystem (e.g. HDFS) where the default
    in-place cache write fails."""
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    return ds.map(
        fn,
        num_proc=num_proc,
        cache_file_name=cache_file,
        desc=desc,
        **map_kwargs,
    )


def build_codealpaca(args: argparse.Namespace) -> Dataset:
    ds = load_from_disk(args.codealpaca_20k_path)
    if hasattr(ds, "keys"):
        ds = ds["train"]
    original_cols = ds.column_names

    ds = _map_with_local_cache(
        ds,
        codealpaca_process_fn,
        cache_file=os.path.join(args.cache_dir, "codealpaca-normalized.arrow"),
        num_proc=args.num_proc,
        desc="normalize codealpaca-20k",
        with_indices=True,
        remove_columns=original_cols,
    )

    if len(ds) > CODEALPACA_SAMPLE_SIZE:
        ds = ds.shuffle(seed=args.seed).select(range(CODEALPACA_SAMPLE_SIZE))
    return ds


def _proportional_quota(
    split_sizes: Dict[str, int], target_total: int
) -> Dict[str, int]:
    """Largest-remainder apportionment: split `target_total` across splits so
    each per-split quota stays as close as possible to its share of the total
    pool, and the quotas sum to exactly `target_total` (or to the pool size if
    the pool is smaller)."""
    pool_total = sum(split_sizes.values())
    target_total = min(target_total, pool_total)

    raw = {s: target_total * n / pool_total for s, n in split_sizes.items()}
    floors = {s: int(v) for s, v in raw.items()}
    remaining = target_total - sum(floors.values())

    # Distribute the leftover by largest fractional remainder, capped by the
    # actual split size so we never ask for more samples than exist.
    remainders = sorted(
        split_sizes.keys(),
        key=lambda s: (raw[s] - floors[s], split_sizes[s]),
        reverse=True,
    )
    i = 0
    while remaining > 0 and i < len(remainders) * 4:
        s = remainders[i % len(remainders)]
        if floors[s] < split_sizes[s]:
            floors[s] += 1
            remaining -= 1
        i += 1
    return floors


def build_nemotron(args: argparse.Namespace) -> Dataset:
    dsd = load_from_disk(args.nemotron_post_training_dataset_v2_path)

    split_sizes: Dict[str, int] = {}
    for split in NEMOTRON_KEPT_SPLITS:
        if split not in dsd:
            raise KeyError(
                f"Expected split '{split}' in Nemotron dataset, got {list(dsd.keys())}"
            )
        split_sizes[split] = len(dsd[split])

    quotas = _proportional_quota(split_sizes, NEMOTRON_SAMPLE_SIZE)
    pool_total = sum(split_sizes.values())
    print(
        f"  nemotron pool total: {pool_total}, target: {min(NEMOTRON_SAMPLE_SIZE, pool_total)}"
    )
    for s in NEMOTRON_KEPT_SPLITS:
        pct = 100.0 * split_sizes[s] / pool_total
        print(
            f"    {s:>5}: pool={split_sizes[s]:>7} ({pct:5.2f}%) -> sample={quotas[s]:>6}"
        )

    normalized_parts: List[Dataset] = []
    for split_idx, split in enumerate(NEMOTRON_KEPT_SPLITS):
        n = quotas[split]
        if n == 0:
            continue

        split_ds = dsd[split]
        original_cols = split_ds.column_names
        split_ds = _map_with_local_cache(
            split_ds,
            nemotron_process_fn,
            cache_file=os.path.join(
                args.cache_dir, f"nemotron-{split}-normalized.arrow"
            ),
            num_proc=args.num_proc,
            desc=f"normalize nemotron[{split}]",
            with_indices=True,
            fn_kwargs={"split": split},
            remove_columns=original_cols,
        )
        
        split_ds = split_ds.shuffle(seed=args.seed + split_idx)
        if n < len(split_ds):
            split_ds = split_ds.select(range(n))
        normalized_parts.append(split_ds)

    combined = concatenate_datasets(normalized_parts)
    return combined


# ----------------------------------------------------------------------------
# Optional regeneration via an OpenAI-compatible server
# ----------------------------------------------------------------------------
def _build_chat_completion_kwargs(
    model: str,
    messages: List[Dict[str, str]],
    regen_config: RegenGenerationConfig,
) -> Dict[str, Any]:
    """Assemble kwargs for client.chat.completions.create.

    Only explicitly configured sampling params are included so the server can
    apply its own generation_config defaults for anything omitted.
    """
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        **regen_config.create_kwargs,
    }
    if regen_config.extra_body:
        kwargs["extra_body"] = regen_config.extra_body
    return kwargs


# Reasoning parsers across OpenAI-compatible servers disagree on the field
# name: SGLang uses ``reasoning_content`` while vLLM uses ``reasoning``. Check
# both so we don't silently drop the chain-of-thought.
_REASONING_FIELDS = ("reasoning_content", "reasoning")


def _assemble_message_content(message: Any, enable_thinking: bool) -> str:
    """Render the assistant turn as raw text matching the Qwen3 chat template.

    The result mirrors what ``tokenizer.apply_chat_template`` emits for the
    assistant body, so it can be stored as ``content`` and fed directly to SFT.
    """
    answer = message.content or ""
    reasoning = ""
    if enable_thinking:
        for field in _REASONING_FIELDS:
            reasoning = getattr(message, field, None) or ""
            if reasoning:
                break
        # Servers without a reasoning parser leave the trace inline in content.
        if not reasoning and "</think>" in answer:
            head, _, answer = answer.partition("</think>")
            reasoning = head.split("<think>")[-1]
    reasoning = reasoning.strip("\n")
    answer = answer.lstrip("\n")
    return f"<think>\n{reasoning}\n</think>\n\n{answer}"


# Total attempts per assistant turn before giving up: 1 initial run + 2 retries.
_MAX_REGEN_ATTEMPTS = 3


def _regen_one(
    client: OpenAI,
    model: str,
    sample: Dict[str, Any],
    regen_config: RegenGenerationConfig,
) -> Dict[str, Any]:
    """Sequentially regenerate every assistant turn in a single sample.

    Each assistant turn is regenerated conditioning on the (regenerated) history
    so multi-turn samples stay self-consistent.

    Each turn is attempted up to ``_MAX_REGEN_ATTEMPTS`` times. An attempt is
    considered failed when the API call raises, or when the server reports
    ``finish_reason == "length"`` (the generation hit ``max_tokens`` before
    finishing, which usually means the answer was never emitted). Retries rely on
    the server's sampling stochasticity to produce a different (shorter) output.
    If every attempt fails the turn falls back to the original assistant content
    and the per-attempt errors are surfaced to the caller for logging.
    """
    new_messages: List[Dict[str, Any]] = []
    history: List[Dict[str, str]] = []
    turn_errors: List[str] = []
    fallback_turns = 0
    for turn_idx, m in enumerate(sample["messages"]):
        role = m["role"]
        content = m["content"]
        if role != "assistant":
            new_messages.append(
                {"role": role, "content": content, "loss_mask": 0}
            )
            history.append({"role": role, "content": content})
            continue

        new_content: Optional[str] = None
        attempt_errors: List[str] = []
        for attempt in range(_MAX_REGEN_ATTEMPTS):
            try:
                resp = client.chat.completions.create(
                    **_build_chat_completion_kwargs(model, history, regen_config)
                )
                choice = resp.choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason == "length":
                    # Hit max_tokens mid-generation: treat as a failure and retry.
                    attempt_errors.append(
                        f"turn={turn_idx} attempt={attempt}: finish_reason=length "
                        "(hit max_tokens before finishing)"
                    )
                    continue
                new_content = _assemble_message_content(
                    choice.message, regen_config.enable_thinking
                )
                break
            except Exception as e:
                attempt_errors.append(
                    f"turn={turn_idx} attempt={attempt}: {e!r}"
                )

        if new_content is None:
            # All attempts failed -> fall back to the original assistant content
            # and surface the collected errors so the caller can log them.
            turn_errors.extend(attempt_errors)
            fallback_turns += 1
            new_content = content

        new_messages.append(
            {"role": "assistant", "content": new_content, "loss_mask": 1}
        )
        history.append({"role": "assistant", "content": new_content})

    return {
        "index": sample["index"],
        "messages": new_messages,
        "_regen_errors": turn_errors,
        "_fallback_turns": fallback_turns,
    }


def _resolve_endpoints(args: argparse.Namespace) -> List[str]:
    """Normalize CLI flags into a non-empty list of /v1 base URLs."""
    raw_list: List[str] = []
    if args.openai_compatible_servers:
        raw_list = [
            s.strip() for s in args.openai_compatible_servers.split(",") if s.strip()
        ]
    elif args.openai_compatible_server:
        raw_list = [args.openai_compatible_server]

    endpoints: List[str] = []
    for url in raw_list:
        u = url.rstrip("/")
        if not u.endswith("/v1"):
            u = u + "/v1"
        endpoints.append(u)
    return endpoints


def regenerate_assistant_content(
    ds: Dataset, args: argparse.Namespace
) -> Dataset:
    endpoints = _resolve_endpoints(args)
    if not endpoints:
        raise ValueError(
            "No regen endpoint provided. Pass --openai_compatible_servers."
        )
    print(f"Using {len(endpoints)} regen endpoint(s): {endpoints}")

    # One OpenAI client per endpoint. Samples are NOT statically pinned to an
    # endpoint; instead every endpoint runs a fixed pool of worker threads that
    # pull from a single shared queue (work-stealing), so fast endpoints grab
    # more work and slow ones less -- keeping all per-node vLLM servers saturated
    # despite the large per-sample generation-time variance.
    clients = [
        OpenAI(base_url=url, api_key="EMPTY", timeout=args.regen_timeout)
        for url in endpoints
    ]

    if args.regen_model is None:
        try:
            models = clients[0].models.list()
            model = models.data[0].id
            print(f"Auto-detected regen model: {model}")
        except Exception as e:
            raise ValueError(
                "Could not auto-detect model id from the first server, please "
                "pass --regen_model explicitly"
            ) from e
    else:
        model = args.regen_model

    regen_config: RegenGenerationConfig = args.regen_generation_config
    if regen_config is None:
        regen_config = RegenGenerationConfig()
    print(
        "Regeneration config: "
        f"create_kwargs={regen_config.create_kwargs or '{}'}, "
        f"extra_body={regen_config.extra_body or '{}'}, "
        f"enable_thinking={regen_config.enable_thinking}"
    )

    # Smoke-test every endpoint before launching the full job. This fails fast if
    # any node did not start its local vLLM server correctly.
    smoke_config = RegenGenerationConfig(
        create_kwargs=dict(regen_config.create_kwargs),
        extra_body=dict(regen_config.extra_body),
        enable_thinking=regen_config.enable_thinking,
    )
    smoke_config.create_kwargs.setdefault("max_tokens", 1)
    for idx, client in enumerate(clients):
        try:
            _ = client.chat.completions.create(
                **_build_chat_completion_kwargs(
                    model, [{"role": "user", "content": "hi"}], smoke_config
                )
            )
        except Exception as e:
            raise RuntimeError(
                f"Smoke test failed on endpoint #{idx} ({endpoints[idx]}): {e!r}"
            ) from e

    results: List[Optional[Dict[str, Any]]] = [None] * len(ds)
    crash_fallback_samples = 0
    fallback_samples = 0
    fallback_turns_total = 0
    n_clients = len(clients)

    # Work-stealing dispatch: split the total concurrency budget into a fixed pool
    # of threads per endpoint, all pulling sample indices from one shared iterator.
    # Each thread is bound to one endpoint (so per-endpoint concurrency stays
    # capped at `per_endpoint`), but whichever thread is free grabs the next global
    # sample -- so endpoints that finish faster automatically process more samples.
    per_endpoint = max(1, args.regen_concurrency // n_clients)
    total_threads = per_endpoint * n_clients
    print(
        f"Work-stealing dispatch: {n_clients} endpoint(s) x {per_endpoint} "
        f"thread(s) = {total_threads} concurrent requests over a shared queue."
    )

    idx_iter = iter(range(len(ds)))
    idx_lock = threading.Lock()
    stats_lock = threading.Lock()
    pbar = tqdm(total=len(ds), desc="regen assistant turns")

    def _next_index() -> Optional[int]:
        with idx_lock:
            return next(idx_iter, None)

    def _endpoint_worker(client: OpenAI) -> None:
        nonlocal crash_fallback_samples, fallback_samples, fallback_turns_total
        while True:
            i = _next_index()
            if i is None:
                return
            sample_index = ds[i]["index"]
            try:
                result = _regen_one(client, model, ds[i], regen_config)
            except Exception as e:
                results[i] = dict(ds[i])
                with stats_lock:
                    crash_fallback_samples += 1
                    tqdm.write(
                        f"[regen][{sample_index}] task crashed, keeping ORIGINAL "
                        f"sample: {e!r}"
                    )
                    pbar.update(1)
                continue

            fallback_turns = result.pop("_fallback_turns", 0)
            turn_errs = result.pop("_regen_errors", []) or []
            results[i] = result
            with stats_lock:
                if fallback_turns:
                    fallback_samples += 1
                    fallback_turns_total += fallback_turns
                    tqdm.write(
                        f"[regen][{sample_index}] WARNING: {fallback_turns} "
                        f"assistant turn(s) fell back to ORIGINAL content after "
                        f"{_MAX_REGEN_ATTEMPTS} failed attempt(s): "
                        f"{'; '.join(turn_errs)}"
                    )
                pbar.update(1)

    with ThreadPoolExecutor(max_workers=total_threads) as exe:
        worker_futs = [
            exe.submit(_endpoint_worker, clients[t % n_clients])
            for t in range(total_threads)
        ]
        # Propagate any unexpected error from a worker loop itself.
        for f in worker_futs:
            f.result()
    pbar.close()

    total_fallback_samples = crash_fallback_samples + fallback_samples
    fallback_ratio = total_fallback_samples / len(ds) if len(ds) else 0.0
    print(
        f"Regeneration done: {total_fallback_samples}/{len(ds)} sample(s) "
        f"({fallback_ratio:.4%}) fell back to original content "
        f"(task-crash={crash_fallback_samples}, retry-exhausted={fallback_samples} "
        f"covering {fallback_turns_total} turn(s))."
    )
    return Dataset.from_list(results)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def dump_parquet(ds: Dataset, output_path: str) -> None:
    """Save `ds` as multiple parquet shards under `output_path`.
    """
    os.makedirs(output_path, exist_ok=True)
    num_shards = max(1, (len(ds) + PARQUET_SHARD_SIZE - 1) // PARQUET_SHARD_SIZE)
    print(
        f"Writing {len(ds)} samples to {num_shards} parquet shards under {output_path}"
    )
    for shard_idx in tqdm(range(num_shards), desc="write parquet shards"):
        shard = ds.shard(num_shards=num_shards, index=shard_idx, contiguous=True)
        shard_name = f"data-{shard_idx:05d}-of-{num_shards:05d}.parquet"
        shard.to_parquet(os.path.join(output_path, shard_name))


def main():
    args = parse_args()

    # Step 1 - normalize codealpaca-20k
    print("[1/4] Normalizing CodeAlpaca-20K ...")
    codealpaca_ds = build_codealpaca(args)
    print(f"  -> {len(codealpaca_ds)} samples")

    # Step 2 - normalize nemotron-post-training-dataset-v2 and sample 780k from it
    print("[2/4] Normalizing & sub-sampling Nemotron-Post-Training-Dataset-v2 ...")
    nemotron_ds = build_nemotron(args)
    print(f"  -> {len(nemotron_ds)} samples")

    # Step 3 - combine the two datasets and dump to parquet
    print("[3/4] Combining and shuffling ...")
    combined = concatenate_datasets([codealpaca_ds, nemotron_ds])
    combined = combined.shuffle(seed=args.seed)
    print(f"  combined size: {len(combined)}")

    # Step 4 - (optional) regenerate with the base model
    if args.openai_compatible_servers or args.openai_compatible_server:
        print(
            f"[4/4] Regenerating assistant content via "
            f"{args.openai_compatible_servers or args.openai_compatible_server}"
        )
        combined = regenerate_assistant_content(combined, args)
    else:
        print("[4/4] Skipping regeneration (no --openai_compatible_server(s) given)")

    print(f"Dumping to {args.output_path}")
    dump_parquet(combined, args.output_path)
    print(f"Show case a sample at 432: {combined[432]}")
    print("Done.")


if __name__ == "__main__":
    main()
