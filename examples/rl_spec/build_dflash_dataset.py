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
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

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
        help="If set, regenerate every assistant turn via this OpenAI compatible "
        "endpoint, e.g. http://localhost:30000 (no trailing /v1).",
    )
    parser.add_argument(
        "--regen_model",
        type=str,
        default=None,
        help="Model name to send to the regen endpoint. If omitted, auto-detect "
        "from /v1/models.",
    )
    parser.add_argument("--regen_temperature", type=float, default=0.6)
    parser.add_argument("--regen_top_p", type=float, default=0.95)
    parser.add_argument("--regen_top_k", type=int, default=20)
    parser.add_argument("--regen_min_p", type=float, default=0.0)
    parser.add_argument("--regen_max_tokens", type=int, default=4096)
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        help="If set, keep the reasoning trace wrapped in <think>...</think> in "
        "the regenerated assistant content. If unset, inject the /no_think soft "
        "switch and strip any reasoning, keeping only the final message.",
    )
    parser.add_argument(
        "--regen_concurrency",
        type=int,
        default=64,
        help="Number of in-flight requests to the regen endpoint.",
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
def build_regen_extra_body(
    enable_thinking: bool, top_k: int = 20, min_p: float = 0.0
) -> Dict[str, Any]:
    """Build the ``extra_body`` payload for the regen request.

    Carries two kinds of non-standard fields that the OpenAI Python client does
    not expose as first-class arguments:

    * ``chat_template_kwargs.enable_thinking`` - reasoning models (e.g. Qwen3)
      only emit their ``<think>`` trace when the chat template is rendered with
      ``enable_thinking=True``. A no-op for models/servers that ignore it.
    * ``top_k`` / ``min_p`` - sampling knobs supported by SGLang/vLLM but absent
      from the OpenAI schema, so they must be passed via ``extra_body``.
    """
    return {
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "top_k": top_k,
        "min_p": min_p,
    }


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


def _final_answer_is_empty(content: str) -> bool:
    """Whether the assistant's final answer (text after the ``</think>`` block)
    is empty. This typically happens when the model exhausts ``max_tokens``
    while still reasoning, so it never emits an actual answer."""
    answer = content.rpartition("</think>")[2]
    return not answer.strip()


def _regen_one(
    client: OpenAI,
    model: str,
    sample: Dict[str, Any],
    temperature: float,
    top_p: float,
    max_tokens: int,
    extra_body: Optional[Dict[str, Any]] = None,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Sequentially regenerate every assistant turn in a single sample.

    Each assistant turn is regenerated conditioning on the (regenerated) history
    so multi-turn samples stay self-consistent.
    """
    new_messages: List[Dict[str, Any]] = []
    history: List[Dict[str, str]] = []
    turn_errors: List[str] = []
    empty_answer_turns = 0
    for turn_idx, m in enumerate(sample["messages"]):
        role = m["role"]
        content = m["content"]
        if role != "assistant":
            new_messages.append(
                {"role": role, "content": content, "loss_mask": 0}
            )
            history.append({"role": role, "content": content})
            continue

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=history,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                stream=False,
                extra_body=extra_body or {},
            )
            new_content = _assemble_message_content(
                resp.choices[0].message, enable_thinking
            )
        except Exception as e:
            # Fall back to the original assistant content on transient errors,
            # but surface the failure so the caller can log it with the sample's index.
            turn_errors.append(f"turn={turn_idx}: {e!r}")
            new_content = content

        if _final_answer_is_empty(new_content):
            empty_answer_turns += 1

        new_messages.append(
            {"role": "assistant", "content": new_content, "loss_mask": 1}
        )
        history.append({"role": "assistant", "content": new_content})

    return {
        "index": sample["index"],
        "messages": new_messages,
        "_regen_errors": turn_errors,
        "_empty_answer_turns": empty_answer_turns,
    }


def regenerate_assistant_content(
    ds: Dataset, args: argparse.Namespace
) -> Dataset:
    base_url = args.openai_compatible_server.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    client = OpenAI(base_url=base_url, api_key="EMPTY")

    if args.regen_model is None:
        try:
            models = client.models.list()
            model = models.data[0].id
            print(f"Auto-detected regen model: {model}")
        except Exception as e:
            raise ValueError(
                "Could not auto-detect model id from the server, please pass "
                "--regen_model explicitly"
            ) from e
    else:
        model = args.regen_model

    extra_body = build_regen_extra_body(
        args.enable_thinking, args.regen_top_k, args.regen_min_p
    )

    # Smoke-test the endpoint before launching the full job.
    _ = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1,
        temperature=0.0,
        extra_body=extra_body,
    )

    results: List[Optional[Dict[str, Any]]] = [None] * len(ds)
    full_fallback = 0
    per_turn_failures = 0
    empty_answer_samples = 0
    with ThreadPoolExecutor(max_workers=args.regen_concurrency) as exe:
        futs = {
            exe.submit(
                _regen_one,
                client,
                model,
                ds[i],
                args.regen_temperature,
                args.regen_top_p,
                args.regen_max_tokens,
                extra_body,
                args.enable_thinking,
            ): i
            for i in range(len(ds))
        }
        for fut in tqdm(
            as_completed(futs), total=len(futs), desc="regen assistant turns"
        ):
            i = futs[fut]
            sample_index = ds[i]["index"]
            try:
                result = fut.result()
            except Exception as e:
                tqdm.write(
                    f"[regen][{sample_index}] task crashed, keeping ORIGINAL sample: {e!r}"
                )
                full_fallback += 1
                results[i] = dict(ds[i])
                continue

            turn_errs = result.pop("_regen_errors", []) or []
            if turn_errs:
                per_turn_failures += len(turn_errs)
                tqdm.write(
                    f"[regen][{sample_index}] {len(turn_errs)} assistant turn(s) "
                    f"fell back to original content: {'; '.join(turn_errs)}"
                )
            if result.pop("_empty_answer_turns", 0):
                empty_answer_samples += 1
                tqdm.write(
                    f"[regen][{sample_index}] empty assistant answer "
                    f"(likely hit max_tokens={args.regen_max_tokens} while reasoning)"
                )
            results[i] = result

    empty_ratio = empty_answer_samples / len(ds) if len(ds) else 0.0
    print(
        f"Regeneration done: full-sample fallbacks={full_fallback}/{len(ds)}, "
        f"per-turn API errors={per_turn_failures}, "
        f"empty-assistant-content samples={empty_answer_samples}/{len(ds)} "
        f"({empty_ratio:.4%})"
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
    if args.openai_compatible_server is not None:
        print(
            f"[4/4] Regenerating assistant content via {args.openai_compatible_server}"
        )
        combined = regenerate_assistant_content(combined, args)
    else:
        print("[4/4] Skipping regeneration (no --openai_compatible_server given)")

    print(f"Dumping to {args.output_path}")
    dump_parquet(combined, args.output_path)
    print(f"Show case a sample at 432: {combined[432]}")
    print("Done.")


if __name__ == "__main__":
    main()
