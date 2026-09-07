#!/usr/bin/env bash
# setup_fa4_flex.sh
# ---------------------------------------------------------------------------
# Make torch FlexAttention BACKEND="FLASH" (FlashAttention-4 cute-dsl kernel)
# runnable on a node.
#
# It vendors flash-attention `main`'s *pure-Python* `flash_attn/cute/` subpackage
# at a pinned commit over the installed release. The FA2 C++ extension
# (`flash_attn_2_cuda.so`, used by the frozen base model's flash_attention_2
# path) is NEVER touched or rebuilt. Idempotent and safe to call once per node
# before torchrun (an flock also makes it safe if every rank calls it).
#
# Why this is needed:
#   * torch 2.11's flex FLASH codegen imports `flash_attn.cute.block_sparsity`
#     and calls `_flash_attn_fwd(..., score_mod=, mask_mod=, block_sparse_tensors=)`
#     -- the FlexAttention-integration API that only exists in flash-attn `main`,
#     not in the 2.8.3 PyPI release.
#
# Validated against this image:
#   torch 2.11.0+cu130 · nvidia-cutlass-dsl 4.5.2 · quack-kernels 0.5.0
#   GPU: Hopper (SM90) / Blackwell (SM100) -- FA4 requires compute capability 9.x/10.x
# ---------------------------------------------------------------------------
set -euo pipefail

FA_CUTE_PIN="${FA_CUTE_PIN:-0816ef12f424c6ec94b057a72c275b14f6e6edb2}"
FA_REPO="${FA_REPO:-https://github.com/Dao-AILab/flash-attention.git}"

log() { echo "[fa4-setup] $*"; }

# Serialize across a node's ranks (torchrun spawns N procs that may all call this).
exec 9>"/tmp/.fa4_flex_setup.lock"
flock 9

FA_DIR="$(python -c 'import flash_attn, os; print(os.path.dirname(flash_attn.__file__))')"
CUTE_DIR="$FA_DIR/cute"
STAMP="$CUTE_DIR/.fa4_pin"

# --- idempotency: already vendored at this pin? -----------------------------
if [[ -f "$STAMP" && "$(cat "$STAMP" 2>/dev/null)" == "$FA_CUTE_PIN" ]] \
   && python -c 'import flash_attn.cute.block_sparsity' 2>/dev/null; then
  log "already installed at pin ${FA_CUTE_PIN:0:12} -- skipping."
  exit 0
fi

# --- required deps must already be in the image (import-based; pip names noted) ---
python - <<'PY'
import importlib.util, sys
need = {
    "torch":   "torch>=2.11        (provides flex BACKEND='FLASH')",
    "cutlass": "nvidia-cutlass-dsl==4.5.2",
    "quack":   "quack-kernels",
}
missing = [f"{m}  [{p}]" for m, p in need.items() if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("[fa4-setup] MISSING required deps:\n  " + "\n  ".join(missing))
PY

command -v git >/dev/null || { log "ERROR: git not found"; exit 1; }
[[ -w "$FA_DIR" ]] || { log "ERROR: $FA_DIR not writable (run as root / with sudo)"; exit 1; }

# --- fetch just flash_attn/cute at the pin (pure Python, small) --------------
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
(
  cd "$TMP"
  git init -q
  git remote add origin "$FA_REPO"
  git config core.sparseCheckout true
  git sparse-checkout set flash_attn/cute >/dev/null
  git fetch --depth 1 --filter=blob:none origin "$FA_CUTE_PIN" -q
  git checkout -q FETCH_HEAD
)
SRC="$TMP/flash_attn/cute"
[[ -f "$SRC/block_sparsity.py" ]] || { log "ERROR: fetched cute/ lacks block_sparsity.py"; exit 1; }

# --- back up the pristine release cute/ once, then swap in the pinned one ----
# Guard: only back up when the current cute/ is the original release (no
# block_sparsity.py), so re-running never overwrites the backup with a vendored copy.
if [[ ! -e "$FA_DIR/cute.orig" && ! -f "$CUTE_DIR/block_sparsity.py" ]]; then
  cp -a "$CUTE_DIR" "$FA_DIR/cute.orig"
  log "backed up original release cute/ -> $FA_DIR/cute.orig"
fi
rm -rf "$CUTE_DIR"
cp -a "$SRC" "$CUTE_DIR"
find "$CUTE_DIR" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
echo "$FA_CUTE_PIN" > "$STAMP"

# --- verify: cute imports + FA4 registers + FA2 ext (base model) intact ------
python - <<'PY'
import torch                                        # load libc10 before the ext
import flash_attn, flash_attn_2_cuda                # FA2 C++ ext -> base-model path
import flash_attn.cute.interface                    # vendored cute
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch  # noqa: F401
from torch.nn.attention import activate_flash_attention_impl
activate_flash_attention_impl("FA4")
print(f"[fa4-setup] OK: FA4 registered; FA2 ext intact; flash_attn {flash_attn.__version__}")
PY

log "done (pin ${FA_CUTE_PIN:0:12})."
