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

"""Time and check the fused split-KV merge epilogue against the tensor-op version.

    python examples/rl_spec/profiling/bench_merge_epilogue.py

Reports, per (Q, heads) point, the forward and backward wall time and peak allocation of
both, plus whether the fused result is bitwise equal. This is the per-layer epilogue only
-- multiply by the draft layer count for the step-level saving.
"""

import argparse

import torch

from verl.models.transformers.dflash.merge_kernels import (
    _eager_scale_and_pack,
    fused_epilogue_available,
    scale_and_pack,
)

HEAD_DIM = 128


def _eager_with_grad(out, share, grad):
    packed = _eager_scale_and_pack(out, share)
    g_out, g_share = torch.autograd.grad(packed, [out, share], grad)
    return packed, g_out, g_share


def _fused_with_grad(out, share, grad):
    packed = scale_and_pack(out, share)
    g_out, g_share = torch.autograd.grad(packed, [out, share], grad)
    return packed, g_out, g_share


def _time(fn, args, iters=20):
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    return start.elapsed_time(end) / iters, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--queries", type=int, nargs="+", default=[2048, 8192, 16384, 32768])
    args = ap.parse_args()

    device = "cuda"
    print(f"{'Q':>7} {'heads':>6} {'partial':>9} | {'eager ms':>9} {'fused ms':>9} {'speedup':>8}"
          f" | {'eager MiB':>10} {'fused MiB':>10} | bitwise")
    for q_len in args.queries:
        torch.manual_seed(0)
        out = torch.randn(1, args.heads, q_len, HEAD_DIM, device=device, dtype=torch.bfloat16,
                          requires_grad=True)
        share = torch.rand(1, args.heads, q_len, device=device, dtype=torch.float32, requires_grad=True)
        grad = torch.randn(1, q_len, args.heads * HEAD_DIM, device=device, dtype=torch.bfloat16)
        assert fused_epilogue_available(out, share), "fused path not taken -- nothing to compare"

        ref = _eager_with_grad(out, share, grad)
        got = _fused_with_grad(out, share, grad)
        bitwise = [torch.equal(a, b) for a, b in zip(ref, got, strict=True)]
        share_err = (got[2] - ref[2]).abs().max().item() / ref[2].abs().max().clamp_min(1e-9).item()

        t_eager, m_eager = _time(_eager_with_grad, (out, share, grad))
        t_fused, m_fused = _time(_fused_with_grad, (out, share, grad))
        mib = out.numel() * out.element_size() / 2**20
        print(f"{q_len:>7} {args.heads:>6} {mib:>8.0f}M | {t_eager:>9.3f} {t_fused:>9.3f}"
              f" {t_eager / t_fused:>7.2f}x | {m_eager:>10.1f} {m_fused:>10.1f}"
              f" | packed={bitwise[0]} grad_out={bitwise[1]} grad_share={bitwise[2]}"
              f" (rel {share_err:.2e})")


if __name__ == "__main__":
    main()
