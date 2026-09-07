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
"""Correctness tests for the unified DFlash draft losses (CE / KL / TV).

Covers, for each loss and each backend (``torch`` reference, memory-efficient
``chunked`` autograd.Function, and the optional ``triton`` fast path):

* forward value -- against an independent closed-form (``F.cross_entropy`` /
  ``F.kl_div`` / the ``TV = 1 - sum min(p_s, p_t)`` identity), and across
  several chunk sizes so the chunking itself is exercised;
* backward -- the analytical gradients w.r.t. the student hidden states and the
  shared lm_head weight match autograd of the materialized reference, and the
  (detached) teacher tensors never receive gradient.
"""

import pytest
import torch
import torch.nn.functional as F

from verl.models.transformers.draft_loss import (
    DRAFT_LOSS_TYPES,
    ce_loss,
    ce_reference,
    compute_token_loss,
    compute_token_loss_with_metrics,
    e2e_multi_step_tv,
    gac_loss,
    gac_reference,
    kl_loss,
    kl_reference,
    student_argmax_and_ce,
    tv_loss,
    tv_reference,
)

M = 37  # supervised draft positions (deliberately not a multiple of chunk sizes)
H = 48
V = 130


def _make_inputs(device, dtype=torch.float32, seed=0, requires_grad=True):
    torch.manual_seed(seed)
    s_h = torch.randn(M, H, device=device, dtype=dtype, requires_grad=requires_grad)
    t_h = torch.randn(M, H, device=device, dtype=dtype)
    s_w = (torch.randn(V, H, device=device, dtype=dtype) * 0.05).requires_grad_(requires_grad)
    t_w = torch.randn(V, H, device=device, dtype=dtype) * 0.05
    target_ids = torch.randint(0, V, (M,), device=device)
    return s_h, s_w, t_h, t_w, target_ids


# --------------------------------------------------------------------------- #
# Forward: closed-form references                                             #
# --------------------------------------------------------------------------- #


def test_ce_forward_matches_cross_entropy():
    s_h, s_w, _, _, target_ids = _make_inputs("cpu", requires_grad=False)
    logits = (s_h @ s_w.T).float()
    expected = F.cross_entropy(logits, target_ids, reduction="none")
    torch.testing.assert_close(ce_reference(s_h, s_w, target_ids), expected)


def test_kl_forward_matches_kl_div():
    s_h, s_w, t_h, t_w, _ = _make_inputs("cpu", requires_grad=False)
    s_logp = (s_h @ s_w.T).float().log_softmax(-1)
    t_logp = (t_h @ t_w.T).float().log_softmax(-1)
    # forward KL(p_t || p_s) and reverse KL(p_s || p_t) via F.kl_div.
    fwd = F.kl_div(s_logp, t_logp.exp(), reduction="none").sum(-1)
    rev = F.kl_div(t_logp, s_logp.exp(), reduction="none").sum(-1)
    torch.testing.assert_close(kl_reference(s_h, s_w, t_h, t_w, "forward"), fwd, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(kl_reference(s_h, s_w, t_h, t_w, "reverse"), rev, atol=1e-5, rtol=1e-4)


def test_tv_forward_identity_and_range():
    s_h, s_w, t_h, t_w, _ = _make_inputs("cpu", requires_grad=False)
    p_s = (s_h @ s_w.T).float().softmax(-1)
    p_t = (t_h @ t_w.T).float().softmax(-1)
    tv = tv_reference(s_h, s_w, t_h, t_w)
    # TV = 1 - sum_v min(p_s, p_t), and lies in [0, 1].
    torch.testing.assert_close(tv, 1.0 - torch.minimum(p_s, p_t).sum(-1), atol=1e-5, rtol=1e-4)
    assert (tv >= -1e-6).all() and (tv <= 1.0 + 1e-6).all()


def test_gac_forward_identity_and_range():
    s_h, s_w, t_h, t_w, _ = _make_inputs("cpu", requires_grad=False)
    p_t = (t_h @ t_w.T).float().softmax(-1)
    # GAC loss = 1 - A_tau, A_tau = sum_v softmax(z_s / tau)_v * p_t(v).
    for tau in (1.0, 0.5, 0.1):
        g = ((s_h @ s_w.T).float() / tau).softmax(-1)
        expected = 1.0 - (g * p_t).sum(-1)
        torch.testing.assert_close(gac_reference(s_h, s_w, t_h, t_w, tau, 1.0), expected, atol=1e-5, rtol=1e-4)
        gac = gac_reference(s_h, s_w, t_h, t_w, tau, 1.0)
        assert (gac >= -1e-6).all() and (gac <= 1.0 + 1e-6).all()


def test_gac_endpoints_serving_and_overlap():
    """tau -> 0 recovers the greedy serving acceptance p_t(argmax p_s); tau = 1 gives
    the overlap A_1 = sum_v p_s(v) p_t(v)."""
    s_h, s_w, t_h, t_w, _ = _make_inputs("cpu", requires_grad=False)
    p_s = (s_h @ s_w.T).float().softmax(-1)
    p_t = (t_h @ t_w.T).float().softmax(-1)
    # tau = 1: A_1 = <p_s, p_t>.
    a1 = 1.0 - gac_reference(s_h, s_w, t_h, t_w, 1.0, 1.0)
    torch.testing.assert_close(a1, (p_s * p_t).sum(-1), atol=1e-5, rtol=1e-4)
    # tau -> 0: A_tau -> p_t(argmax p_s) (exact greedy serving acceptance).
    a0 = 1.0 - gac_reference(s_h, s_w, t_h, t_w, 1e-4, 1.0)
    greedy = p_t.gather(-1, p_s.argmax(-1, keepdim=True)).squeeze(-1)
    torch.testing.assert_close(a0, greedy, atol=1e-4, rtol=1e-3)


# --------------------------------------------------------------------------- #
# Forward: chunked backend == reference across chunk sizes                    #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", [1, 8, M, 4096])
def test_chunked_forward_matches_reference(chunk_size):
    s_h, s_w, t_h, t_w, target_ids = _make_inputs("cpu", requires_grad=False)
    torch.testing.assert_close(
        ce_loss(s_h, s_w, target_ids, chunk_size=chunk_size, backend="chunked"),
        ce_reference(s_h, s_w, target_ids),
    )
    for direction in ("forward", "reverse"):
        torch.testing.assert_close(
            kl_loss(s_h, s_w, t_h, t_w, direction, chunk_size=chunk_size, backend="chunked"),
            kl_reference(s_h, s_w, t_h, t_w, direction),
            atol=1e-5,
            rtol=1e-4,
        )
    torch.testing.assert_close(
        tv_loss(s_h, s_w, t_h, t_w, chunk_size=chunk_size, backend="chunked"),
        tv_reference(s_h, s_w, t_h, t_w),
        atol=1e-5,
        rtol=1e-4,
    )
    for tau in (1.0, 0.3):
        torch.testing.assert_close(
            gac_loss(s_h, s_w, t_h, t_w, tau, 1.0, chunk_size=chunk_size, backend="chunked"),
            gac_reference(s_h, s_w, t_h, t_w, tau, 1.0),
            atol=1e-5,
            rtol=1e-4,
        )


# --------------------------------------------------------------------------- #
# Backward: chunked analytical grads == autograd of the reference             #
# --------------------------------------------------------------------------- #


def _grads(loss_vec, s_h, s_w):
    g = torch.randn_like(loss_vec)
    dh, dw = torch.autograd.grad((loss_vec * g).sum(), (s_h, s_w), retain_graph=False)
    return g, dh, dw


def _check_backend_grads(make_loss_ref, make_loss_test, seed):
    s_h, s_w, t_h, t_w, target_ids = _make_inputs("cpu", seed=seed)
    ref = make_loss_ref(s_h, s_w, t_h, t_w, target_ids)
    g = torch.randn_like(ref)
    dh_ref, dw_ref = torch.autograd.grad((ref * g).sum(), (s_h, s_w))

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    test = make_loss_test(s_h2, s_w2, t_h, t_w, target_ids)
    dh_t, dw_t = torch.autograd.grad((test * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh_t, dh_ref, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(dw_t, dw_ref, atol=1e-4, rtol=1e-3)


def test_ce_chunked_backward():
    _check_backend_grads(
        lambda sh, sw, th, tw, ti: ce_reference(sh, sw, ti),
        lambda sh, sw, th, tw, ti: ce_loss(sh, sw, ti, chunk_size=8, backend="chunked"),
        seed=1,
    )


@pytest.mark.parametrize("backend", ["torch", "chunked"])
def test_ce_backend_matches_native_cross_entropy(backend):
    """Every CPU CE backend (torch / chunked) reproduces native ``F.cross_entropy``
    in both the forward value and the d_hidden / d_weight gradients. This guards the
    CE path that ``mtp``/``dflash`` now route through ``loss_backend`` (instead of the
    dense logits fallback)."""
    s_h, s_w, _, _, target_ids = _make_inputs("cpu", seed=5)
    native = F.cross_entropy((s_h @ s_w.T).float(), target_ids, reduction="none")
    g = torch.randn_like(native)
    dh_ref, dw_ref = torch.autograd.grad((native * g).sum(), (s_h, s_w))

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    out = ce_loss(s_h2, s_w2, target_ids, chunk_size=8, backend=backend)
    torch.testing.assert_close(out, native, atol=1e-5, rtol=1e-4)
    dh, dw = torch.autograd.grad((out * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh, dh_ref, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_kl_chunked_backward(direction):
    _check_backend_grads(
        lambda sh, sw, th, tw, ti: kl_reference(sh, sw, th, tw, direction),
        lambda sh, sw, th, tw, ti: kl_loss(sh, sw, th, tw, direction, chunk_size=8, backend="chunked"),
        seed=2,
    )


def test_tv_chunked_backward():
    _check_backend_grads(
        lambda sh, sw, th, tw, ti: tv_reference(sh, sw, th, tw),
        lambda sh, sw, th, tw, ti: tv_loss(sh, sw, th, tw, chunk_size=8, backend="chunked"),
        seed=3,
    )


@pytest.mark.parametrize("tau", [1.0, 0.3])
def test_gac_chunked_backward(tau):
    _check_backend_grads(
        lambda sh, sw, th, tw, ti: gac_reference(sh, sw, th, tw, tau, 1.0),
        lambda sh, sw, th, tw, ti: gac_loss(sh, sw, th, tw, tau, 1.0, chunk_size=8, backend="chunked"),
        seed=4,
    )


def test_teacher_tensors_do_not_receive_grad():
    s_h, s_w, t_h, t_w, _ = _make_inputs("cpu")
    t_h = t_h.clone().requires_grad_(True)
    t_w = t_w.clone().requires_grad_(True)
    loss = kl_loss(s_h, s_w, t_h, t_w, "forward", backend="chunked").sum()
    loss.backward()
    assert t_h.grad is None and t_w.grad is None


# --------------------------------------------------------------------------- #
# Dispatch + metrics helpers                                                  #
# --------------------------------------------------------------------------- #


def test_compute_dispatch_matches_individual():
    s_h, s_w, t_h, t_w, target_ids = _make_inputs("cpu", requires_grad=False)
    torch.testing.assert_close(
        compute_token_loss("ce", s_h, s_w, target_ids=target_ids, backend="chunked"),
        ce_loss(s_h, s_w, target_ids, backend="chunked"),
    )
    torch.testing.assert_close(
        compute_token_loss("kl", s_h, s_w, teacher_hidden=t_h, teacher_weight=t_w, backend="chunked"),
        kl_loss(s_h, s_w, t_h, t_w, "forward", backend="chunked"),
    )
    torch.testing.assert_close(
        compute_token_loss("tv", s_h, s_w, teacher_hidden=t_h, teacher_weight=t_w, backend="chunked"),
        tv_loss(s_h, s_w, t_h, t_w, backend="chunked"),
    )
    torch.testing.assert_close(
        compute_token_loss(
            "gac", s_h, s_w, teacher_hidden=t_h, teacher_weight=t_w, temperature=0.5, backend="chunked"
        ),
        gac_loss(s_h, s_w, t_h, t_w, 0.5, 1.0, backend="chunked"),
    )


def test_compute_dispatch_validation():
    s_h, s_w, t_h, t_w, _ = _make_inputs("cpu", requires_grad=False)
    with pytest.raises(ValueError):
        compute_token_loss("ce", s_h, s_w)  # missing target_ids
    with pytest.raises(ValueError):
        compute_token_loss("kl", s_h, s_w, target_ids=None)  # missing teacher
    with pytest.raises(ValueError):
        compute_token_loss("bogus", s_h, s_w, teacher_hidden=t_h)
    assert set(DRAFT_LOSS_TYPES) == {"ce", "kl", "tv", "gac"}


def test_empty_input_returns_empty():
    s_h = torch.zeros(0, H, requires_grad=True)
    s_w = torch.zeros(V, H, requires_grad=True)
    out = compute_token_loss("kl", s_h, s_w, teacher_hidden=torch.zeros(0, H), teacher_weight=s_w)
    assert out.shape == (0,)


def test_student_argmax_and_ce_matches_dense():
    s_h, s_w, _, _, target_ids = _make_inputs("cpu", requires_grad=False)
    correct, ce = student_argmax_and_ce(s_h, s_w, target_ids, chunk_size=8)
    logits = (s_h @ s_w.T).float()
    torch.testing.assert_close(ce, F.cross_entropy(logits, target_ids, reduction="none"))
    assert torch.equal(correct, logits.argmax(-1) == target_ids)


# --------------------------------------------------------------------------- #
# End-to-end multi-step TV loss (Bebop arXiv:2606.12370 Eq. 13)               #
# --------------------------------------------------------------------------- #


def _e2e_ref(tv, valid):
    """Independent Eq.13 reference over the contiguous valid prefix of each block:
    ``L = 1 - (1/gamma) * sum_{j<=gamma} prod_{i<=j} (1 - tv_i)``."""
    n, k = tv.shape
    losses, gammas = [], []
    for row in range(n):
        prod = tv.new_tensor(1.0)
        acc = tv.new_tensor(0.0)
        g = 0
        for col in range(k):
            if float(valid[row, col]) < 0.5:
                break  # verification accepts only the contiguous prefix
            prod = prod * (1.0 - tv[row, col])
            acc = acc + prod
            g += 1
        losses.append(1.0 - acc / max(g, 1))
        gammas.append(float(g))
    return torch.stack(losses), torch.tensor(gammas)


def test_e2e_tv_forward_matches_reference():
    torch.manual_seed(0)
    tv = torch.rand(5, 4)
    valid = torch.ones(5, 4)
    valid[1, 2:] = 0  # truncated mid-block
    valid[3, :] = 0  # empty block -> gamma 0
    valid[4, 1:] = 0  # single valid step
    e2e, gamma = e2e_multi_step_tv(tv, valid)
    ref_e, ref_g = _e2e_ref(tv, valid)
    torch.testing.assert_close(e2e, ref_e, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gamma, ref_g)


def test_e2e_tv_closed_form_two_steps():
    # L = 1 - (a1 + a1 a2) / 2 with a_i = 1 - tv_i.
    tv = torch.tensor([[0.2, 0.5]])
    a1, a2 = 0.8, 0.5
    e2e, gamma = e2e_multi_step_tv(tv, torch.ones(1, 2))
    expect = torch.tensor([1.0 - (a1 + a1 * a2) / 2])
    torch.testing.assert_close(e2e, expect, atol=1e-6, rtol=1e-5)
    assert float(gamma[0]) == 2.0


def test_e2e_tv_ignores_tv_at_invalid_steps():
    # A garbage TV value on an invalid (masked) step must not change the loss.
    tv = torch.tensor([[0.3, 0.7, 5.0]])  # step 3 invalid, value should be ignored
    valid = torch.tensor([[1.0, 1.0, 0.0]])
    e2e, gamma = e2e_multi_step_tv(tv, valid)
    ref, _ = _e2e_ref(tv, valid)
    torch.testing.assert_close(e2e, ref, atol=1e-6, rtol=1e-5)
    assert float(gamma[0]) == 2.0


def test_e2e_tv_weights_earlier_steps_more():
    # The same TV reduction on an earlier step lowers e2e loss more than on a
    # later step (it appears in more acceptance-product terms).
    base = torch.full((1, 3), 0.4)
    improve_early = base.clone()
    improve_early[0, 0] = 0.1
    improve_late = base.clone()
    improve_late[0, 2] = 0.1
    valid = torch.ones(1, 3)
    early, _ = e2e_multi_step_tv(improve_early, valid)
    late, _ = e2e_multi_step_tv(improve_late, valid)
    assert float(early) < float(late)


def test_e2e_tv_backward_matches_reference():
    torch.manual_seed(1)
    tv0 = torch.rand(6, 5)
    valid = torch.ones(6, 5)
    valid[2, 3:] = 0
    valid[5, :] = 0
    tv = tv0.clone().requires_grad_(True)
    tv_ref = tv0.clone().requires_grad_(True)
    grad_seed = torch.randn(6)
    e2e, _ = e2e_multi_step_tv(tv, valid)
    (e2e * grad_seed).sum().backward()
    ref, _ = _e2e_ref(tv_ref, valid)
    (ref * grad_seed).sum().backward()
    torch.testing.assert_close(tv.grad, tv_ref.grad, atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------- #
# Triton backend (GPU)                                                        #
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("loss_type", ["ce", "kl_forward", "kl_reverse", "tv"])
def test_triton_matches_reference_forward_backward(loss_type):
    device = "cuda"
    s_h, s_w, t_h, t_w, target_ids = _make_inputs(device, seed=7)

    if loss_type == "ce":
        ref = ce_reference(s_h, s_w, target_ids)
        test = ce_loss(s_h.detach().requires_grad_(True), s_w, target_ids, backend="triton")
    elif loss_type.startswith("kl"):
        direction = loss_type.split("_")[1]
        ref = kl_reference(s_h, s_w, t_h, t_w, direction)
    else:
        ref = tv_reference(s_h, s_w, t_h, t_w)

    # Recompute the test loss on cloned leaves so grads are independent.
    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    if loss_type == "ce":
        test = ce_loss(s_h2, s_w2, target_ids, backend="triton")
    elif loss_type.startswith("kl"):
        test = kl_loss(s_h2, s_w2, t_h, t_w, loss_type.split("_")[1], backend="triton")
    else:
        test = tv_loss(s_h2, s_w2, t_h, t_w, backend="triton")

    torch.testing.assert_close(test, ref, atol=1e-4, rtol=1e-3)

    g = torch.randn_like(ref)
    dh_ref, dw_ref = torch.autograd.grad((ref * g).sum(), (s_h, s_w))
    dh_t, dw_t = torch.autograd.grad((test * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh_t, dh_ref, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(dw_t, dw_ref, atol=1e-3, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("tau", [1.0, 0.3])
def test_gac_triton_matches_reference_forward_backward(tau):
    """The fused GAC triton kernel (MODE_GAC) matches ``gac_reference`` in both the
    forward loss ``1 - A_tau`` and the d_hidden / d_weight gradients, at the annealed
    student temperatures used at serving (tau=1 overlap start, tau=0.3 near-greedy)."""
    device = "cuda"
    s_h, s_w, t_h, t_w, _ = _make_inputs(device, seed=17)
    ref = gac_reference(s_h, s_w, t_h, t_w, tau, 1.0)

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    test = gac_loss(s_h2, s_w2, t_h, t_w, tau, 1.0, backend="triton")
    torch.testing.assert_close(test, ref, atol=1e-4, rtol=1e-3)

    g = torch.randn_like(ref)
    dh_ref, dw_ref = torch.autograd.grad((ref * g).sum(), (s_h, s_w))
    dh_t, dw_t = torch.autograd.grad((test * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh_t, dh_ref, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(dw_t, dw_ref, atol=1e-3, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("big_v", [9000, 32011])
def test_triton_large_vocab_tiling(big_v):
    """Vocab larger than BLOCK_V exercises the online (multi-tile) reductions."""
    device = "cuda"
    torch.manual_seed(11)
    m, h = 17, 32
    s_h = torch.randn(m, h, device=device, requires_grad=True)
    s_w = torch.randn(big_v, h, device=device) * 0.03
    t_h = torch.randn(m, h, device=device)
    t_w = torch.randn(big_v, h, device=device) * 0.03
    target_ids = torch.randint(0, big_v, (m,), device=device)

    def ce_ref():
        return ce_reference(s_h, s_w, target_ids)

    def ce_tri(x):
        return ce_loss(x, s_w, target_ids, backend="triton")

    def kl_ref():
        return kl_reference(s_h, s_w, t_h, t_w, "forward")

    def kl_tri(x):
        return kl_loss(x, s_w, t_h, t_w, "forward", backend="triton")

    def tv_ref():
        return tv_reference(s_h, s_w, t_h, t_w)

    def tv_tri(x):
        return tv_loss(x, s_w, t_h, t_w, backend="triton")

    for name, ref_fn, tri in (("ce", ce_ref, ce_tri), ("kl", kl_ref, kl_tri), ("tv", tv_ref, tv_tri)):
        ref = ref_fn()
        x = s_h.detach().clone().requires_grad_(True)
        out = tri(x)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-3, msg=f"{name} forward (V={big_v})")
        gh_ref = torch.autograd.grad(ref.sum(), s_h, retain_graph=True)[0]
        gh = torch.autograd.grad(out.sum(), x)[0]
        torch.testing.assert_close(gh, gh_ref, atol=1e-3, rtol=1e-2, msg=f"{name} backward (V={big_v})")


# --------------------------------------------------------------------------- #
# Fused loss + metrics (compute_token_loss_with_metrics)                       #
#                                                                             #
# The metrics (argmax-correct, hard-CE @ tau=1) must equal the old separate    #
# ``student_argmax_and_ce`` pass, and -- crucially -- adding the fused metrics  #
# must NOT change the loss value or its d_hidden / d_weight gradients.         #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("backend", ["torch", "chunked"])
@pytest.mark.parametrize("loss_type", ["ce", "kl", "tv"])
def test_with_metrics_cpu_matches_separate_calls(backend, loss_type):
    """Fused (loss, correct, ce) == the legacy two calls, with identical grads and
    non-differentiable metrics. Covers the CPU fallback path used by both drafters."""
    s_h, s_w, t_h, t_w, target_ids = _make_inputs("cpu", seed=21)
    kw = dict(target_ids=target_ids, teacher_hidden=t_h, teacher_weight=t_w, backend=backend, chunk_size=8)

    loss_ref = compute_token_loss(loss_type, s_h, s_w, **kw)
    correct_ref, ce_ref = student_argmax_and_ce(s_h, s_w, target_ids, chunk_size=8)
    g = torch.randn_like(loss_ref)
    dh_ref, dw_ref = torch.autograd.grad((loss_ref * g).sum(), (s_h, s_w))

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    kw2 = dict(kw, backend=backend)
    loss, correct, ce, tv = compute_token_loss_with_metrics(loss_type, s_h2, s_w2, **kw2)

    torch.testing.assert_close(loss, loss_ref)
    assert torch.equal(correct, correct_ref)
    torch.testing.assert_close(ce, ce_ref)
    # No TV requested -> tv is None; the loss/metrics are unchanged.
    assert tv is None
    # Metrics carry no gradient; the loss still backprops to the student tensors.
    assert correct.dtype == torch.bool and not correct.requires_grad and not ce.requires_grad
    dh, dw = torch.autograd.grad((loss * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh, dh_ref)
    torch.testing.assert_close(dw, dw_ref)


@pytest.mark.parametrize("backend", ["torch", "chunked"])
@pytest.mark.parametrize("loss_type", ["ce", "kl", "tv"])
def test_with_metrics_tv_cpu_matches_reference(backend, loss_type):
    """The rejection-sampling TV metric (``compute_tv=True``) equals the closed-form
    ``tv_reference`` for EVERY loss type on the CPU fallback -- including ``ce``, whose
    loss has no teacher term but whose acceptance metric still uses the teacher. The
    metric is grad-free and does not change the loss value or its gradients."""
    s_h, s_w, t_h, t_w, target_ids = _make_inputs("cpu", seed=41)
    tv_ref = tv_reference(s_h, s_w, t_h, t_w)

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    loss, correct, ce, tv = compute_token_loss_with_metrics(
        loss_type, s_h2, s_w2, target_ids=target_ids, teacher_hidden=t_h, teacher_weight=t_w,
        backend=backend, chunk_size=8, compute_tv=True,
    )
    assert tv is not None and not tv.requires_grad
    torch.testing.assert_close(tv, tv_ref, atol=1e-5, rtol=1e-4)
    # Loss unchanged vs. the plain dispatch, and still differentiable.
    loss_ref = compute_token_loss(
        loss_type, s_h, s_w, target_ids=target_ids, teacher_hidden=t_h, teacher_weight=t_w, backend=backend, chunk_size=8
    )
    torch.testing.assert_close(loss, loss_ref)
    loss.sum().backward()
    assert s_h2.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("loss_type", ["ce", "kl_forward", "kl_reverse", "tv"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_with_metrics_tv_triton_matches_reference(loss_type, temperature):
    """The fused triton kernel folds the per-token TV metric into its loss vocab sweep
    for every mode: it matches ``tv_reference`` (at the loss temperatures) and leaves the
    loss / gradients untouched. Covers CE (teacher only loaded for the metric), forward /
    reverse KL (teacher reused from the loss), and TV (reused from the loss value)."""
    device = "cuda"
    s_h, s_w, t_h, t_w, target_ids = _make_inputs(device, seed=43)
    tv_ref = tv_reference(s_h, s_w, t_h, t_w, temperature, 1.0)

    if loss_type == "ce":
        lt, direction, loss_ref = "ce", "forward", ce_reference(s_h, s_w, target_ids, temperature)
    elif loss_type.startswith("kl"):
        lt, direction = "kl", loss_type.split("_")[1]
        loss_ref = kl_reference(s_h, s_w, t_h, t_w, direction, temperature, 1.0)
    else:
        lt, direction, loss_ref = "tv", "forward", tv_reference(s_h, s_w, t_h, t_w, temperature, 1.0)
    g = torch.randn_like(loss_ref)
    dh_ref, dw_ref = torch.autograd.grad((loss_ref * g).sum(), (s_h, s_w))

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    loss, correct, ce, tv = compute_token_loss_with_metrics(
        lt, s_h2, s_w2, target_ids=target_ids, teacher_hidden=t_h, teacher_weight=t_w,
        temperature=temperature, kl_direction=direction, backend="triton", chunk_size=16, compute_tv=True,
    )
    assert tv is not None and not tv.requires_grad
    torch.testing.assert_close(tv, tv_ref, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(loss, loss_ref, atol=1e-4, rtol=1e-3)
    dh, dw = torch.autograd.grad((loss * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh, dh_ref, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(dw, dw_ref, atol=1e-3, rtol=1e-2)


def test_with_metrics_validation_and_empty():
    s_h, s_w, t_h, t_w, target_ids = _make_inputs("cpu", requires_grad=False)
    with pytest.raises(ValueError):
        compute_token_loss_with_metrics("ce", s_h, s_w, target_ids=None)  # metrics need targets
    with pytest.raises(ValueError):
        compute_token_loss_with_metrics("kl", s_h, s_w, target_ids=target_ids)  # missing teacher
    with pytest.raises(ValueError):
        compute_token_loss_with_metrics("bogus", s_h, s_w, target_ids=target_ids)
    # Empty supervised set returns aligned empty (loss, correct, ce, tv).
    empty_h = torch.zeros(0, H, requires_grad=True)
    loss, correct, ce, tv = compute_token_loss_with_metrics(
        "tv", empty_h, s_w, target_ids=torch.zeros(0, dtype=torch.long), teacher_hidden=torch.zeros(0, H), teacher_weight=s_w
    )
    assert loss.shape == (0,) and correct.shape == (0,) and ce.shape == (0,)
    assert correct.dtype == torch.bool
    assert tv is None
    # With compute_tv the empty TV is aligned-empty too.
    loss, correct, ce, tv = compute_token_loss_with_metrics(
        "tv", empty_h, s_w, target_ids=torch.zeros(0, dtype=torch.long), teacher_hidden=torch.zeros(0, H),
        teacher_weight=s_w, compute_tv=True,
    )
    assert tv is not None and tv.shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("loss_type", ["ce", "kl_forward", "kl_reverse", "tv"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_with_metrics_triton_fused(loss_type, temperature):
    """The fused triton kernel's loss/grad match the reference and its metrics match
    the dense argmax + F.cross_entropy(@tau=1), including a non-unit temperature
    (which exercises the raw-logit metric recovery z = s_logits * s_tau)."""
    device = "cuda"
    s_h, s_w, t_h, t_w, target_ids = _make_inputs(device, seed=23)

    if loss_type == "ce":
        lt, direction = "ce", "forward"
        loss_ref = ce_reference(s_h, s_w, target_ids, temperature)
    elif loss_type.startswith("kl"):
        lt, direction = "kl", loss_type.split("_")[1]
        loss_ref = kl_reference(s_h, s_w, t_h, t_w, direction, temperature, 1.0)
    else:
        lt, direction = "tv", "forward"
        loss_ref = tv_reference(s_h, s_w, t_h, t_w, temperature, 1.0)

    dense = (s_h @ s_w.T).float()
    ce_ref = F.cross_entropy(dense, target_ids, reduction="none")
    correct_ref = dense.argmax(-1) == target_ids
    g = torch.randn_like(loss_ref)
    dh_ref, dw_ref = torch.autograd.grad((loss_ref * g).sum(), (s_h, s_w))

    s_h2 = s_h.detach().clone().requires_grad_(True)
    s_w2 = s_w.detach().clone().requires_grad_(True)
    kw = dict(target_ids=target_ids, temperature=temperature, backend="triton", chunk_size=16)
    if lt != "ce":
        kw.update(teacher_hidden=t_h, teacher_weight=t_w, kl_direction=direction)
    loss, correct, ce, tv = compute_token_loss_with_metrics(lt, s_h2, s_w2, **kw)

    torch.testing.assert_close(loss, loss_ref, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(ce, ce_ref, atol=1e-4, rtol=1e-3)
    assert torch.equal(correct, correct_ref)
    assert not correct.requires_grad and not ce.requires_grad
    # No TV requested here -> None; adding metrics must not change loss/grad.
    assert tv is None
    dh, dw = torch.autograd.grad((loss * g).sum(), (s_h2, s_w2))
    torch.testing.assert_close(dh, dh_ref, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(dw, dw_ref, atol=1e-3, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("big_v", [9000, 32011])
def test_with_metrics_triton_large_vocab(big_v):
    """Vocab > BLOCK_V exercises the fused metric reductions across multiple tiles."""
    device = "cuda"
    torch.manual_seed(29)
    m, h = 19, 32
    s_h = torch.randn(m, h, device=device, requires_grad=True)
    s_w = torch.randn(big_v, h, device=device) * 0.03
    t_h = torch.randn(m, h, device=device)
    t_w = torch.randn(big_v, h, device=device) * 0.03
    target_ids = torch.randint(0, big_v, (m,), device=device)

    dense = (s_h @ s_w.T).float()
    ce_ref = F.cross_entropy(dense, target_ids, reduction="none")
    correct_ref = dense.argmax(-1) == target_ids

    loss, correct, ce, tv = compute_token_loss_with_metrics(
        "tv", s_h, s_w, target_ids=target_ids, teacher_hidden=t_h, teacher_weight=t_w, backend="triton", chunk_size=16
    )
    torch.testing.assert_close(loss, tv_reference(s_h, s_w, t_h, t_w), atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(ce, ce_ref, atol=1e-4, rtol=1e-3)
    assert torch.equal(correct, correct_ref)
    assert tv is None  # compute_tv not requested


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
def test_with_metrics_triton_teacher_no_grad():
    """Fused path: teacher tensors stay grad-free; only the student loss backprops."""
    device = "cuda"
    s_h, s_w, t_h, t_w, target_ids = _make_inputs(device, seed=31)
    t_h = t_h.clone().requires_grad_(True)
    t_w = t_w.clone().requires_grad_(True)
    loss, correct, ce, tv = compute_token_loss_with_metrics(
        "kl", s_h, s_w, target_ids=target_ids, teacher_hidden=t_h, teacher_weight=t_w, backend="triton", compute_tv=True
    )
    loss.sum().backward()
    assert t_h.grad is None and t_w.grad is None
    assert s_h.grad is not None
    assert tv is not None and not tv.requires_grad


@pytest.mark.parametrize("loss_type", ["ce", "kl", "tv", "e2e_tv", "gac", "e2e_gac"])
def test_drafter_helpers_route_through_fused_metrics(loss_type):
    """Both drafter ``_compute_token_loss`` helpers (MTP + DFlash) return the fused
    (loss, correct, ce, tv). ``e2e_tv`` maps to per-token ``tv`` and ``e2e_gac`` to
    per-token ``gac`` internally, so they must match those per-token losses; the metrics
    always match ``student_argmax_and_ce`` and the returned per-token TV metric is the
    standard d_TV (grad-free) for every loss type."""
    from verl.models.transformers.dflash.online import _compute_token_loss as dflash_ctl
    from verl.models.transformers.mtp.online import _compute_token_loss as mtp_ctl

    torch.manual_seed(33)
    m_loc = 12
    kept_hidden = torch.randn(m_loc, H)
    s_w = torch.randn(V, H) * 0.05
    kept_targets = torch.randint(0, V, (m_loc,))
    kept_label_indices = torch.randint(1, 60, (m_loc,))
    target_final_hidden = torch.randn(80, H)

    per_token_type = {"e2e_tv": "tv", "e2e_gac": "gac"}.get(loss_type, loss_type)
    teacher_idx = (kept_label_indices - 1).clamp(min=0)
    th = target_final_hidden.index_select(0, teacher_idx)
    if per_token_type == "ce":
        ref_loss_fn = lambda x: ce_loss(x, s_w, kept_targets, chunk_size=8, backend="chunked")
    elif per_token_type == "kl":
        ref_loss_fn = lambda x: kl_loss(x, s_w, th, s_w, "forward", chunk_size=8, backend="chunked")
    elif per_token_type == "gac":
        ref_loss_fn = lambda x: gac_loss(x, s_w, th, s_w, 1.0, 1.0, chunk_size=8, backend="chunked")
    else:
        ref_loss_fn = lambda x: tv_loss(x, s_w, th, s_w, chunk_size=8, backend="chunked")

    for ctl in (mtp_ctl, dflash_ctl):
        x = kept_hidden.detach().clone().requires_grad_(True)
        loss, correct, ce, tv = ctl(
            loss_type=loss_type,
            kept_hidden=x,
            kept_targets=kept_targets,
            kept_label_indices=kept_label_indices,
            logits_fn=lambda h: h @ s_w.T,
            lm_head_weight=s_w,
            target_final_hidden=target_final_hidden,
            kl_direction="forward",
            loss_temperature=1.0,
            loss_teacher_temperature=1.0,
            loss_backend="chunked",
            loss_chunk_size=8,
        )
        ref_loss = ref_loss_fn(kept_hidden)
        c_ref, ce_ref = student_argmax_and_ce(kept_hidden, s_w, kept_targets, 8)
        torch.testing.assert_close(loss, ref_loss)
        assert torch.equal(correct, c_ref)
        torch.testing.assert_close(ce, ce_ref)
        # A teacher (target_final_hidden) is available, so the per-token TV distance is
        # emitted for EVERY loss type (ce / kl / tv / e2e_tv) and is grad-free. For tv /
        # e2e_tv it equals the loss; for all types it matches the TV reference.
        assert tv is not None and not tv.requires_grad
        tv_ref = tv_loss(kept_hidden, s_w, th, s_w, chunk_size=8, backend="chunked").detach()
        torch.testing.assert_close(tv, tv_ref, atol=1e-5, rtol=1e-4)
        # Gradient still flows to the student hidden through the fused loss.
        loss.sum().backward()
        assert x.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 path is GPU-only")
@pytest.mark.parametrize("backend", ["chunked", "triton"])
def test_bf16_hidden_matches_reference(backend):
    """Real draft hidden states are bf16; chunked/triton must match the fp32 reference."""
    device = "cuda"
    torch.manual_seed(13)
    s_h32 = torch.randn(M, H, device=device)
    s_w = torch.randn(V, H, device=device) * 0.05
    t_h = torch.randn(M, H, device=device)
    t_w = torch.randn(V, H, device=device) * 0.05
    s_h_bf = s_h32.to(torch.bfloat16).requires_grad_(True)
    ref = kl_reference(s_h_bf, s_w, t_h, t_w, "forward")
    out = kl_loss(s_h_bf.detach().clone().requires_grad_(True), s_w, t_h, t_w, "forward", backend=backend)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
