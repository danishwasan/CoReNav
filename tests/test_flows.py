"""Tests for the conditional flows g_theta and the residual pipeline."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from corenav.models import flows, residuals


def _random_flow(ctx_dim=4, seed=0):
    torch.manual_seed(seed)
    f = flows.ConditionalFlow1D(ctx_dim, n_splines=2, bins=6, hidden=16, tail_bound=3.0,
                                r_mean=0.5, r_std=2.0)
    with torch.no_grad():                         # move away from the identity init
        for p in f.parameters():
            p.add_(0.5 * torch.randn_like(p))
    return f.double()


def test_flow_is_a_bijection_in_u():
    f = _random_flow()
    ctx = torch.randn(2000, 4, dtype=torch.float64)
    u = 2.5 * torch.randn(2000, dtype=torch.float64)       # includes the tails
    r = f.from_noise(u, ctx)
    u2, _ = f.to_noise(r, ctx)
    assert torch.allclose(u, u2, atol=1e-7)


def test_log_det_matches_autograd():
    f = _random_flow()
    ctx = torch.randn(500, 4, dtype=torch.float64)
    r = (4 * torch.randn(500, dtype=torch.float64)).requires_grad_()
    u, ld = f.to_noise(r, ctx)
    (du,) = torch.autograd.grad(u.sum(), r)
    assert torch.all(du > 0)                               # g increasing in u
    assert torch.allclose(ld, torch.log(du), atol=1e-8)


def test_density_integrates_to_one():
    f = _random_flow()
    ctx = torch.randn(1, 4, dtype=torch.float64).expand(200001, 4)
    with torch.no_grad():
        # Grid in r that covers u in [-9, 9] densely wherever the mass is.
        r = f.from_noise(torch.linspace(-9, 9, 200001, dtype=torch.float64), ctx)
        p = torch.exp(f.log_prob(r, ctx))
    assert abs(torch.trapezoid(p, r).item() - 1.0) < 1e-4


def test_training_recovers_a_heteroscedastic_ar1_mechanism():
    """Fit r_k = a r_{k-1} + s(el) * t3 noise; the PIT of held-out data is uniform."""
    rng = np.random.default_rng(0)
    rows = []
    for arc in range(60):
        el = rng.uniform(0.2, 1.5)
        r = 0.0
        for k in range(100):
            r = 0.8 * r + (0.3 + 1.0 / np.sin(el)) * 0.3 * rng.standard_t(3)
            rows.append((arc, k * 0.1, el, 0.0, 0, r))
    df = pd.DataFrame(rows, columns=["arc", "t", "el", "az", "env", "r_x"])
    df["prn"] = df.arc
    df = residuals.add_lags(df, "r_x", 1)
    tr, te = df[df.arc < 45], df[df.arc >= 45]
    m, s = tr.r_x.mean(), tr.r_x.std()
    f = flows.ConditionalFlow1D(flows.ctx_dim(1), n_splines=2, bins=8, hidden=32,
                                r_mean=m, r_std=s)
    x = torch.tensor(tr.r_x.to_numpy(), dtype=torch.float32)
    c = torch.tensor(flows.context(tr, "r_x", 1, m, s))
    opt = torch.optim.Adam(f.parameters(), lr=3e-3)
    torch.manual_seed(0)
    for it in range(1500):
        i = torch.randint(0, len(x), (512,))
        loss = -f.log_prob(x[i], c[i]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        u, _ = f.to_noise(torch.tensor(te.r_x.to_numpy(), dtype=torch.float32),
                          torch.tensor(flows.context(te, "r_x", 1, m, s)))
    u = u.numpy()
    # Standard normal: mean, scale and shape (PIT uniformity, loose: n = 1500, fitted model).
    assert abs(u.mean()) < 0.15 and abs(u.std() - 1) < 0.15
    assert stats.kstest(stats.norm.cdf(u), "uniform").statistic < 0.06


def test_lags_stay_inside_arcs_and_stop_at_gaps():
    df = pd.DataFrame({"arc": [1, 1, 1, 1, 2, 2], "prn": [1] * 6,
                       "t": [0.0, 0.1, 0.2, 0.5, 0.6, 0.7],
                       "r_x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    out = residuals.add_lags(df, "r_x", 2).sort_values("r_x")
    assert out.r_x_m1.tolist() == [0, 1, 1, 0, 0, 1]
    assert out.r_x_m2.tolist() == [0, 0, 1, 0, 0, 0]
    assert out.r_x_lag1.tolist() == [0, 1, 2, 0, 0, 5]
    assert out.r_x_lag2.tolist() == [0, 0, 1, 0, 0, 0]


def test_tdcp_removes_ambiguity_and_clock_and_respects_arcs():
    rng = np.random.default_rng(1)
    rows = []
    clock = np.cumsum(rng.normal(0, 3, 50)) + 1e7      # large, wandering phase clock
    for prn in range(1, 6):
        amb, el = rng.normal(0, 1e3), rng.uniform(0.3, 1.5)
        for k in range(50):
            arc = prn * 10000 + (k >= 25)                  # a cycle slip at k = 25
            rows.append((k * 0.1, prn, arc, el,
                         amb + 0.19 * (k >= 25) + clock[k] + 1e-3 * prn * k))
    df = pd.DataFrame(rows, columns=["t", "prn", "arc", "el", "phi_raw"])
    out = residuals.tdcp_residuals(df).sort_values(["prn", "t"])
    first = out.groupby("arc").head(1)
    assert first.r_tdcp.isna().all()                       # no difference across a slip
    rest = out.drop(first.index)
    # Ambiguity, slip and clock cancel; what remains is each satellite's own
    # range rate (1e-3*prn m per epoch) minus its weighted epoch mean: a constant.
    assert rest.r_tdcp.notna().all()
    assert rest.groupby("prn").r_tdcp.std().max() < 1e-9
    assert np.max(np.abs(rest.r_tdcp)) < 5e-3


def test_grid_moments_match_sampling():
    f = _random_flow().float()
    ctx = torch.randn(5, 4)
    mu, var = flows.cond_moments(f, ctx)
    torch.manual_seed(1)
    u = torch.randn(400000, 1).expand(-1, 5)
    with torch.no_grad():
        r = f.from_noise(u.reshape(-1), ctx.repeat(400000, 1)).reshape(400000, 5).double()
    assert np.allclose(mu, r.mean(0).numpy(), rtol=0.01, atol=0.01 * np.sqrt(var).max())
    assert np.allclose(var, r.var(0).numpy(), rtol=0.03)


def test_flow_noise_history_resets_on_slip_and_gap():
    from collections import namedtuple
    from corenav.nav.flow_noise import FlowNoise
    fn = FlowNoise.__new__(FlowNoise)
    fn.L, fn.max_gap, fn.hist, fn.last_t, fn.prev_phi = {"rho": 3, "rhodot": 3, "tdcp": 3}, 0.15, {}, {}, {}
    for k, t in enumerate([0.0, 0.1, 0.2, 0.3]):
        fn._push("rho", 7, t, float(k))
    lags, m = fn._lags("rho", 7, 0.4)
    assert lags.tolist() == [3.0, 2.0, 1.0] and m.tolist() == [1, 1, 1]
    assert fn._lags("rho", 7, 0.7)[1].sum() == 0          # gap: no context
    Row = namedtuple("Row", "prn lli")
    fn.flows = {}
    fn.prepare(0.4, [Row(7, 1)], {})                       # slip: history dropped
    assert ("rho", 7) not in fn.hist
