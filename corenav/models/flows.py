"""Conditional normalizing flows for the residual mechanisms g^iota_theta (Eq. flow).

Each observable type has one flow, shared across satellites:

    r = g(e, u),   u ~ N(0, 1),   g strictly increasing in u for every context e.

The exogenous noise U^{iota,s}_k is a scalar, so coupling layers (which split a
vector into two halves) do not apply. g is instead a composition of
conditional element-wise bijections, each conditioned on the context by an MLP:
an affine layer (location and log-scale) followed by K monotone
rational-quadratic spline layers (Durkan et al., NeurIPS 2019) on [-B, B] with
identity tails, so g is invertible in closed form in both directions.

Direction convention (matches the paper):
  to_noise(r, e)  = g^{-1}(e, r)  -> u       (abduction, Eq. abduction)
  from_noise(u, e) = g(e, u)      -> r       (prediction, Eq. prediction)
  log_prob(r, e)  = log phi(u) + log |du/dr| (training, Eq. mle)

Context e = [elevation / 90 deg, sin az, cos az, environment one-hot,
             (C/N0 - 45) / 5 dB-Hz (TDCP flow only), L lagged residuals
             (standardized), L lag-present masks].
C/N0 enters the TDCP flow because on a moving receiver the carrier-tracking
noise grows by more than an order of magnitude from 45 to 35 dB-Hz (development log,
cleanDynamic flows); elevation alone does not describe it.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOG_2PI = math.log(2 * math.pi)


# ---------------------------------------------------------------------------
# Rational-quadratic spline (Durkan et al. 2019), element-wise, identity tails.
# ---------------------------------------------------------------------------
def _rqs(x, w, h, d, B, inverse, min_w=1e-3, min_h=1e-3, min_d=1e-3):
    """Monotone RQ spline on [-B, B]; identity outside. Returns (y, log|dy/dx|).

    w, h: unnormalized bin widths/heights (..., K); d: unnormalized interior
    derivatives (..., K-1). The boundary derivatives are 1 so the tails join
    smoothly.
    """
    K = w.shape[-1]
    inside = (x > -B) & (x < B)
    y = x.clone()
    logdet = torch.zeros_like(x)
    if not inside.any():
        return y, logdet
    x_in = x[inside]
    w, h, d = w[inside], h[inside], d[inside]

    w = min_w + (1 - min_w * K) * F.softmax(w, dim=-1)
    h = min_h + (1 - min_h * K) * F.softmax(h, dim=-1)
    cw = F.pad(torch.cumsum(w, -1), (1, 0)) * 2 * B - B
    ch = F.pad(torch.cumsum(h, -1), (1, 0)) * 2 * B - B
    cw[..., -1] = B
    ch[..., -1] = B
    w = cw[..., 1:] - cw[..., :-1]
    h = ch[..., 1:] - ch[..., :-1]
    d = min_d + F.softplus(d)
    one = torch.ones_like(d[..., :1])
    d = torch.cat([one, d, one], dim=-1)          # (..., K+1)

    knots = ch if inverse else cw
    idx = torch.searchsorted(knots[..., 1:-1].contiguous(), x_in[..., None]).squeeze(-1)
    idx = idx.clamp(0, K - 1)[..., None]
    xk = cw.gather(-1, idx).squeeze(-1)
    yk = ch.gather(-1, idx).squeeze(-1)
    wk = w.gather(-1, idx).squeeze(-1)
    hk = h.gather(-1, idx).squeeze(-1)
    dk = d.gather(-1, idx).squeeze(-1)
    dk1 = d.gather(-1, idx + 1).squeeze(-1)
    s = hk / wk

    if not inverse:
        xi = (x_in - xk) / wk
        num = hk * (s * xi**2 + dk * xi * (1 - xi))
        den = s + (dk1 + dk - 2 * s) * xi * (1 - xi)
        out = yk + num / den
        dnum = s**2 * (dk1 * xi**2 + 2 * s * xi * (1 - xi) + dk * (1 - xi) ** 2)
        ld = torch.log(dnum) - 2 * torch.log(den)
    else:
        dy = x_in - yk
        a = hk * (s - dk) + dy * (dk1 + dk - 2 * s)
        b = hk * dk - dy * (dk1 + dk - 2 * s)
        c = -s * dy
        disc = (b**2 - 4 * a * c).clamp_min(0)
        xi = (2 * c) / (-b - torch.sqrt(disc))
        out = xi * wk + xk
        den = s + (dk1 + dk - 2 * s) * xi * (1 - xi)
        dnum = s**2 * (dk1 * xi**2 + 2 * s * xi * (1 - xi) + dk * (1 - xi) ** 2)
        ld = -(torch.log(dnum) - 2 * torch.log(den))
    y[inside] = out
    logdet[inside] = ld
    return y, logdet


def _mlp(n_in, n_out, hidden, depth=2):
    layers, n = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(n, hidden), nn.SiLU()]
        n = hidden
    last = nn.Linear(n, n_out)
    nn.init.zeros_(last.weight)                   # start at the identity map
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class ConditionalFlow1D(nn.Module):
    """r -> u normalizing direction: standardize, conditional affine, K splines."""

    def __init__(self, ctx_dim, n_splines=3, bins=8, hidden=64, tail_bound=5.0,
                 r_mean=0.0, r_std=1.0):
        super().__init__()
        self.ctx_dim, self.bins, self.B = ctx_dim, bins, tail_bound
        self.register_buffer("r_mean", torch.tensor(float(r_mean)))
        self.register_buffer("r_std", torch.tensor(float(r_std)))
        self.affine = _mlp(ctx_dim, 2, hidden)
        self.splines = nn.ModuleList(_mlp(ctx_dim, 3 * bins - 1, hidden) for _ in range(n_splines))

    def _spline_params(self, net, ctx):
        p = net(ctx)
        K = self.bins
        return p[..., :K], p[..., K:2 * K], p[..., 2 * K:]

    def to_noise(self, r, ctx):
        """u = g^{-1}(e, r) and log|du/dr|."""
        z = (r - self.r_mean) / self.r_std
        ld = torch.full_like(z, -torch.log(self.r_std).item())
        loc, log_s = self.affine(ctx).unbind(-1)
        z = (z - loc) * torch.exp(-log_s)
        ld = ld - log_s
        for net in self.splines:
            w, h, d = self._spline_params(net, ctx)
            z, l = _rqs(z, w, h, d, self.B, inverse=False)
            ld = ld + l
        return z, ld

    def from_noise(self, u, ctx):
        """r = g(e, u)."""
        z = u
        for net in reversed(self.splines):
            w, h, d = self._spline_params(net, ctx)
            z, _ = _rqs(z, w, h, d, self.B, inverse=True)
        loc, log_s = self.affine(ctx).unbind(-1)
        z = z * torch.exp(log_s) + loc
        return z * self.r_std + self.r_mean

    def log_prob(self, r, ctx):
        u, ld = self.to_noise(r, ctx)
        return -0.5 * (u**2 + LOG_2PI) + ld

    @torch.no_grad()
    def moments(self, ctx, n=512, generator=None):
        """Mean and variance of r given each context, by sampling (for R_k)."""
        u = torch.randn((n,) + ctx.shape[:-1], generator=generator, device=ctx.device)
        r = self.from_noise(u, ctx.expand((n,) + ctx.shape))
        return r.mean(0), r.var(0)


# ---------------------------------------------------------------------------
# Context features
# ---------------------------------------------------------------------------
N_ENV = 2   # 0: static rooftop antenna, 1: vehicle (TEXBAT dynamic)
CN0_REF, CN0_SCALE = 45.0, 5.0


def context_arrays(el, az, env, lags, masks, r_mean, r_std, cn0=None):
    """Context matrix from arrays: el, az (rad), env (int), lags/masks (n, L),
    cn0 (dB-Hz) for flows trained with the C/N0 feature."""
    el = np.asarray(el, float)
    az = np.asarray(az, float)
    env = np.eye(N_ENV)[np.asarray(env).astype(int)]
    parts = [(el / (np.pi / 2))[:, None], np.sin(az)[:, None], np.cos(az)[:, None], env]
    if cn0 is not None:
        parts.append(((np.asarray(cn0, float) - CN0_REF) / CN0_SCALE)[:, None])
    if lags is not None and lags.shape[1]:
        parts += [masks * (lags - r_mean) / r_std, masks]
    return np.concatenate(parts, 1).astype(np.float32)


def context(df, col, L, r_mean, r_std, cn0=False):
    """Context matrix for residual column `col` (lags from residuals.add_lags)."""
    lags = masks = None
    if L:
        lags = np.stack([df[f"{col}_lag{j}"].to_numpy() for j in range(1, L + 1)], 1)
        masks = np.stack([df[f"{col}_m{j}"].to_numpy() for j in range(1, L + 1)], 1)
    return context_arrays(df.el.to_numpy(), df.az.to_numpy(), df.env.to_numpy(),
                          lags, masks, r_mean, r_std, df.r_cn0.to_numpy() if cn0 else None)


# Dense grid in u weighted by the normal density: the spline flows are only
# piecewise smooth, where Gauss-Hermite quadrature was off by 10-30% in the
# variance; this grid agrees with 4e5-sample Monte Carlo to ~1% (2026-12-09).
_U = np.linspace(-9.0, 9.0, 1201)
_W = np.exp(-0.5 * _U**2)
_W = _W / _W.sum()


@torch.no_grad()
def cond_moments(flow, ctx):
    """Mean and variance of r = g(e, u), u ~ N(0, 1), for each context row."""
    ctx = torch.as_tensor(ctx, dtype=torch.float32)
    n = ctx.shape[0]
    u = torch.tensor(_U, dtype=torch.float32)[:, None].expand(-1, n)
    r = flow.from_noise(u.reshape(-1), ctx.repeat(len(_U), 1)).reshape(len(_U), n).double()
    w = torch.tensor(_W)[:, None]
    mu = (w * r).sum(0)
    var = (w * (r - mu) ** 2).sum(0)
    return mu.numpy(), var.numpy()


def load(path):
    """A trained flow saved by scripts/train_flows.py."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    a = d["arch"]
    cn0 = d.get("cn0_ctx", False)
    f = ConditionalFlow1D(ctx_dim(d["L"], cn0), a["n_splines"], a["bins"], a["hidden"], a["tail_bound"])
    f.load_state_dict(d["state"])
    f.eval()
    f.L, f.cn0_ctx = d["L"], cn0
    return f


def ctx_dim(L, cn0=False):
    return 3 + N_ENV + int(cn0) + 2 * L
