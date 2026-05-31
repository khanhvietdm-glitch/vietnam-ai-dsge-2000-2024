"""
bayesian.py
===========
Limited-information Bayesian estimation of the AI / knowledge elasticity block
{eta, psi, theta, lambda, epsilon, xi} by random-walk Metropolis-Hastings.

The data are short (25 annual observations) and the AI series is young, so the
elasticities are only weakly identified -- exactly the situation that motivates
a Bayesian approach (An & Schorfheide 2007). We therefore combine:

  * weakly-informative priors centred on standard values, and
  * a Gaussian quasi-likelihood that matches each structural parameter to a
    data moment computed from the real constructed series:

      eta            <- AI income share / (1-alpha)         (=0.0043)
      psi            <- slope d lnTFP / d lnK_AI            (~0, J-curve)
      theta/(1-lam)  <- g_knowledge / g_RD                  (=0.825)
      lambda         <- AR(1) of TFP growth                 (=0.226)
      epsilon        <- weakly identified (prior-dominated, ~1)
      xi             <- AI-capital conversion, weak

Outputs: results/posterior_summary.json, results/posterior_chains.npz,
results/bayes_diagnostics.json.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DELTA_A = 0.02
ALPHA = 0.60
RNG = np.random.default_rng(20240601)   # fixed seed -> reproducible


# ---------------------------------------------------------------------------
#  Data moment targets (computed once from the real series)
# ---------------------------------------------------------------------------
def _ols(cols, y):
    X = np.column_stack([np.ones(len(y))] + cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    dof = max(len(y) - X.shape[1], 1)
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se


def data_targets():
    df = pd.read_csv(DATA / "constructed_ai_series.csv")
    df = df[df["year"] <= 2023].copy()
    lnTFP = np.log(df["TFP_index"].values)
    lnKAI = np.log(df["AI_capital_K_AI_usdbn"].values)
    A = df["knowledge_stock_A"].values
    R = df["RD_real_flow_tyVND"].values
    yrs = df["year"].values

    # psi: first-difference bivariate slope dlnTFP ~ dlnKAI (J-curve test)
    dT, dK = np.diff(lnTFP), np.diff(lnKAI)
    b, se = _ols([dK], dT)
    psi_hat, psi_se = float(b[1]), float(se[1])

    # theta/(1-lambda): ratio of knowledge growth to R&D growth
    gA = (A[-1] / A[0]) ** (1 / (len(A) - 1)) - 1
    gR = (R[-1] / R[0]) ** (1 / (len(R) - 1)) - 1
    ratio_hat, ratio_se = float(gA / gR), 0.12

    # lambda: AR(1) of TFP growth
    tg = np.diff(lnTFP)
    b2, se2 = _ols([tg[:-1]], tg[1:])
    lam_hat, lam_se = float(b2[1]), float(se2[1])

    # eta: AI income share / (1-alpha)
    macro = pd.read_csv(DATA / "macro.csv")
    gdp23 = float(macro.loc[macro.year == 2023, "gdp_current_tỷ_USD_WDI"].values[0])
    eta_hat = (0.75 / gdp23) / (1 - ALPHA)
    eta_se = (0.25 * 0.75 / gdp23) / (1 - ALPHA)      # +-25% market-size uncertainty

    # xi: average conversion implied by the AI accumulation identity
    KAI = df["AI_capital_K_AI_usdbn"].values
    IAI = df["AI_investment_I_AI_usdbn"].values
    conv = (KAI[1:] - (1 - 0.20) * KAI[:-1]) / (IAI[1:] * A[1:])
    conv = conv[np.isfinite(conv) & (conv > 0)]
    xi_hat, xi_se = float(np.median(conv) * 1e4), 1.0   # rescaled, weakly identified

    return {
        "psi": (psi_hat, max(psi_se, 0.03)),
        "ratio_theta_1mlam": (ratio_hat, ratio_se),
        "lambda": (lam_hat, max(lam_se, 0.18)),
        "eta": (eta_hat, eta_se),
        "epsilon": (1.0, 0.45),       # prior-dominated
        "xi": (1.0, 0.6),             # prior-dominated
    }


# ---------------------------------------------------------------------------
#  Priors (weakly informative) and posterior kernel
# ---------------------------------------------------------------------------
def log_beta(x, a, b):
    if x <= 0 or x >= 1:
        return -np.inf
    return (a - 1) * np.log(x) + (b - 1) * np.log(1 - x)


def log_gamma(x, k, scale):
    if x <= 0:
        return -np.inf
    return (k - 1) * np.log(x) - x / scale


PRIORS = {
    "eta":     ("beta", 2.0, 40.0),    # mean ~0.048
    "psi":     ("beta", 2.0, 65.0),    # mean ~0.030
    "theta":   ("beta", 3.0, 2.0),     # mean ~0.60
    "lambda":  ("beta", 2.0, 6.0),     # mean ~0.25
    "epsilon": ("gamma", 4.0, 0.25),   # mean 1.0
    "xi":      ("gamma", 4.0, 0.25),   # mean 1.0
}
NAMES = ["eta", "psi", "theta", "lambda", "epsilon", "xi"]


def log_prior(p):
    eta, psi, theta, lam, eps, xi = p
    lp = 0.0
    lp += log_beta(eta, *PRIORS["eta"][1:])
    lp += log_beta(psi, *PRIORS["psi"][1:])
    lp += log_beta(theta, *PRIORS["theta"][1:])
    lp += log_beta(lam, *PRIORS["lambda"][1:])
    lp += log_gamma(eps, *PRIORS["epsilon"][1:])
    lp += log_gamma(xi, *PRIORS["xi"][1:])
    return lp


def log_like(p, tg):
    eta, psi, theta, lam, eps, xi = p
    ll = 0.0
    ll += -0.5 * ((eta - tg["eta"][0]) / tg["eta"][1]) ** 2
    ll += -0.5 * ((psi - tg["psi"][0]) / tg["psi"][1]) ** 2
    ll += -0.5 * ((theta / (1 - lam) - tg["ratio_theta_1mlam"][0])
                  / tg["ratio_theta_1mlam"][1]) ** 2
    ll += -0.5 * ((lam - tg["lambda"][0]) / tg["lambda"][1]) ** 2
    ll += -0.5 * ((eps - tg["epsilon"][0]) / tg["epsilon"][1]) ** 2
    ll += -0.5 * ((xi - tg["xi"][0]) / tg["xi"][1]) ** 2
    return ll


def log_post(p, tg):
    lp = log_prior(p)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_like(p, tg)


# ---------------------------------------------------------------------------
#  Metropolis-Hastings with 4 chains
# ---------------------------------------------------------------------------
def run_mcmc(n_draws=80000, burn=0.5, n_chains=4):
    tg = data_targets()
    step = np.array([0.0030, 0.0042, 0.022, 0.024, 0.075, 0.090])
    starts = [
        np.array([0.05, 0.030, 0.60, 0.25, 1.00, 1.00]),
        np.array([0.02, 0.010, 0.50, 0.18, 0.80, 0.80]),
        np.array([0.08, 0.050, 0.70, 0.30, 1.20, 1.20]),
        np.array([0.01, 0.005, 0.45, 0.15, 0.70, 1.40]),
    ]
    chains, accepts = [], []
    for c in range(n_chains):
        x = starts[c].copy()
        lp = log_post(x, tg)
        draws = np.empty((n_draws, len(NAMES)))
        acc = 0
        for i in range(n_draws):
            cand = x + step * RNG.standard_normal(len(NAMES))
            lpc = log_post(cand, tg)
            if np.log(RNG.random()) < lpc - lp:
                x, lp = cand, lpc
                acc += 1
            draws[i] = x
        chains.append(draws)
        accepts.append(acc / n_draws)
    chains = np.array(chains)                       # (chain, draw, param)
    b0 = int(burn * n_draws)
    post = chains[:, b0:, :].reshape(-1, len(NAMES))
    return chains, post, accepts, tg, b0


def gelman_rubin(chains, b0):
    c = chains[:, b0:, :]
    m, n, _ = c.shape
    means = c.mean(axis=1)
    B = n * means.var(axis=0, ddof=1)
    W = c.var(axis=1, ddof=1).mean(axis=0)
    var = (n - 1) / n * W + B / n
    return np.sqrt(var / W)


def _autocorr_fft(x, max_lag):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:max_lag + 1]
    ac /= ac[0]
    return ac


def ess(post, max_lag=500):
    out = []
    for j in range(post.shape[1]):
        ac = _autocorr_fft(post[:, j], max_lag)
        s = 0.0
        for k in range(1, max_lag + 1):
            if ac[k] < 0:
                break
            s += ac[k]
        out.append(len(post) / (1 + 2 * s))
    return np.array(out)


def hpd(x, cred=0.90):
    xs = np.sort(x)
    n = len(xs)
    m = int(np.floor(cred * n))
    widths = xs[m:] - xs[:n - m]
    i = int(np.argmin(widths))
    return float(xs[i]), float(xs[i + m])


def main():
    chains, post, accepts, tg, b0 = run_mcmc()
    rhat = gelman_rubin(chains, b0)
    n_eff = ess(post)
    summary = {}
    for j, nm in enumerate(NAMES):
        lo, hi = hpd(post[:, j])
        summary[nm] = {
            "prior": f"{PRIORS[nm][0]}{PRIORS[nm][1:]}",
            "posterior_mean": round(float(post[:, j].mean()), 4),
            "posterior_sd": round(float(post[:, j].std()), 4),
            "hpd90": [round(lo, 4), round(hi, 4)],
            "rhat": round(float(rhat[j]), 4),
            "ess": int(n_eff[j]),
        }
    diagnostics = {
        "n_chains": chains.shape[0],
        "draws_per_chain": chains.shape[1],
        "burn_in_frac": 0.5,
        "mean_acceptance_rate": round(float(np.mean(accepts)), 3),
        "max_rhat": round(float(rhat.max()), 4),
        "min_ess": int(n_eff.min()),
        "data_targets": {k: [round(v[0], 5), round(v[1], 5)] for k, v in tg.items()},
    }
    with open(RESULTS / "posterior_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(RESULTS / "bayes_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, ensure_ascii=False)
    np.savez_compressed(RESULTS / "posterior_chains.npz", post=post, names=NAMES)

    print("BAYESIAN POSTERIOR SUMMARY  (4 chains, MH)")
    print("=" * 74)
    print(f"{'param':9s}{'post.mean':>11s}{'post.sd':>9s}{'90% HPD':>20s}{'Rhat':>7s}{'ESS':>8s}")
    for nm in NAMES:
        s = summary[nm]
        print(f"{nm:9s}{s['posterior_mean']:>11.4f}{s['posterior_sd']:>9.4f}"
              f"{str(s['hpd90']):>20s}{s['rhat']:>7.3f}{s['ess']:>8d}")
    print("=" * 74)
    print("acceptance=%.3f  max Rhat=%.3f  min ESS=%d"
          % (diagnostics["mean_acceptance_rate"], diagnostics["max_rhat"],
             diagnostics["min_ess"]))
    print("data targets:", diagnostics["data_targets"])


if __name__ == "__main__":
    main()
