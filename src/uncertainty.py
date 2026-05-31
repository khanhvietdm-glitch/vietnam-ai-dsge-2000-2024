"""
uncertainty.py
==============
Propagate parameter uncertainty into the headline 2040 comprehensive-scenario
GDP-level gain via three complementary tools:

  (1) Monte Carlo  -- resample the joint posterior (bayesian.py) + calibration
                      distributions, report the predictive distribution.
  (2) Tornado      -- one-at-a-time +-1 sd swings, ranked by impact.
  (3) Sobol        -- variance-based first-order (S_i) and total (S_Ti) indices
                      via Saltelli sampling.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm

from scenarios import build_params, gain_2040

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RNG = np.random.default_rng(7)

# parameters varied, with calibration sd for the non-estimated ones
CAL_SD = {"omega": 0.020, "alpha": 0.025, "g_H": 0.005, "delta_AI": 0.04}

# load the posterior ONCE and precompute sorted columns for fast quantiles
_D = np.load(RESULTS / "posterior_chains.npz", allow_pickle=True)
_POST = _D["post"]
_NAMES = list(_D["names"])
_SORTED = np.sort(_POST, axis=0)
_NPOST = len(_POST)


def _load_posterior():
    return _POST, _NAMES


def _quantile_fast(j, u):
    return _SORTED[min(int(u * (_NPOST - 1)), _NPOST - 1), j]


def monte_carlo(p0, n=10000):
    post, names = _load_posterior()
    idx = RNG.integers(0, len(post), n)
    draws = post[idx]
    gains = np.empty(n)
    for i in range(n):
        ov = {names[j]: draws[i, j] for j in range(len(names))}
        ov["lam"] = ov.pop("lambda")
        ov["alpha"] = float(np.clip(p0.alpha + CAL_SD["alpha"] * RNG.standard_normal(), 0.5, 0.68))
        ov["g_H"] = float(p0.g_H + CAL_SD["g_H"] * RNG.standard_normal())
        ov["delta_AI"] = float(np.clip(p0.delta_AI + CAL_SD["delta_AI"] * RNG.standard_normal(), 0.10, 0.32))
        gains[i] = gain_2040(p0, ov)
    return gains


def tornado(p0):
    post, names = _load_posterior()
    means = post.mean(axis=0)
    sds = post.std(axis=0)
    base_ov = {names[j]: means[j] for j in range(len(names))}
    base_ov["lam"] = base_ov.pop("lambda")
    base = gain_2040(p0, base_ov)
    rows = []
    # estimated params
    for j, nm in enumerate(names):
        key = "lam" if nm == "lambda" else nm
        lo = dict(base_ov); lo[key] = means[j] - sds[j]
        hi = dict(base_ov); hi[key] = means[j] + sds[j]
        g_lo, g_hi = gain_2040(p0, lo), gain_2040(p0, hi)
        rows.append((nm, g_lo - base, g_hi - base, abs(g_hi - g_lo)))
    # calibrated params
    for nm, sd in CAL_SD.items():
        cur = getattr(p0, nm)
        lo = dict(base_ov); lo[nm] = cur - sd
        hi = dict(base_ov); hi[nm] = cur + sd
        g_lo, g_hi = gain_2040(p0, lo), gain_2040(p0, hi)
        rows.append((nm, g_lo - base, g_hi - base, abs(g_hi - g_lo)))
    rows.sort(key=lambda r: r[3], reverse=True)
    return base, rows


def _sample_params(p0, U):
    """map a row of uniforms U in [0,1] to a parameter-override dict, using the
       posterior quantiles for estimated params and normal for calibrated."""
    ov = {}
    for j, nm in enumerate(_NAMES):
        ov["lam" if nm == "lambda" else nm] = float(_quantile_fast(j, U[j]))
    k = len(_NAMES)
    for t, (nm, sd) in enumerate(CAL_SD.items()):
        ov[nm] = float(getattr(p0, nm) + sd * norm.ppf(min(max(U[k + t], 1e-4), 1 - 1e-4)))
    return ov


def sobol(p0, N=1024):
    post, names = _load_posterior()
    labels = names + list(CAL_SD.keys())
    k = len(labels)
    A = RNG.random((N, k))
    B = RNG.random((N, k))
    fA = np.array([gain_2040(p0, _sample_params(p0, A[i])) for i in range(N)])
    fB = np.array([gain_2040(p0, _sample_params(p0, B[i])) for i in range(N)])
    f0 = np.mean(np.concatenate([fA, fB]))
    varY = np.var(np.concatenate([fA, fB]))
    S1, ST = {}, {}
    for i in range(k):
        AB = A.copy(); AB[:, i] = B[:, i]
        fAB = np.array([gain_2040(p0, _sample_params(p0, AB[j])) for j in range(N)])
        S1[labels[i]] = float(np.mean(fB * (fAB - fA)) / varY)          # Saltelli 2010
        ST[labels[i]] = float(0.5 * np.mean((fA - fAB) ** 2) / varY)
    return S1, ST, float(varY)


def hpd(x, cred=0.90):
    xs = np.sort(x); n = len(xs); m = int(np.floor(cred * n))
    w = xs[m:] - xs[:n - m]; i = int(np.argmin(w))
    return float(xs[i]), float(xs[i + m])


def main():
    p0, moments, ai_info, st0 = build_params()
    print("Monte Carlo (10,000 draws)...")
    gains = monte_carlo(p0, 10000)
    lo, hi = hpd(gains, 0.90)
    mc = {"median": round(float(np.median(gains)), 2),
          "mean": round(float(np.mean(gains)), 2),
          "sd": round(float(np.std(gains)), 2),
          "hpd90": [round(lo, 2), round(hi, 2)],
          "p05": round(float(np.percentile(gains, 5)), 2),
          "p95": round(float(np.percentile(gains, 95)), 2)}
    np.save(RESULTS / "mc_gains.npy", gains)

    print("Tornado...")
    base, rows = tornado(p0)
    tor = {"base_gain": round(base, 2),
           "rows": [{"param": r[0], "low": round(r[1], 2),
                     "high": round(r[2], 2), "swing": round(r[3], 2)} for r in rows]}

    print("Sobol (Saltelli, N=1024)...")
    S1, ST, varY = sobol(p0, 1024)
    sob = {"first_order": {k: round(v, 3) for k, v in S1.items()},
           "total_effect": {k: round(v, 3) for k, v in ST.items()},
           "variance": round(varY, 3)}

    allres = {"monte_carlo": mc, "tornado": tor, "sobol": sob}
    with open(RESULTS / "uncertainty.json", "w", encoding="utf-8") as f:
        json.dump(allres, f, indent=2, ensure_ascii=False)

    print("\nMONTE CARLO 2040 comprehensive GDP gain (%):")
    print(f"   median={mc['median']}  mean={mc['mean']}  90% HPD={mc['hpd90']}  [p5,p95]=[{mc['p05']},{mc['p95']}]")
    print("\nTORNADO (swing in 2040 gain, pp), ranked:")
    for r in tor["rows"]:
        print(f"   {r['param']:10s} low={r['low']:+6.2f}  high={r['high']:+6.2f}  swing={r['swing']:5.2f}")
    print("\nSOBOL indices:")
    for k in S1:
        print(f"   {k:10s} S1={S1[k]:+.3f}  ST={ST[k]:+.3f}")


if __name__ == "__main__":
    main()
