"""
scenarios.py
============
Forward simulation 2024-2040 of the four policy scenarios, using the
posterior-mean elasticities from bayesian.py and the data-calibrated levels
from model.py. Produces the real numbers behind Figures 1-3 and Section 4.

Scenarios (all relative to Baseline):
  Baseline       : GERD flat ~0.42% of GDP, slow AI diffusion (adoption ->0.28
                   by 2040), openness flat at 1.70.
  S1 High R&D    : GERD rises 0.42% -> 2.0% of GDP by 2030 (Resolution 57).
  S2 Optimistic  : AI adoption accelerates to 0.50 by 2035 (Singapore-like).
  S3 Comprehensive: S1 + S2 + openness 1.70 -> 1.90 (tech-transfer / FDI).
  S4 Stagnation  : GERD falls to 0.2%, AI frozen, openness 1.70 -> 1.50.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

from model import Params, calibrate, simulate, bgp_growth

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"

YEAR0, YEAR_END = 2024, 2040
YEARS = np.arange(YEAR0, YEAR_END + 1)
T = len(YEARS)


def logistic(t, a_max, rate, t0):
    return a_max / (1.0 + np.exp(-rate * (t - t0)))


# forward adoption curves (calibrated in the module docstring derivation)
A_BASE = lambda yr: logistic(yr, 0.35, 0.12, 2028.4)
A_OPT = lambda yr: logistic(yr, 0.65, 0.2355, 2029.9)
A_2024 = 0.13
S_AI_2024 = 0.006          # AI investment / GDP in base year


def ramp(yr, y_start, v0, y_end, v1):
    """linear ramp from v0 (at y_start) to v1 (at y_end), then flat."""
    if yr <= y_start:
        return v0
    if yr >= y_end:
        return v1
    return v0 + (v1 - v0) * (yr - y_start) / (y_end - y_start)


def make_policy(name, p_base):
    def policy(t):
        yr = YEAR0 + t
        # --- R&D / GDP path ---------------------------------------------------
        if name == "S1_highRD" or name == "S3_comprehensive":
            s_RD = ramp(yr, 2024, p_base.s_RD, 2030, 0.020)
        elif name == "S4_stagnation":
            s_RD = ramp(yr, 2024, p_base.s_RD, 2032, 0.0020)
        else:
            s_RD = p_base.s_RD
        # --- AI adoption -> AI investment / GDP -------------------------------
        if name == "S2_optimisticAI" or name == "S3_comprehensive":
            a = A_OPT(yr)
        elif name == "S4_stagnation":
            a = A_2024                      # frozen
        else:
            a = A_BASE(yr)
        s_AI = S_AI_2024 * a / A_2024
        # --- openness ---------------------------------------------------------
        if name == "S3_comprehensive":
            openv = ramp(yr, 2024, 1.70, 2035, 1.90)
        elif name == "S4_stagnation":
            openv = ramp(yr, 2024, 1.70, 2035, 1.50)
        else:
            openv = 1.70
        # --- effective-labour adjustment (brain drain in stagnation) ----------
        gH_extra = -0.004 if name == "S4_stagnation" else 0.0
        return dict(s_RD=s_RD, s_AI=s_AI, open=openv, g_H_extra=gH_extra)
    return policy


def build_params():
    with open(RESULTS / "empirical_moments.json", encoding="utf-8") as f:
        moments = json.load(f)
    with open(RESULTS / "ai_series_info.json", encoding="utf-8") as f:
        ai_info = json.load(f)
    with open(RESULTS / "posterior_summary.json", encoding="utf-8") as f:
        post = json.load(f)
    p = Params(
        alpha=moments["capital_income_share"],
        s_I=moments["investment_over_Y"],
        s_RD=moments["GERD_over_Y_latest"],
        s_AI=S_AI_2024,
        open_ss=1.70,
        eta=post["eta"]["posterior_mean"],
        psi=post["psi"]["posterior_mean"],
        theta=post["theta"]["posterior_mean"],
        lam=post["lambda"]["posterior_mean"],
        epsilon=post["epsilon"]["posterior_mean"],
        xi=post["xi"]["posterior_mean"],
    )
    # omega calibrated internally so baseline TFP growth matches the data
    g_R_base = moments["avg_real_GDP_growth"]
    g_know = p.theta / (1 - p.lam) * g_R_base
    g_AI_base = 0.12
    tfp_target = moments["avg_TFP_growth"]
    p.omega = max((tfp_target - p.psi * g_AI_base) / g_know, 0.005)
    p, st0 = calibrate(p, g_R_base, g_AI_base)
    return p, moments, ai_info, st0


def gain_2040(base_params, overrides=None):
    """2040 GDP-level gain (%) of the comprehensive scenario vs baseline, for a
       (possibly perturbed) parameter set. Used by the uncertainty analysis."""
    import copy
    p = copy.copy(base_params)
    if overrides:
        for k, v in overrides.items():
            setattr(p, k, v)
    # omega is kept as an independent (uncertain) parameter -- not recoupled to
    # psi -- so the sensitivity of each TFP channel is interpretable.
    g_R_base, g_AI_base = 0.0633, 0.12
    p, st0 = calibrate(p, g_R_base, g_AI_base)
    base = simulate(p, dict(st0), make_policy("baseline", p), T, YEARS)
    comp = simulate(p, dict(st0), make_policy("S3_comprehensive", p), T, YEARS)
    return float(comp["Y"].values[-1] / base["Y"].values[-1] - 1) * 100


def trend_growth(df, p):
    """potential (trend) growth gamma_t from realised state growth rates."""
    gR = df["A_know"].pct_change().bfill().values  # knowledge growth
    gAI = df["KAI"].pct_change().bfill().values
    gam = []
    for i in range(len(df)):
        g_tfp = p.omega * (p.theta / (1 - p.lam)) * 0 + p.omega * gR[i] + p.psi * gAI[i]
        gam.append(g_tfp / (1 - p.alpha) + (1 - p.eta) * p.g_H + p.eta * gAI[i])
    return np.array(gam)


def main():
    p, moments, ai_info, st0 = build_params()
    names = ["baseline", "S1_highRD", "S2_optimisticAI",
             "S3_comprehensive", "S4_stagnation"]
    paths = {}
    for nm in names:
        df = simulate(p, dict(st0), make_policy(nm, p), T, YEARS)
        df["gamma"] = trend_growth(df, p)
        paths[nm] = df

    base = paths["baseline"]
    out = pd.DataFrame({"year": YEARS})
    summary = {"calibrated_omega": round(p.omega, 4),
               "baseline_avg_growth": round(float(base["g_Y"][1:].mean()), 4)}
    for nm in names:
        df = paths[nm]
        out[f"gY_{nm}"] = df["g_Y"].values
        out[f"level_{nm}"] = df["Y"].values
        out[f"gamma_{nm}"] = df["gamma"].values
        # deviations vs baseline
        out[f"gYdev_{nm}"] = (df["g_Y"].values - base["g_Y"].values) * 100   # pp
        out[f"leveldev_{nm}"] = (df["Y"].values / base["Y"].values - 1) * 100  # %
        out[f"gammadev_{nm}"] = (df["gamma"].values - base["gamma"].values) * 100
        summary[f"GDP_level_gain_2040_pct_{nm}"] = round(
            float(df["Y"].values[-1] / base["Y"].values[-1] - 1) * 100, 2)
        summary[f"trend_growth_dev_2040_pp_{nm}"] = round(
            float((df["gamma"].values[-1] - base["gamma"].values[-1]) * 100), 3)
        summary[f"peak_growth_dev_pp_{nm}"] = round(
            float(np.nanmax((df["g_Y"].values - base["g_Y"].values)) * 100), 3)

    out.to_csv(RESULTS / "scenario_paths.csv", index=False, encoding="utf-8-sig")
    with open(RESULTS / "scenario_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("SCENARIO RESULTS (real, model-generated)")
    print("=" * 64)
    print(f"calibrated omega (knowledge->TFP) = {summary['calibrated_omega']}")
    print(f"baseline average growth 2025-2040 = {summary['baseline_avg_growth']*100:.2f}%")
    print("-" * 64)
    print(f"{'scenario':20s}{'GDP lvl 2040':>14s}{'trend dev':>12s}{'peak g dev':>12s}")
    for nm in names:
        print(f"{nm:20s}{summary['GDP_level_gain_2040_pct_'+nm]:>12.2f}%"
              f"{summary['trend_growth_dev_2040_pp_'+nm]:>11.2f}p"
              f"{summary['peak_growth_dev_pp_'+nm]:>11.2f}p")
    print("=" * 64)


if __name__ == "__main__":
    main()
