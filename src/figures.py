"""
figures.py
==========
Generate every figure in the paper from the saved real results.
All PNGs are written to figures/ at 150 dpi.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

SCEN = {
    "baseline":        ("Baseline", "black", "-"),
    "S1_highRD":       ("S1 High R&D", "green", "--"),
    "S2_optimisticAI": ("S2 Optimistic AI", "tab:blue", "-."),
    "S3_comprehensive":("S3 Comprehensive", "red", "-"),
    "S4_stagnation":   ("S4 Stagnation", "gray", ":"),
}


def _load(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
def fig_validation():
    v = pd.read_csv(RESULTS / "validation_series.csv")
    vj = _load("validation.json")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax[0].plot(v.year, v.gdp_growth_actual, "o-", color="black", lw=1.6, ms=4, label="Actual (APO/WB)")
    ax[0].plot(v.year, v.gdp_growth_model, "s--", color="red", lw=1.6, ms=3, label="Model-implied")
    ax[0].set_title(f"(a) Real GDP growth — corr={vj['GDP_growth_correlation']}, "
                    f"RMSE={vj['GDP_growth_RMSE_pp']}pp")
    ax[0].set_xlabel("Year"); ax[0].set_ylabel("% per year"); ax[0].legend()
    sh = vj["TFP_contribution_share"]
    periods = list(sh.keys())
    xm = np.arange(len(periods))
    ax[1].bar(xm - 0.2, [sh[p]["data_APO"] * 100 for p in periods], 0.38,
              label="Data (APO)", color="tab:gray")
    ax[1].bar(xm + 0.2, [sh[p]["model"] * 100 for p in periods], 0.38,
              label="Model", color="red", alpha=0.8)
    wb = vj["world_bank_anchor"]
    for i, pname in enumerate(periods):
        if pname in wb:
            ax[1].plot(xm[i], wb[pname] * 100, "k*", ms=12,
                       label="World Bank" if i == 1 else None)
    ax[1].set_xticks(xm); ax[1].set_xticklabels(periods, rotation=15)
    ax[1].set_title("(b) TFP contribution share"); ax[1].set_ylabel("% of growth")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "figV1_validation.png"); plt.close(fig)


def fig_scenarios():
    df = pd.read_csv(RESULTS / "scenario_paths.csv")
    yrs = df.year.values
    # Figure 1: GDP growth deviation
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for nm, (lab, col, ls) in SCEN.items():
        if nm == "baseline":
            continue
        ax.plot(yrs[1:], df[f"gYdev_{nm}"].values[1:], ls, color=col, lw=2, label=lab)
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Figure 1. GDP growth deviation from baseline, 2025–2040")
    ax.set_xlabel("Year"); ax.set_ylabel("Percentage points"); ax.legend()
    fig.savefig(FIGS / "fig1_gdp_growth_dev.png"); plt.close(fig)

    # Figure 2: GDP level deviation
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for nm, (lab, col, ls) in SCEN.items():
        if nm == "baseline":
            continue
        ax.plot(yrs, df[f"leveldev_{nm}"].values, ls, color=col, lw=2, label=lab)
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Figure 2. GDP level vs baseline, 2025–2040")
    ax.set_xlabel("Year"); ax.set_ylabel("% above baseline"); ax.legend()
    fig.savefig(FIGS / "fig2_gdp_level_dev.png"); plt.close(fig)

    # Figure 3: trend growth channel gamma
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for nm, (lab, col, ls) in SCEN.items():
        if nm == "baseline":
            continue
        ax.plot(yrs[1:], df[f"gammadev_{nm}"].values[1:], ls, color=col, lw=2, label=lab)
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Figure 3. Trend (potential) growth channel γ vs baseline")
    ax.set_xlabel("Year"); ax.set_ylabel("Percentage points"); ax.legend()
    fig.savefig(FIGS / "fig3_trend_growth.png"); plt.close(fig)


def fig_tornado():
    u = _load("uncertainty.json")
    rows = u["tornado"]["rows"]
    names = [r["param"] for r in rows][::-1]
    swings = [r["swing"] for r in rows][::-1]
    base = u["tornado"]["base_gain"]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.barh(names, swings, color="tab:blue", alpha=0.8)
    ax.set_xlabel("Swing in 2040 GDP gain (pp) for ±1 sd")
    ax.set_title(f"Figure V2. Tornado sensitivity (base gain = {base:.1f}%)")
    fig.savefig(FIGS / "figV2_tornado.png"); plt.close(fig)


def fig_montecarlo():
    gains = np.load(RESULTS / "mc_gains.npy")
    u = _load("uncertainty.json")["monte_carlo"]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.hist(gains, bins=60, color="tab:blue", alpha=0.75, density=True)
    ax.axvline(u["median"], color="red", lw=2, label=f"median {u['median']}%")
    ax.axvline(u["hpd90"][0], color="black", ls="--", lw=1.4,
               label=f"90% HPD [{u['hpd90'][0]}, {u['hpd90'][1]}]")
    ax.axvline(u["hpd90"][1], color="black", ls="--", lw=1.4)
    ax.set_title("Figure V3. Monte Carlo distribution of 2040 GDP gain (comprehensive)")
    ax.set_xlabel("2040 GDP level gain vs baseline (%)"); ax.set_ylabel("density")
    ax.legend()
    fig.savefig(FIGS / "figV3_montecarlo.png"); plt.close(fig)


def fig_sobol():
    sob = _load("uncertainty.json")["sobol"]
    s1, st = sob["first_order"], sob["total_effect"]
    keys = sorted(st, key=lambda k: st[k], reverse=True)
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.bar(x - 0.2, [max(s1[k], 0) for k in keys], 0.38, label="First-order $S_i$", color="tab:blue")
    ax.bar(x + 0.2, [max(st[k], 0) for k in keys], 0.38, label="Total-effect $S_{Ti}$", color="tab:orange")
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20)
    ax.set_title("Figure V4. Sobol global sensitivity indices (2040 GDP gain)")
    ax.set_ylabel("Sensitivity index"); ax.legend()
    fig.savefig(FIGS / "figV4_sobol.png"); plt.close(fig)


def fig_ai_series():
    s = pd.read_csv(DATA / "constructed_ai_series.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax[0].plot(s.year, s.AI_capital_K_AI_usdbn, "o-", color="tab:purple", ms=3)
    ax[0].set_title("(a) Constructed AI capital stock"); ax[0].set_ylabel("US$ bn (real)")
    ax[0].set_xlabel("Year")
    ax[1].plot(s.year, s.AI_adoption_a * 100, "s-", color="tab:green", ms=3)
    ax[1].set_title("(b) AI adoption (logistic, survey-anchored)")
    ax[1].set_ylabel("% of enterprises"); ax[1].set_xlabel("Year")
    fig.tight_layout(); fig.savefig(FIGS / "figA_ai_series.png"); plt.close(fig)


def main():
    fig_validation()
    fig_scenarios()
    fig_tornado()
    fig_montecarlo()
    fig_sobol()
    fig_ai_series()
    print("Figures written to", FIGS)
    for p in sorted(FIGS.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
