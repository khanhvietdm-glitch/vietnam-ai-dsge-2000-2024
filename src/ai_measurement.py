"""
ai_measurement.py
=================
Construct the three AI-related series and the knowledge (R&D) stock that the
model needs, exactly along the lines described in Section 3.C of the paper but
using the REAL series in the workbook:

  * digital-capital proxy  D_t  = APO IT-capital index (2010 = 1)
  * AI adoption a_t        = logistic diffusion anchored to survey evidence
                             (~3.6% in 2016, ~13% in 2024)
  * AI capital   K^AI_t    = scale * a_t * D_t, scaled so the 2023 stock equals
                             the reported AI-market size (~US$0.75bn)
  * AI investment I^AI_t   = inverted perpetual-inventory (delta_AI = 0.20)
  * knowledge    A_t       = perpetual inventory on real R&D (GERD), delta_A=0.02

Everything is written to data/constructed_ai_series.csv.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DELTA_AI = 0.20      # AI-capital depreciation (rapid obsolescence)
DELTA_A = 0.02       # knowledge depreciation
AI_MARKET_2023_USDBN = 0.75   # NIC-JICA-BCG benchmark anchor


def logistic(t, a_max, rate, t0):
    return a_max / (1.0 + np.exp(-rate * (t - t0)))


def fit_adoption_logistic(years):
    """Fit a logistic adoption curve to two survey anchors:
       a(2018) ~ 0.05 and a(2024) ~ 0.13 (Vu & Luu 2025; MIC surveys),
       normalised ceiling a_max = 1.0. Returns the per-year adoption a_t."""
    # closed-form solve for (rate, t0) given two points and a_max = 1
    a_max = 1.0
    p1, y1 = 0.05, 2018
    p2, y2 = 0.13, 2024
    z1 = np.log(a_max / p1 - 1.0)   # = -rate*(y1-t0)
    z2 = np.log(a_max / p2 - 1.0)
    rate = (z1 - z2) / (y2 - y1)
    t0 = y1 + z1 / rate
    a = logistic(np.asarray(years, float), a_max, rate, t0)
    return a, dict(a_max=a_max, rate=float(rate), t0=float(t0))


def interpolate_gerd(df_ratios):
    """GERD/GDP is observed only in 8 years; linearly interpolate within the
       observed range and hold-flat outside it (flagged lower confidence)."""
    g = pd.to_numeric(df_ratios["GERD_pct_GDP"], errors="coerce") / 100.0
    g = g.where(g > 0)                       # zeros are 'missing'
    g_interp = g.interpolate(limit_direction="both")
    return g_interp.to_numpy()


def build():
    macro = pd.read_csv(DATA / "macro.csv")
    apo = pd.read_csv(DATA / "apo.csv")
    ratios = pd.read_csv(DATA / "ratios.csv")
    years = macro["year"].to_numpy()

    # --- digital capital proxy (IT capital index, real) -----------------------
    D = apo["IT_capital_index_2010_1_APO"].to_numpy(float)

    # --- AI adoption (logistic) -----------------------------------------------
    a_t, adopt_par = fit_adoption_logistic(years)

    # --- AI capital stock, anchored to 0.75bn USD in 2023 ---------------------
    raw = a_t * D
    i2023 = int(np.where(years == 2023)[0][0])
    scale = AI_MARKET_2023_USDBN / raw[i2023]
    K_AI = scale * raw                          # billion USD, real terms

    # --- AI investment via inverted perpetual inventory -----------------------
    I_AI = np.full_like(K_AI, np.nan)
    I_AI[1:] = K_AI[1:] - (1.0 - DELTA_AI) * K_AI[:-1]
    I_AI[0] = (np.nanmean(np.diff(K_AI[:4])) + DELTA_AI * K_AI[0])

    # --- knowledge (R&D) stock: PIM on real R&D spending ----------------------
    gerd_share = interpolate_gerd(ratios)                       # GERD/GDP
    gdp_real = macro["gdp_real_constant_tỷ_VND_WDI"].to_numpy(float)
    R_real = gerd_share * gdp_real                              # real R&D flow
    A_know = np.zeros_like(R_real)
    A_know[0] = R_real[0] / (0.05 + DELTA_A)                    # steady-state seed
    for k in range(1, len(R_real)):
        A_know[k] = (1.0 - DELTA_A) * A_know[k - 1] + R_real[k]

    out = pd.DataFrame({
        "year": years,
        "digital_capital_index_D": D,
        "AI_adoption_a": a_t,
        "AI_capital_K_AI_usdbn": K_AI,
        "AI_investment_I_AI_usdbn": I_AI,
        "GERD_share_interp": gerd_share,
        "RD_real_flow_tyVND": R_real,
        "knowledge_stock_A": A_know,
        "TFP_index": apo["TFP_index_2010_1_APO"].to_numpy(float),
        "openness": ratios["openness_XplusM_over_Y_pct"].to_numpy(float) / 100.0,
    })
    out.to_csv(DATA / "constructed_ai_series.csv", index=False, encoding="utf-8-sig")

    # growth rates used downstream
    def cagr(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x) & (x > 0)]
        return float((x[-1] / x[0]) ** (1.0 / (len(x) - 1)) - 1.0)

    info = {
        "adoption_logistic": adopt_par,
        "AI_adoption_2024": round(float(a_t[-1]), 4),
        "AI_adoption_2016": round(float(a_t[int(np.where(years==2016)[0][0])]), 4),
        "AI_capital_scale_usdbn_per_index": round(float(scale), 5),
        "AI_capital_2000_usdbn": round(float(K_AI[0]), 5),
        "AI_capital_2023_usdbn": round(float(K_AI[i2023]), 4),
        "AI_capital_CAGR": round(cagr(K_AI), 4),
        "digital_capital_CAGR": round(cagr(D), 4),
        "knowledge_stock_CAGR": round(cagr(A_know), 4),
        "delta_AI": DELTA_AI,
        "delta_A": DELTA_A,
    }
    with open(RESULTS / "ai_series_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return out, info


if __name__ == "__main__":
    out, info = build()
    print("CONSTRUCTED AI / KNOWLEDGE SERIES")
    print("=" * 60)
    for k, v in info.items():
        print(f"  {k:34s}: {v}")
    print("=" * 60)
    print(out[["year", "AI_adoption_a", "AI_capital_K_AI_usdbn",
               "AI_investment_I_AI_usdbn", "knowledge_stock_A"]]
          .to_string(index=False))
