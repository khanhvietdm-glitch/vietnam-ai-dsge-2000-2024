"""
data_prep.py
================
Load the Vietnam macro-AI dataset (2000-2024), export tidy CSVs, and compute the
REAL empirical target moments used to calibrate / estimate the DSGE model.

All numbers produced here come directly from the user-supplied workbook
`vietnam_macro_ai_dataset_2000_2024.xlsx` (World Bank WDI + APO growth accounting
+ industry AI anchors). Nothing is invented.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# self-contained copy inside the repo; fall back to the workbook one level up
XLSX = DATA / "vietnam_macro_ai_dataset_2000_2024.xlsx"
if not XLSX.exists():
    XLSX = ROOT.parent / "vietnam_macro_ai_dataset_2000_2024.xlsx"
RESULTS = ROOT / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def load_sheets() -> dict[str, pd.DataFrame]:
    """Read every sheet we need and write a tidy CSV copy into data/."""
    sheets = {
        "macro": "Macro_2000_2024",
        "ratios": "Ratios_Moments",
        "apo": "APO_TFP_ICT",
        "ai_anchors": "AI_Anchors",
        "calibration": "Calibration",
    }
    out = {}
    for key, sheet in sheets.items():
        df = pd.read_excel(XLSX, sheet_name=sheet)
        # drop fully empty columns/rows that openpyxl sometimes appends
        df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
        out[key] = df
        df.to_csv(DATA / f"{key}.csv", index=False, encoding="utf-8-sig")
    return out


def _avg(s: pd.Series) -> float:
    return float(np.nanmean(pd.to_numeric(s, errors="coerce")))


def compute_moments(sheets: dict[str, pd.DataFrame]) -> dict:
    """Compute the real average macro moments for 2000-2024."""
    ratios = sheets["ratios"]
    macro = sheets["macro"]
    apo = sheets["apo"]

    # --- Great ratios (national-accounts shares of GDP), as fractions ----------
    C_total = _avg(ratios["C_total_over_Y_pct"]) / 100.0      # final consumption
    C_house = _avg(ratios["C_household_over_Y_pct"]) / 100.0  # household only
    I_Y = _avg(ratios["I_over_Y_pct"]) / 100.0                # gross capital formation
    G_Y = _avg(ratios["G_over_Y_pct"]) / 100.0               # govt consumption
    X_Y = _avg(ratios["X_over_Y_pct"]) / 100.0
    M_Y = _avg(ratios["M_over_Y_pct"]) / 100.0
    openness = _avg(ratios["openness_XplusM_over_Y_pct"]) / 100.0

    # --- R&D intensity (GERD/GDP): observed only in some years -----------------
    gerd = pd.to_numeric(ratios["GERD_pct_GDP"], errors="coerce")
    gerd_obs = gerd[gerd > 0]
    GERD_Y = float(gerd_obs.mean()) / 100.0
    GERD_last = float(gerd_obs.iloc[-1]) / 100.0

    # --- Growth, TFP, capital share (APO growth accounting) --------------------
    g_bar = _avg(macro["gdp_growth_pct_WDI"]) / 100.0
    tfp_growth = _avg(apo["TFP_growth_pct_APO"]) / 100.0
    out_growth = _avg(apo["output_growth_pct_APO"]) / 100.0
    cap_share = _avg(apo["capital_share_pct_formula"]) / 100.0
    lab_share = _avg(apo["labor_share_pct_APO"]) / 100.0

    # TFP contribution share of growth, computed year-by-year then averaged
    tfp_c = pd.to_numeric(apo["TFP_growth_pct_APO"], errors="coerce")
    out_c = pd.to_numeric(apo["output_growth_pct_APO"], errors="coerce")
    share_series = (tfp_c / out_c).replace([np.inf, -np.inf], np.nan).dropna()
    tfp_share_mean = float(share_series.mean())
    tfp_share_lo, tfp_share_hi = float(share_series.quantile(0.25)), float(share_series.quantile(0.75))

    # IT-capital growth (proxy used later for the AI-capital series)
    it_cap_growth = _avg(apo["IT_capital_growth_pct_APO"]) / 100.0

    # --- Real interest rate (for beta) from Calibration sheet ------------------
    calib = sheets["calibration"]
    rir = pd.to_numeric(calib.iloc[:, 1], errors="coerce")  # real_interest_rate_pct_WDI
    real_rate = float(np.nanmean(rir)) / 100.0

    moments = {
        "sample": "2000-2024 (annual)",
        "n_years": int(macro.shape[0]),
        "consumption_final_over_Y": round(C_total, 4),
        "consumption_household_over_Y": round(C_house, 4),
        "investment_over_Y": round(I_Y, 4),
        "government_over_Y": round(G_Y, 4),
        "exports_over_Y": round(X_Y, 4),
        "imports_over_Y": round(M_Y, 4),
        "trade_openness_over_Y": round(openness, 4),
        "GERD_over_Y_mean": round(GERD_Y, 5),
        "GERD_over_Y_latest": round(GERD_last, 5),
        "avg_real_GDP_growth": round(g_bar, 4),
        "avg_TFP_growth": round(tfp_growth, 4),
        "avg_output_growth_APO": round(out_growth, 4),
        "TFP_contribution_share_mean": round(tfp_share_mean, 4),
        "TFP_contribution_share_iqr": [round(tfp_share_lo, 4), round(tfp_share_hi, 4)],
        "capital_income_share": round(cap_share, 4),
        "labor_income_share": round(lab_share, 4),
        "IT_capital_growth_mean": round(it_cap_growth, 4),
        "avg_real_interest_rate": round(real_rate, 4),
    }
    return moments


def main():
    sheets = load_sheets()
    moments = compute_moments(sheets)
    with open(RESULTS / "empirical_moments.json", "w", encoding="utf-8") as f:
        json.dump(moments, f, indent=2, ensure_ascii=False)
    print("REAL EMPIRICAL MOMENTS (2000-2024), Vietnam")
    print("=" * 60)
    for k, v in moments.items():
        print(f"  {k:36s}: {v}")
    print("=" * 60)
    print(f"Tidy CSVs written to: {DATA}")
    print(f"Moments JSON written to: {RESULTS/'empirical_moments.json'}")


if __name__ == "__main__":
    main()
