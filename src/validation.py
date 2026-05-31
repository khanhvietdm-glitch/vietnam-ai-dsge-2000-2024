"""
validation.py
=============
Confront the estimated model with the historical record (2000-2024) before any
forward use. The model-implied TFP growth is

    g_TFP^model_t = omega * dln(Knowledge) + psi * dln(K_AI) + kappa * dln(OPEN)

evaluated on the REAL constructed series with the posterior-mean elasticities.
Model GDP growth keeps the actual APO capital and labour contributions and
substitutes the model TFP term, so the fit measures how well the structural
drivers explain the Solow residual. We report RMSE / correlation and the
TFP-contribution share by sub-period (model vs APO data vs World Bank anchors).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scenarios import build_params

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def main():
    p, moments, ai_info, st0 = build_params()
    ser = pd.read_csv(DATA / "constructed_ai_series.csv")
    apo = pd.read_csv(DATA / "apo.csv")
    df = ser.merge(apo[["year", "output_growth_pct_APO", "TFP_growth_pct_APO",
                        "capital_input_contribution_pct_APO",
                        "labor_input_contribution_pct_APO"]], on="year")
    df = df[df["year"] <= 2023].copy().reset_index(drop=True)

    # input growth rates
    dA = np.diff(np.log(df["knowledge_stock_A"].values))
    dKAI = np.diff(np.log(df["AI_capital_K_AI_usdbn"].values))
    dOP = np.diff(np.log(df["openness"].values))
    yrs = df["year"].values[1:]

    g_tfp_model = (p.omega * dA + p.psi * dKAI + p.kappa * dOP) * 100  # %
    g_tfp_actual = df["TFP_growth_pct_APO"].values[1:]
    cap_c = df["capital_input_contribution_pct_APO"].values[1:]
    lab_c = df["labor_input_contribution_pct_APO"].values[1:]
    g_gdp_actual = df["output_growth_pct_APO"].values[1:]
    g_gdp_model = cap_c + lab_c + g_tfp_model

    def rmse(a, b): return float(np.sqrt(np.nanmean((a - b) ** 2)))
    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[m], b[m])[0, 1])

    # TFP-contribution share by sub-period (model vs data)
    def share(mask, g_tfp):
        return float(np.nanmean(g_tfp[mask]) / np.nanmean(g_gdp_actual[mask]))
    periods = {"2001-2010": (yrs <= 2010),
               "2011-2015": ((yrs >= 2011) & (yrs <= 2015)),
               "2016-2020": ((yrs >= 2016) & (yrs <= 2020)),
               "2016-2023": (yrs >= 2016)}
    shares = {k: {"model": round(share(v, g_tfp_model), 3),
                  "data_APO": round(share(v, g_tfp_actual), 3)}
              for k, v in periods.items()}

    res = {
        "GDP_growth_RMSE_pp": round(rmse(g_gdp_model, g_gdp_actual), 3),
        "GDP_growth_correlation": round(corr(g_gdp_model, g_gdp_actual), 3),
        "TFP_growth_RMSE_pp": round(rmse(g_tfp_model, g_tfp_actual), 3),
        "TFP_growth_correlation": round(corr(g_tfp_model, g_tfp_actual), 3),
        "mean_TFP_growth_model_pct": round(float(np.nanmean(g_tfp_model)), 3),
        "mean_TFP_growth_data_pct": round(float(np.nanmean(g_tfp_actual)), 3),
        "TFP_contribution_share": shares,
        "world_bank_anchor": {"2011-2015": 0.336, "2016-2020": 0.435},
    }
    out = pd.DataFrame({"year": yrs, "gdp_growth_actual": g_gdp_actual,
                        "gdp_growth_model": g_gdp_model,
                        "tfp_growth_actual": g_tfp_actual,
                        "tfp_growth_model": g_tfp_model})
    out.to_csv(RESULTS / "validation_series.csv", index=False, encoding="utf-8-sig")
    with open(RESULTS / "validation.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print("HISTORICAL VALIDATION 2000-2024")
    print("=" * 56)
    print(f"  GDP growth   : RMSE={res['GDP_growth_RMSE_pp']}pp  corr={res['GDP_growth_correlation']}")
    print(f"  TFP growth   : RMSE={res['TFP_growth_RMSE_pp']}pp  corr={res['TFP_growth_correlation']}")
    print(f"  mean TFP growth model={res['mean_TFP_growth_model_pct']}%  data={res['mean_TFP_growth_data_pct']}%")
    print("  TFP contribution share (model | data APO):")
    for k, v in shares.items():
        print(f"    {k}: {v['model']:.3f} | {v['data_APO']:.3f}")


if __name__ == "__main__":
    main()
