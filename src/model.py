"""
model.py
========
The endogenous-growth DSGE engine used for calibration, validation and scenario
simulation. Implements:

  * Cobb-Douglas production with a labour-AI composite
        Y = A K^alpha (H^{1-eta} KAI^eta)^{1-alpha}
  * endogenous TFP            A = Abar * Knowledge^omega * KAI^psi * OPEN^kappa
  * semi-endogenous knowledge Knowledge_{t+1}=(1-dA)Knowledge_t+Phi R^theta Knowledge^lambda
  * AI-capital accumulation   KAI_{t+1}=(1-dAI)KAI_t + xi I_AI Knowledge_t
  * physical capital          K_{t+1}=(1-dK)K_t + s Y_t

Parameters are split into externally-calibrated (data + literature), internally
-calibrated (level constants pinned to the 2024 baseline), and estimated
(elasticities eta, psi, theta, lambda, epsilon, xi -- see bayesian.py).

The closed-form balanced-growth output growth is

    g_A_know = theta/(1-lambda) * g_R                      (Jones 1995, semi-endo)
    g_TFP    = omega*g_A_know + psi*g_AI + kappa*g_OPEN
    g_Y      = g_TFP/(1-alpha) + (1-eta)*g_H + eta*g_AI
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"


@dataclass
class Params:
    # --- externally calibrated (data + literature) ---------------------------
    alpha: float = 0.60      # capital income share  (APO data, VN 2000-2024)
    beta: float = 0.96       # discount factor (annual)
    sigma: float = 2.0       # inverse IES
    phi: float = 2.0         # inverse Frisch
    delta_K: float = 0.06    # physical depreciation
    delta_A: float = 0.02    # knowledge depreciation
    delta_AI: float = 0.20   # AI-capital depreciation
    omega: float = 0.05      # knowledge -> TFP
    kappa: float = 0.02      # openness -> TFP
    rho_o: float = 0.70      # openness AR(1) persistence (estimated from data)
    g_H: float = 0.025       # effective-labour growth (labour force + human cap)
    # --- estimated elasticities (posterior means by default; see bayesian) ----
    eta: float = 0.05        # AI intensity in output
    psi: float = 0.03        # AI -> TFP elasticity
    theta: float = 0.57      # R&D elasticity of knowledge
    lam: float = 0.18        # standing-on-shoulders / spillover
    epsilon: float = 1.0     # CES AI-labour substitution
    xi: float = 0.94         # AI conversion efficiency
    # --- great ratios from data ----------------------------------------------
    s_I: float = 0.33        # investment / GDP
    s_RD: float = 0.0042     # R&D / GDP  (recent)
    s_AI: float = 0.006      # AI investment / GDP (baseline, ~ recent flow)
    open_ss: float = 1.70    # steady-state openness (recent)
    # --- internally calibrated level constants (filled by calibrate) ---------
    Abar: float = field(default=1.0)
    Phi: float = field(default=1.0)
    xi_level: float = field(default=1.0)

    def to_json(self):
        return {k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in asdict(self).items()}


# ---------------------------------------------------------------------------
#  Closed-form balanced-growth-path growth (used for the trend-growth channel)
# ---------------------------------------------------------------------------
def bgp_growth(p: Params, g_R: float, g_AI: float, g_OPEN: float = 0.0) -> dict:
    g_know = p.theta / (1.0 - p.lam) * g_R
    g_tfp = p.omega * g_know + p.psi * g_AI + p.kappa * g_OPEN
    g_Y = g_tfp / (1.0 - p.alpha) + (1.0 - p.eta) * p.g_H + p.eta * g_AI
    return {"g_knowledge": g_know, "g_TFP": g_tfp, "g_Y": g_Y}


# ---------------------------------------------------------------------------
#  Calibration of level constants so the 2024 baseline is internally consistent
# ---------------------------------------------------------------------------
def calibrate(p: Params, g_R_base: float, g_AI_base: float):
    """Pin the level constants so the economy starts ON its balanced-growth
       path (no spurious transitional capital deepening): Y0 = 1, K/Y at its
       BGP ratio, and knowledge / AI capital growing at their BGP rates.
       Returns (params, state0)."""
    g_base = bgp_growth(p, g_R_base, g_AI_base)["g_Y"]
    KY = p.s_I / (g_base + p.delta_K)            # BGP capital-output ratio
    state0 = {"Y": 1.0, "K": KY, "A": 1.0, "KAI": 1.0, "L": 1.0}
    # Abar so that Y0 = 1 with A=KAI=L=1, OPEN=open_ss
    p.Abar = 1.0 / (p.open_ss ** p.kappa * KY ** p.alpha)
    # Phi so knowledge grows at its BGP rate in period 1 (R0 = s_RD * Y0)
    g_know = p.theta / (1.0 - p.lam) * g_R_base
    p.Phi = (g_know + p.delta_A) / (p.s_RD ** p.theta)
    # xi_level so AI capital grows at g_AI_base in period 1 (I_AI0 = s_AI * Y0)
    p.xi_level = (g_AI_base + p.delta_AI) / p.s_AI
    return p, state0


# ---------------------------------------------------------------------------
#  Recursive forward simulation under a given policy path
# ---------------------------------------------------------------------------
def simulate(p: Params, state0: dict, policy, T: int, t_index) -> pd.DataFrame:
    """policy(t) -> dict(s_RD, s_AI, open, g_H_extra) for year t (0-based)."""
    K = state0["K"]; A = state0["A"]; KAI = state0["KAI"]; L = state0["L"]
    rows = []
    Yprev = None
    for t in range(T):
        pol = policy(t)
        OPEN = pol["open"]
        # TFP and output
        TFP = p.Abar * A ** p.omega * KAI ** p.psi * OPEN ** p.kappa
        H = np.exp((p.g_H + pol.get("g_H_extra", 0.0)) * t) * L
        Y = TFP * K ** p.alpha * (H ** (1 - p.eta) * KAI ** p.eta) ** (1 - p.alpha)
        gY = np.nan if Yprev is None else Y / Yprev - 1.0
        # growth-accounting TFP share (Solow residual share of output growth)
        rows.append(dict(year=int(t_index[t]), Y=Y, TFP=TFP, K=K, A_know=A,
                         KAI=KAI, OPEN=OPEN, g_Y=gY))
        # accumulate states
        I = p.s_I * Y
        R = pol["s_RD"] * Y
        IAI = pol["s_AI"] * Y
        K = (1 - p.delta_K) * K + I
        A = (1 - p.delta_A) * A + p.Phi * R ** p.theta * A ** p.lam
        KAI = (1 - p.delta_AI) * KAI + p.xi_level * IAI * A
        Yprev = Y
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with open(RESULTS / "empirical_moments.json", encoding="utf-8") as f:
        moments = json.load(f)

    p = Params(alpha=moments["capital_income_share"],
               s_I=moments["investment_over_Y"],
               s_RD=moments["GERD_over_Y_latest"],
               open_ss=1.70)
    g_R_base = moments["avg_real_GDP_growth"]          # R&D grows ~ with GDP
    g_AI_base = 0.12                                   # matured digital-capital growth
    p, st0 = calibrate(p, g_R_base, g_AI_base)

    bg = bgp_growth(p, g_R=g_R_base, g_AI=g_AI_base)
    print("Calibrated level constants: Phi=%.4g  xi_level=%.4g  Abar=%.4g"
          % (p.Phi, p.xi_level, p.Abar))
    print("Baseline BGP growth decomposition:")
    for k, v in bg.items():
        print(f"   {k:12s}: {v*100:6.2f} %")
