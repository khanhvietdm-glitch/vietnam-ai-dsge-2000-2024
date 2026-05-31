# Vietnam AI–DSGE (2000–2024): replication package

Code, data and results for the endogenous-growth DSGE study of **artificial
intelligence, science & technology, and innovation in Vietnam's economic growth
(2000–2024, projections to 2040)**.

Every number, table and figure in Section 3 onward of the paper is produced by
this code from the real dataset — **nothing is hand-entered**. Run one command
to reproduce all of it:

```bash
pip install -r requirements.txt
python run_all.py          # writes results/ and figures/
```

> The manuscript (`.docx`) is **not** included here by design; this repository is
> the data + code + results replication package only.

---

## What this package does

1. **`src/data_prep.py`** — loads `vietnam_macro_ai_dataset_2000_2024.xlsx`
   (World Bank WDI + APO growth accounting + industry AI anchors), writes tidy
   CSVs, and computes the real empirical target moments.
2. **`src/ai_measurement.py`** — constructs the three AI series (investment,
   capital, adoption) from the APO IT-capital index, an AI-market-size anchor and
   a survey-calibrated logistic diffusion curve, plus the R&D knowledge stock.
3. **`src/model.py`** — the DSGE engine: Cobb–Douglas production with a
   labour–AI composite, endogenous TFP, semi-endogenous knowledge (Jones 1995),
   AI-capital accumulation, and balanced-growth-path calibration.
4. **`src/bayesian.py`** — limited-information Bayesian MCMC (4-chain
   Metropolis–Hastings) of the elasticity block {η, ψ, θ, λ, ε, ξ}.
5. **`src/scenarios.py`** — four policy scenarios simulated 2024–2040.
6. **`src/validation.py`** — historical fit against the 2000–2024 record.
7. **`src/uncertainty.py`** — Monte Carlo + Tornado + Sobol sensitivity.
8. **`src/figures.py`** — all paper figures.

```
data/        tidy CSVs + the constructed AI/knowledge series
results/     moments, posteriors, scenario paths, validation, uncertainty (JSON/CSV)
figures/     fig1–3, figV1–V4, AI-series figure (PNG, 150 dpi)
```

---

## Headline real results

These come straight out of `results/paper_results.json`. They are deliberately
more cautious than point-prediction studies, because the data discipline them.

### Empirical moments (2000–2024, real)
| Moment | Value |
|---|---|
| Investment / GDP | 0.331 |
| Household consumption / GDP | 0.606 |
| Government consumption / GDP | 0.083 |
| Trade openness (X+M)/GDP | 1.44 (recent ≈ 1.70) |
| GERD / GDP (latest, 2023) | 0.42 % |
| Average real GDP growth | 6.33 % |
| Average APO TFP growth | 0.54 % |
| Capital income share α | 0.60 |
| TFP contribution share (2016–2023) | ≈ 24.5 % |

The capital income share is **0.60** (capital-deepening-driven growth), and the
average TFP-contribution share is far below the often-quoted World-Bank figures
of 33–43 %: the APO data put it near **0 % in 2000–2010** and **~24 % in
2016–2023**.

### Bayesian posteriors (4 chains, 80k draws, acceptance 0.33, max R̂ = 1.008)
| Parameter | Posterior mean | 90 % HPD |
|---|---|---|
| η  (AI intensity in output) | 0.0046 | [0.0028, 0.0063] |
| ψ  (AI → TFP elasticity)    | 0.021  | [0.001, 0.040] |
| θ  (R&D elasticity)         | 0.654  | [0.473, 0.838] |
| λ  (knowledge spillover)    | 0.203  | [0.034, 0.348] |
| ε  (AI–labour substitution) | 0.91   | [0.37, 1.42] |
| ξ  (AI conversion)          | 0.94   | [0.37, 1.53] |

The **AI → TFP elasticity ψ is small and its lower credible bound is essentially
zero**: in the 2000–2024 sample, AI's aggregate productivity effect in Vietnam is
not yet statistically distinguishable from zero — a *productivity J-curve*
(Brynjolfsson, Rock & Syverson 2021). The AI production share η ≈ 0.005 is tiny,
consistent with an AI market of only ~US$0.75 bn against a ~US$430 bn economy.

### Scenarios — GDP level vs baseline by 2040
| Scenario | GDP level 2040 | Trend-growth dev | Peak growth dev |
|---|---|---|---|
| S1 High R&D (GERD → 2 %) | **+8.8 %** | +0.82 pp | +0.73 pp |
| S2 Optimistic AI (adoption → 50 %) | +2.4 % | +0.09 pp | +0.22 pp |
| S3 Comprehensive | **+11.9 %** | +0.91 pp | +0.99 pp |
| S4 Stagnation | −7.9 % | −0.61 pp | — |

**R&D / knowledge is the dominant channel; AI alone is modest** given current
adoption. The comprehensive 2040 gain is **~12 %**, with a Monte-Carlo 90 %
credible interval of **[5.7 %, 18.7 %]** — not a 45–50 % point forecast.

### Validation & sensitivity
* Historical fit: real-GDP-growth correlation **0.50**, RMSE **2.5 pp**; model
  TFP-contribution share rises to ~20 % by the early 2020s (matching the APO data,
  below the World-Bank anchors).
* Sobol global sensitivity: **ψ (0.50), θ (0.26), ω (0.22)** account for ~98 % of
  the variance in the 2040 outcome; η, ε, ξ, α are negligible.

---

## Data sources
World Bank *World Development Indicators*; Asian Productivity Organization (APO)
growth-accounting database (TFP and IT-capital); NIC–JICA–BCG *Vietnam AI Economy
2025* (AI-market anchor); MIC / enterprise surveys (AI adoption). Full mapping in
`data/sources.csv`.

## License
Code released under the MIT License (`LICENSE`). Data are redistributed from the
public sources above for replication.
