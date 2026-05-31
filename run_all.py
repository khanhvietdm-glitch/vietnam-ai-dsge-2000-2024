"""
run_all.py
==========
One-command reproduction of every number and figure in the paper, from the raw
workbook to the final results. Run:

    python run_all.py

Pipeline (each step writes to results/ and figures/):
  1. data_prep        -- tidy CSVs + real empirical moments
  2. ai_measurement   -- constructed AI investment / capital / adoption + knowledge
  3. bayesian         -- Bayesian MCMC of {eta, psi, theta, lambda, epsilon, xi}
  4. scenarios        -- four-scenario forward simulation 2024-2040
  5. validation       -- historical fit 2000-2024
  6. uncertainty      -- Monte Carlo + Tornado + Sobol
  7. figures          -- all PNGs
  8. assemble         -- paper_results.json (headline numbers)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
RESULTS = Path(__file__).resolve().parent / "results"

import data_prep, ai_measurement, bayesian, scenarios, validation, uncertainty, figures


def assemble():
    def load(n):
        with open(RESULTS / n, encoding="utf-8") as f:
            return json.load(f)
    paper = {
        "empirical_moments": load("empirical_moments.json"),
        "ai_series_info": load("ai_series_info.json"),
        "posteriors": load("posterior_summary.json"),
        "bayes_diagnostics": load("bayes_diagnostics.json"),
        "scenario_summary": load("scenario_summary.json"),
        "validation": load("validation.json"),
        "uncertainty": load("uncertainty.json"),
    }
    with open(RESULTS / "paper_results.json", "w", encoding="utf-8") as f:
        json.dump(paper, f, indent=2, ensure_ascii=False)
    print("\n==> results/paper_results.json assembled (all headline numbers).")


def main():
    print("\n[1/8] data_prep");      data_prep.main()
    print("\n[2/8] ai_measurement"); ai_measurement.build()
    print("\n[3/8] bayesian (MCMC)");bayesian.main()
    print("\n[4/8] scenarios");      scenarios.main()
    print("\n[5/8] validation");     validation.main()
    print("\n[6/8] uncertainty");    uncertainty.main()
    print("\n[7/8] figures");        figures.main()
    print("\n[8/8] assemble");       assemble()
    print("\nDONE. See results/ and figures/.")


if __name__ == "__main__":
    main()
