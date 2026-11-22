"""Question-by-question analysis of the grid results.

Input:  data/results/grid_with_distances.csv and persona_gain_rows.csv (written by analyze_grid.py),
        data/processed/personas.csv and population_distributions.csv, config/questions.json
Output (data/results/):
    by_question_distributions.csv        survey vs model distribution (no persona, and mean over personas)
    by_question_correlation.csv          correlation between the 18 real group means and the model group means
    by_question_persona_gain.csv         persona gain per question, model, method and language
    by_question_persona_gain_by_persona.csv   persona gain per persona (with sex, age group, religiosity)

Usage:
    python src/analyze_by_question.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"
PROCESSED = ROOT / "data" / "processed"


def distributions(d: pd.DataFrame, population: pd.DataFrame, questions: dict) -> pd.DataFrame:
    rows = []
    for item, q in questions.items():
        codes = q["codes"]
        cols = [f"p_{c}" for c in codes]
        survey = population[population["item"] == item].sort_values("code")["proportion"].to_numpy()
        for (model, method, lang), g in d[d["item"] == item].groupby(["model", "method", "lang"]):
            base = g[g["persona_id"] == "p00"][cols].to_numpy(float)[0]
            personas = g[g["persona_id"] != "p00"][cols].to_numpy(float)
            scopes = {"no_persona": base / base.sum(),
                      "mean_over_personas": np.nanmean(personas / personas.sum(axis=1, keepdims=True), axis=0)}
            for scope, dist in scopes.items():
                for code, s, m in zip(codes, survey, dist):
                    rows.append({"item": item, "model": model, "method": method, "lang": lang,
                                 "scope": scope, "code": code, "survey": s, "model_prob": m})
    return pd.DataFrame(rows)


def correlation(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, method, item, lang), g in d[d["persona_id"] != "p00"].groupby(["model", "method", "item", "lang"]):
        g = g.dropna(subset=["model_mean"])
        varies = g["model_mean"].std() > 1e-9
        rows.append({"model": model, "method": method, "item": item, "lang": lang,
                     "pearson": pearsonr(g["real_mean"], g["model_mean"])[0] if varies else np.nan,
                     "spearman": spearmanr(g["real_mean"], g["model_mean"])[0] if varies else np.nan,
                     "slope": np.polyfit(g["real_mean"], g["model_mean"], 1)[0] if varies else np.nan,
                     "sd_model_mean": g["model_mean"].std(), "sd_real_mean": g["real_mean"].std()})
    return pd.DataFrame(rows)


def main() -> None:
    d = pd.read_csv(RESULTS / "grid_with_distances.csv")
    gain = pd.read_csv(RESULTS / "persona_gain_rows.csv")
    personas = pd.read_csv(PROCESSED / "personas.csv")
    population = pd.read_csv(PROCESSED / "population_distributions.csv")
    questions = json.load(open(ROOT / "config" / "questions.json", encoding="utf-8"))
    pd.set_option("display.width", 200)

    dist = distributions(d, population, questions)
    dist.to_csv(RESULTS / "by_question_distributions.csv", index=False)

    corr = correlation(d)
    corr.round(3).to_csv(RESULTS / "by_question_correlation.csv", index=False)
    print("\n=== correlation across the 18 personas (prob) ===")
    print(corr[corr["method"] == "prob"].round(2).to_string(index=False))

    by_cond = gain.groupby(["item", "model", "method", "lang"])["gain"].mean().round(3).reset_index()
    by_cond.to_csv(RESULTS / "by_question_persona_gain.csv", index=False)
    print("\n=== persona gain by question, model and language (prob) ===")
    print(by_cond[by_cond["method"] == "prob"].pivot_table(index=["item", "model"], columns="lang", values="gain").to_string())

    by_persona = (gain.groupby(["item", "method", "persona_id"])["gain"].mean().round(3).reset_index()
                  .merge(personas[["persona_id", "sex", "age_group", "religiosity", "n"]], on="persona_id"))
    by_persona.to_csv(RESULTS / "by_question_persona_gain_by_persona.csv", index=False)
    print("\n=== persona gain by religiosity (prob) ===")
    print(by_persona[by_persona["method"] == "prob"].pivot_table(index="item", columns="religiosity", values="gain").round(3).to_string())


if __name__ == "__main__":
    main()
