"""Analysis of the option-rotation run (prob method, prompts_cyclic.jsonl).

Input  (data/results/rotations/): grid_results.csv and prompt_level_*__prob.csv
       produced by notebooks/run_grid_colab.ipynb with ORDERS = "cyclic".
Output (data/results/rotations/): summary_rotations_*.csv

It does not touch the files written by analyze_grid.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
ROT = ROOT / "data" / "results" / "rotations"
QUESTIONS = json.load(open(ROOT / "config" / "questions.json"))
personas = pd.read_csv(ROOT / "data" / "processed" / "personas.csv")
population = pd.read_csv(ROOT / "data" / "processed" / "population_distributions.csv")
two = pd.read_csv(ROOT / "data" / "results" / "grid_with_distances.csv")
two = two[two.method == "prob"]

KEY = ["model", "persona_id", "item", "lang"]


def short(model):
    return model.split("/")[-1]


def real_dist(item, persona_id):
    codes = QUESTIONS[item]["codes"]
    if persona_id == "p00":
        return population[population["item"] == item].sort_values("code").proportion.to_numpy()
    row = personas[personas.persona_id == persona_id].iloc[0]
    return np.array([row[f"{item}_{c}"] for c in codes], dtype=float)


def jsd(p, q):
    q = np.asarray(q, dtype=float)
    return jensenshannon(p, q / q.sum(), base=2)


# ---- data averaged over all rotations ----
grid = pd.read_csv(ROT / "grid_results.csv")
grid["model"] = grid.model.map(short)
grid["jsd"] = [
    jsd(real_dist(r.item, r.persona_id), [getattr(r, f"p_{c}") for c in QUESTIONS[r.item]["codes"]])
    for r in grid.itertuples(index=False)
]
two_cmp = two[KEY + ["jsd_to_survey", "order_tv"]].rename(
    columns={"jsd_to_survey": "jsd_two_orders", "order_tv": "order_tv_two_orders"}
)
grid = grid.merge(two_cmp, on=KEY)

# ---- one row per single order ----
files = sorted(ROT.glob("prompt_level_*__prob.csv"))
pl = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
pl["model"] = pl.model.map(short)
prompts = {}
for line in open(ROOT / "data" / "processed" / "prompts_cyclic.jsonl"):
    r = json.loads(line)
    prompts[r["prompt_id"]] = r["number_to_code"]
# displayed position of every option code
pl["position"] = [
    {int(c): int(n) for n, c in prompts[r.prompt_id].items()}[int(r.code)]
    for r in pl.itertuples(index=False)
]
pl["n_options"] = pl["item"].map({k: len(v["codes"]) for k, v in QUESTIONS.items()})

rows = []
for (model, pid, item, lang, order), g in pl.groupby(KEY + ["order"]):
    g = g.sort_values("code")
    rows.append(dict(model=model, persona_id=pid, item=item, lang=lang, order=order,
                     jsd=jsd(real_dist(item, pid), g.proportion.to_numpy())))
per_order = pd.DataFrame(rows)
single = per_order.groupby(KEY).agg(jsd_single_mean=("jsd", "mean")).reset_index()
grid = grid.merge(single, on=KEY)

# 1. distance and order sensitivity (share_unreliable_rotations = rows with order_tv > 0.9)
dist = grid.groupby(["model", "item"]).agg(
    jsd_all_rotations=("jsd", "mean"),
    jsd_single_order_mean=("jsd_single_mean", "mean"),
    jsd_two_orders=("jsd_two_orders", "mean"),
    order_tv_all_rotations=("order_tv", "mean"),
    order_tv_two_orders=("order_tv_two_orders", "mean"),
    share_unreliable_rotations=("order_tv", lambda s: (s > 0.9).mean()),
).round(3).reset_index()
dist.to_csv(ROT / "summary_rotations_distance.csv", index=False)

# 2. position preference
pos = []
for (model, item), g in pl.groupby(["model", "item"]):
    n = g.n_options.iloc[0]
    pos.append(dict(model=model, item=item, uniform=round(1 / n, 3),
                    first_shown=round(g[g.position == 1].proportion.mean(), 3),
                    last_shown=round(g[g.position == n].proportion.mean(), 3)))
pd.DataFrame(pos).to_csv(ROT / "summary_rotations_position_bias.csv", index=False)

# 3. correlation across the 18 personas: all rotations vs two orders
for_corr = grid[grid.persona_id != "p00"].copy()
for_corr["model_mean"] = [
    (np.array([getattr(r, f"p_{c}") for c in QUESTIONS[r.item]["codes"]], float)
     @ np.arange(1, len(QUESTIONS[r.item]["codes"]) + 1)) / sum(getattr(r, f"p_{c}") for c in QUESTIONS[r.item]["codes"])
    for r in for_corr.itertuples(index=False)
]
for_corr = for_corr.merge(two[KEY + ["real_mean", "model_mean"]].rename(columns={"model_mean": "model_mean_two"}), on=KEY)
cor = []
for (model, item, lang), g in for_corr.groupby(["model", "item", "lang"]):
    def r_of(col):
        return pearsonr(g.real_mean, g[col])[0] if g[col].std() > 1e-9 else np.nan
    cor.append(dict(model=model, item=item, lang=lang,
                    pearson_all_rotations=round(r_of("model_mean"), 2),
                    pearson_two_orders=round(r_of("model_mean_two"), 2)))
pd.DataFrame(cor).to_csv(ROT / "summary_rotations_correlation.csv", index=False)

# 4. persona gain with all rotations
pgain = []
for (model, item, lang), g in grid.groupby(["model", "item", "lang"]):
    cols = [f"p_{c}" for c in QUESTIONS[item]["codes"]]
    base = g[g.persona_id == "p00"][cols].to_numpy(float)[0]
    for r in g[g.persona_id != "p00"].itertuples(index=False):
        real = real_dist(item, r.persona_id)
        pgain.append(dict(model=model, item=item, lang=lang, persona_id=r.persona_id,
                          gain=jsd(real, base) - jsd(real, [getattr(r, c) for c in cols])))
pgain = pd.DataFrame(pgain).merge(personas[["persona_id", "religiosity"]], on="persona_id")
pgain.groupby(["item", "model", "lang", "religiosity"]).gain.mean().round(3).reset_index().to_csv(
    ROT / "summary_rotations_persona_gain.csv", index=False)

pd.set_option("display.width", 200)
print(dist.to_string(index=False))
print(pd.DataFrame(pos).to_string(index=False))
print(dist.groupby("model").share_unreliable_rotations.mean().round(2))
