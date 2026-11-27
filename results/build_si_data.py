"""
build_si_data.py
────────────────
Compute the data behind the Supplementary figures into si_figure_data.xlsx:
one sheet per Supplementary figure (FigS1 .. FigS6), holding the data tables of
that figure one below the other (title row, header, rows, then an empty row).
A table holds exactly what the panel draws; make_si_figs.py plots the tables
without further computation. Scoring code and the workbook writer come from
build_main_data.py.

Usage:   python3 build_si_data.py [--sheets figS1,figS2,...]
Output:  si_figure_data.xlsx
         python3 build_si_data.py --statistics writes si_statistics.xlsx, the
         complete statistics behind the figures together with the numbers
         reported in Supplementary Tables S9 and S10 and Supplementary Text S5.
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import numpy as np
import pandas as pd
import build_main_data as B


def sheet_similarity_error(gt_test):
    """Supplementary Fig. S6. Test-set MAE of the finetuned model by the similarity of
    the target scenario to the training set. The similarity of a test case is the
    highest cosine similarity between the description embedding of its scenario and
    those of the training scenarios of the same IAM family and region (the candidates
    of the same-family neighbours). The test cases are divided into fifths by this
    similarity. MAE is averaged over the trajectories of seen and of unseen scenarios
    in each fifth, with a bootstrap over cases for the 95% confidence intervals."""
    train = B.load_gt("AR6_R10sd_train70_ground_truth.xlsx")
    train["scenario"] = train.scenario.astype(str).str.strip()
    test = gt_test.copy()
    test["scenario"] = test.scenario.astype(str).str.strip()
    emb = B._scenario_desc_embeddings()
    m = test[["id", "variable"] + B.YEARS].merge(B._qwen_pred()[["id", "variable"] + B.YEARS], on=["id", "variable"],
                                                 how="left", suffixes=("_t", "_p"), validate="one_to_one")
    yt = m[[f"{y}_t" for y in B.YEARS]].to_numpy(float)
    yp = m[[f"{y}_p" for y in B.YEARS]].to_numpy(float)
    ok = np.isfinite(yt)
    m["mae"] = np.where(ok, np.abs(yt - np.where(np.isfinite(yp), yp, 0.0)), 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    c = m[ok.sum(1) > 0].groupby("id").mae.agg(mae_sum="sum", n_traj="size")
    c = c.join(test.drop_duplicates("id").set_index("id")[["region", "model_family", "scenario"]])
    pool = (train.drop_duplicates(["region", "model_family", "scenario"])
                 .groupby(["region", "model_family"]).scenario.apply(list).to_dict())
    c["similarity"] = [max(float(emb[r.scenario] @ emb[s]) for s in pool[(r.region, r.model_family)] if s != r.scenario)
                       for r in c.itertuples()]
    c["group"] = np.where(c.scenario.isin(set(train.scenario)), "Seen", "Unseen")
    c["fifth"], edges = pd.qcut(c.similarity, 5, labels=False, retbins=True)
    rng = np.random.default_rng(B.SEED)
    rows = []
    for (q, g), d in c.groupby(["fifth", "group"]):
        s, n = d.mae_sum.to_numpy(), d.n_traj.to_numpy()
        take = rng.integers(0, len(d), (B.B, len(d)))
        boot = s[take].sum(1) / n[take].sum(1)
        rows.append({"fifth": int(q) + 1, "similarity_min": float(edges[q]), "similarity_max": float(edges[q + 1]), "group": g,
                     "n_cases": len(d), "mae": s.sum() / n.sum(),
                     "mae_ci2.5": np.percentile(boot, 2.5), "mae_ci97.5": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows).round(4)


# complete statistics per block; the figure blocks below are reduced from them
SI_STAT_BUILDERS = {
    # ── Supplementary Fig. S1: hyper-parameter selection on the validation set ──
    "figS1_knn_sweep":            ("knn",    lambda c: B.sheet3()),
    "figS1_cvae_sweep":           ("cvae",   lambda c: B.sheet2(c["gt_val"])),
    "figS1_ft9b_lr_val":          ("ft9b",   lambda c: B.sheet4(c["gt_val"])),
    # ── Supplementary Fig. S2: test accuracy of the finetuned model by region ──
    "figS2_region_metrics":       ("region", lambda c: B.sheet_region(c["gt_test"])),
    "figS2_reference_all_test":   ("s2ref",  lambda c: B.sheet7().query("group == 'ALL test'").reset_index(drop=True)),
    # ── Supplementary Fig. S3: scenario coverage (same data as Fig. 4a) ───────
    "figS3_scenario_coverage":    ("s3cov",  lambda c: B.sheet_coverage()),
    # ── Supplementary Fig. S4: distributions in 2050 and 2100 ────────────────
    "figS4_box_quartiles":        ("s4box",  lambda c: B.sheet_box_quartiles(c["gt_test"])),
    # ── Supplementary Fig. S5: error by year and all decadal values ──────────
    "figS5_error_by_year":        ("s5year", lambda c: B.sheet_error_by_year(c["gt_test"])),
    "figS5_test_trajectories":    ("s5val",  lambda c: B._test_pairs(c["gt_test"])),
    "figS5_all_values":           ("s5val",  lambda c: B.sheet_all_values(c["gt_test"])),
    # ── Supplementary Fig. S6: error by similarity to the training set ───────
    "figS6_similarity_error":     ("s6sim",  lambda c: sheet_similarity_error(c["gt_test"])),
    # ── numbers reported in the Supplementary tables and text ────────────────
    "consistency_checks": ("cons",   lambda c: B.sheet_constraints(c["gt_test"])),
    "cost_time":         ("cost",   lambda c: B.sheet6()),
    "neighbour_statistics":      ("nbr",    lambda c: B.sheet1b()),
}

def _s(c, name):
    return B._memo(c, name, SI_STAT_BUILDERS)

def figS1_knn(c):
    d = _s(c, "figS1_knn_sweep").copy()
    d[["k", "weights", "alpha"]] = d.config.str.extract(r"k(\d+)_(\w+)_a([0-9.]+)")
    d["k"] = d.k.astype(int); d["alpha"] = d.alpha.astype(float)
    d["selected"] = d.mae.eq(d.mae.min()) & (d.index == d.index[0])     # rows are sorted by MAE
    return d[["weights", "k", "alpha", "mae", "selected"]]

def figS1_cvae(c):
    d = _s(c, "figS1_cvae_sweep").copy()
    d["learning_rate"] = d.config.str.extract(r"lr([0-9.e-]+)_")[0].astype(float)
    d["hidden_size"] = d.config.str.extract(r"hid(\d+)")[0].astype(int)
    return d[["learning_rate", "hidden_size", "mae"]]

FT_LR = {"9b_lr2e-4": 2e-4, "9b_lr5e-4": 5e-4, "9b_lr1e-3": 1e-3}

def figS1_ft(c):
    d = _s(c, "figS1_ft9b_lr_val").copy(); d["learning_rate"] = d.config.map(FT_LR)
    return d.sort_values("learning_rate")[["learning_rate", "mae", "ci2.5", "ci97.5"]].reset_index(drop=True)

def figS3_coverage(c):
    d = _s(c, "figS3_scenario_coverage")
    return d[d.level.isin(["dimension", "family"])][["level", "dimension", "model_family", "n_scenarios"]].reset_index(drop=True)

def figS5_year(c):
    d = _s(c, "figS5_error_by_year"); d = d[d.method.eq(B.TEST_PREDS_QWEN)]
    return d[["year", "mae", "mae_ci2.5", "mae_ci97.5", "smape_%", "smape_ci2.5", "smape_ci97.5"]].reset_index(drop=True)

def _density(c):
    """Panel b: hexagonal bin counts of all decadal values, computed once per run."""
    if "_density" not in c: c["_density"] = B.value_density(_s(c, "figS5_test_trajectories"))
    return c["_density"]

SI_BUILDERS = {
    "figS1_knn_sweep":            ("figS1", figS1_knn),
    "figS1_cvae_sweep":           ("figS1", figS1_cvae),
    "figS1_ft9b_lr_val":          ("figS1", figS1_ft),
    "figS2_region_metrics":       ("figS2", lambda c: _s(c, "figS2_region_metrics")[["region", "mae", "smape_%"]]),
    "figS2_reference_all_test":   ("figS2", lambda c: _s(c, "figS2_reference_all_test")[["mae", "smape_%"]]),
    "figS3_scenario_coverage":    ("figS3", figS3_coverage),
    "figS4_box_quartiles":        ("figS4", lambda c: _s(c, "figS4_box_quartiles").drop(columns=["n_cases"])),
    "figS5_error_by_year":        ("figS5", figS5_year),
    "figS5_value_density":        ("figS5", lambda c: _density(c)[0]),
    "figS5_value_density_grid":   ("figS5", lambda c: _density(c)[1]),
    "figS6_similarity_error":     ("figS6", lambda c: _s(c, "figS6_similarity_error").drop(columns="n_cases")),
}
SI_TITLES = {   # block -> title row of its table in the workbook
    "figS1_knn_sweep":          "Supplementary Fig. S1a and b. Validation MAE of the KNN baseline for each k and α under uniform and similarity weights. The selected setting is marked.",
    "figS1_cvae_sweep":         "Supplementary Fig. S1c. Validation MAE of the cVAE baseline for each learning rate and hidden size.",
    "figS1_ft9b_lr_val":        "Supplementary Fig. S1d. Validation MAE of the finetuned model for each learning rate, with bootstrap 95% confidence intervals.",
    "figS2_region_metrics":     "Supplementary Fig. S2a and b. Test-set MAE and sMAPE of the finetuned model for each R10 region.",
    "figS2_reference_all_test": "Supplementary Fig. S2a and b. Test-set MAE and sMAPE over all cases, drawn as the dashed reference lines.",
    "figS3_scenario_coverage":  "Supplementary Fig. S3a and b. Number of scenarios for each design dimension and for each IAM family.",
    "figS4_box_quartiles":      "Supplementary Fig. S4a and b. Box statistics of the 2050 and 2100 values of all 22 variables, for AR6 and synthetic trajectories. Values below 0.01 EJ yr⁻¹ were set to 0.01 EJ yr⁻¹.",
    "figS5_error_by_year":      "Supplementary Fig. S5a. Test-set MAE and sMAPE of the finetuned model in each year, with bootstrap 95% confidence intervals.",
    "figS5_value_density":      "Supplementary Fig. S5b. Number of decadal values in each hexagonal bin. Bin centres are given as the base-10 logarithm of the value in EJ yr⁻¹ plus 0.01.",
    "figS5_value_density_grid": "Supplementary Fig. S5b. Hexagonal grid of the density panel.",
    "figS6_similarity_error":   "Supplementary Fig. S6. Test-set MAE of the finetuned model for seen and unseen scenarios in each fifth of the test cases by similarity to the closest same-family scenario in the training set, with bootstrap 95% confidence intervals.",
}
SI_STAT_LAYOUT = {   # sheet -> [(block, where it is reported, description)]
    "FigS1": [("figS1_knn_sweep", "a, b", ""), ("figS1_cvae_sweep", "c", ""), ("figS1_ft9b_lr_val", "d", "")],
    "FigS2": [("figS2_region_metrics", "a, b", ""), ("figS2_reference_all_test", "a, b", "")],
    "FigS3": [("figS3_scenario_coverage", "a, b", "")],
    "FigS4": [("figS4_box_quartiles", "a, b", "")],
    "FigS5": [("figS5_error_by_year", "a", ""), ("figS5_test_trajectories", "b", ""), ("figS5_all_values", "b", "")],
    "FigS6": [("figS6_similarity_error", "", "")],
    "Tables": [("consistency_checks", "Table S9", "sectoral consistency checks on the generated trajectories"),
               ("cost_time", "Table S10", "run time and cost per method"),
               ("neighbour_statistics", "Text S5", "neighbour availability in the retrieval step")],
}
SI_XLSX = _HERE / "si_figure_data.xlsx"
SI_STAT_XLSX = _HERE / "si_statistics.xlsx"

if __name__ == "__main__":
    args = B._parse(SI_BUILDERS, "build si_figure_data.xlsx (one sheet per Supplementary figure, only the data drawn)")
    want = set(args.sheets.split(",")) if args.sheets else None
    if args.statistics: B.build_workbook(SI_STAT_XLSX, SI_STAT_BUILDERS, B.statistics_layout(SI_STAT_LAYOUT), want, label="SI statistics")
    else:
        from make_si_figs import SI_BLOCKS
        B.build_workbook(SI_XLSX, SI_BUILDERS, B.figure_layout(SI_BLOCKS, SI_TITLES), want, label="SI")
