"""Redo the quantitative experiments of the STHD paper (Genome Biol 2025, 26:213)
with three variants and compare them:

  orig       original model.py (git HEAD), paper settings (23 iterations, beta 0.1)
  new@paper  rewritten code, paper settings (23 it, epsilon 1e-8) -> must match orig
  new        rewritten code, new defaults (50 it, epsilon 0.02 / spots)
  new+amb+plat  optional extras on: ambient 0.1, 2 platform rounds

Experiments (python reproduce_paper.py --exp sim diffusion real speed):
  sim        Fig 2i/j: 150x150 spots, 500 cells, 98 types, depth ~ Exp(47)
  diffusion  Fig S17: lateral molecular diffusion 0 / 10 / 30 / 50 %
  real       Fig 2a patch (crop10, 22,336 spots): agreement with the authors'
             stored predictions + held-out likelihood by count splitting
  speed      wall time on crop10

The simulation code is taken verbatim from the authors' notebook (cells 4, 15).
"""

import argparse
import contextlib
import io
import json
import os
from time import time
from typing import Dict, List, Tuple  # noqa: F401  (used by the notebook code)

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp
import squidpy as sq
from sklearn.metrics import roc_auc_score

from benchmark_model import load_original
from STHD import model, qcmask, refscrna, sthdio, train

DATA = os.environ.get("STHD_TESTDATA", "./testdata")  # the README test data folder
REFILE = f"{DATA}/crc_average_expr_genenorm_lambda_98ct_4618gs.txt"
CROP10 = f"{DATA}/crop10"
# the authors' simulation notebook (simulation_defusion.ipynb), not part of the repo
NOTEBOOK = os.environ.get("STHD_SIM_NOTEBOOK", f"{DATA}/simulation_defusion.ipynb")
OUT = "reproduce_results"

orig = None  # loaded lazily
PAPER = dict(n_iter=23, ambient=0.0, platform_rounds=0, epsilon=1e-8)
# name -> None (original code) or keyword arguments of train.train
VARIANTS = {"orig": None, "new@paper": PAPER, "new": dict(),
            "new+amb+plat": dict(ambient=0.1, platform_rounds=2)}  # fmt: skip
NO_NEIGHBOR = {"new@paper beta=0": dict(PAPER, beta=0.0), "new beta=0": dict(beta=0.0)}


def fit(sthd, variant, device="cpu"):
    """Returns P [spots, cell types] and total seconds (likelihood + neighbors + training)."""
    global orig
    t0 = time()
    with contextlib.redirect_stdout(io.StringIO()):
        if variant is None:
            orig = orig or load_original()
            const = orig.prepare_constants(sthd)
            w = orig.prepare_training_weights(*const[:3])
            orig.train(23, 1, 0.1, const, w)
            P = w[2]
        else:
            P = train.train(sthd, device=device, **variant)
    return P, time() - t0


# ---------------------------------------------------------------- simulation
def notebook_functions():
    """exec the authors' simulation / diffusion functions from their notebook."""
    cells = json.load(open(NOTEBOOK))["cells"]
    ns = dict(np=np, pd=pd, anndata=anndata, sq=sq, Tuple=Tuple, List=List, Dict=Dict,
              tqdm=lambda x, **k: x)  # fmt: skip
    for k in (4, 15):
        exec("".join(cells[k]["source"]), ns)
    return ns


def sim_reference(d_mean=47):
    """Notebook cell 12: per-cell-type depth ~ Exp(47), then normalized reference."""
    ref = refscrna.load_scrna_ref(REFILE)
    m = ref.values.T.copy() + 0.000001
    d = np.random.exponential(d_mean, size=m.shape[0])
    m = m * np.maximum(1, d)[:, None]
    return m, (m.T / m.sum(axis=1)).T  # count rates, normalized reference


def sim_sthd(adata, lam_norm):
    adata = adata.copy()
    adata.X = sp.csr_matrix(adata.X.astype("float32"))
    s = sthdio.STHD(adata, None, None, "preload")
    s.lambda_cell_type_by_gene_matrix = lam_norm
    return s


def score(P, truth, mapcut=0.8):
    pred, conf = P.argmax(1), P.max(1)
    keep = conf >= mapcut
    present = np.unique(truth)
    auc = np.mean([roc_auc_score(truth == t, P[:, t]) for t in present])
    return {
        "accuracy": ((pred == truth) & keep).mean(),  # paper's: ambiguous counts as wrong
        "acc_argmax": (pred == truth).mean(),
        "auc": auc,
        "retained": keep.mean(),  # % spots not ambiguous
        "acc_retained": (pred == truth)[keep].mean(),
    }


def exp_sim(reps, side=150, ncells=500, r_range=(1, 20), tag="sim"):
    nb = notebook_functions()
    rows = []
    for rep in range(reps):
        np.random.seed(rep)
        rates, lam_norm = sim_reference()
        Z = rates.shape[0]
        cells = nb["simulate_cells"](side, side, ncells, r_range, Z - 1)
        _, _, xg, yg, _, _, ct_mask = nb["simulate_spot_bin_cells"](side, side, cells, Z - 1)
        adata = nb["simulate_spot_expr_cells"](xg, yg, ct_mask, rates)
        truth = ct_mask.flatten().astype(int)
        variants = {**VARIANTS, **NO_NEIGHBOR}
        if rep >= 3:  # original code is slow; 3 replicates are enough to show it matches
            variants.pop("orig")
        for name, v in variants.items():
            P, _ = fit(sim_sthd(adata, lam_norm), v)
            rows.append({"rep": rep, "variant": name, **score(P, truth)})
            print(rows[-1], flush=True)
    return save(rows, tag, ["variant"])


def exp_diffusion(reps):
    nb = notebook_functions()
    rows = []
    for rep in range(reps):
        np.random.seed(42 + rep)
        rates, lam_norm = sim_reference()
        Z = rates.shape[0]
        cells = nb["simulate_cells"](50, 50, 5, (20, 30), Z - 1)
        _, _, xg, yg, _, _, ct_mask = nb["simulate_spot_bin_cells"](50, 50, cells, Z - 1)
        adata = nb["simulate_spot_expr_cells"](xg, yg, ct_mask, rates)
        truth = ct_mask.flatten().astype(int)
        for p in (0.0, 0.1, 0.3, 0.5):
            ad = nb["diffuse_adata"](adata, p=p) if p else adata
            for name, v in VARIANTS.items():
                if name == "orig" and rep:
                    continue
                P, _ = fit(sim_sthd(ad, lam_norm), v)
                rows.append({"rep": rep, "diffusion": p, "variant": name, **score(P, truth)})
                print(rows[-1], flush=True)
    return save(rows, "diffusion", ["diffusion", "variant"])


# ---------------------------------------------------------------- real patch
def load_crop10():
    """Same preprocessing as train.main: low-count filter, then match reference genes."""
    with contextlib.redirect_stdout(io.StringIO()):
        full = train.load_data(CROP10)
        full.adata = qcmask.background_detector(full.adata, threshold=51, n_neighs=4, n_rings=2)
        filt = qcmask.filter_background(full, threshold=51)
        filt, ref = train.sthdata_match_refgene(filt, REFILE)
    return full, filt, ref


def labels(P, barcodes, cts, all_barcodes, mapcut=0.8):
    lab = pd.Series("filtered", index=all_barcodes)
    ct = np.array(["p_ct_" + c for c in cts])[P.argmax(1)]
    ct[P.max(1) < mapcut] = "ambiguous"
    lab[barcodes] = ct
    return lab


def exp_real():
    full, filt, ref = load_crop10()
    paper = pd.read_table(f"{CROP10}/_pdata.tsv", index_col=0)["STHD_pred_ct"]
    paper = paper.reindex(full.adata.obs_names)
    print(f"crop10: {full.adata.n_obs} spots, {filt.adata.n_obs} after low-count filter")

    # count splitting: fit on half A of each spot's counts, score on the unseen half B
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(filt.adata.X)
    XA = X.copy()
    XA.data = rng.binomial(X.data.astype(int), 0.5).astype("float32")
    halves = []
    for Xh in (XA, X - XA):
        ad = filt.adata.copy()
        ad.X = sp.csr_matrix(Xh)
        s = sthdio.STHD(ad, None, None, "preload")
        s.lambda_cell_type_by_gene_matrix = filt.lambda_cell_type_by_gene_matrix
        halves.append(s)
    # two fixed yardsticks for the unseen half: original reference, and the reference
    # with the per-gene platform factor estimated on half A
    FB = model.loglik(halves[1])
    PA_new, _ = fit(halves[0], VARIANTS["new+amb+plat"])
    FB_corr = model.loglik(halves[1], 0.0, model.platform_factor(halves[0], PA_new))

    rows, labs = [], {}
    for name, v in VARIANTS.items():
        P, _ = fit(filt, v)
        lab = labels(P, filt.adata.obs_names, ref.columns, full.adata.obs_names)
        labs[name] = lab
        typed = (paper != "ambiguous") & (paper != "filtered") & (lab != "ambiguous") & (lab != "filtered")
        PA, _ = fit(halves[0], v)
        PB, _ = fit(halves[1], v)
        idx = np.arange(len(PA))
        rows.append({
            "variant": name,
            "same_label_as_paper_file": (lab == paper).mean(),
            "same_type_where_both_typed": (lab[typed] == paper[typed]).mean(),
            "pct_typed": 1 - lab.isin(["ambiguous", "filtered"]).mean(),
            "pct_ambiguous": (lab == "ambiguous").mean(),
            "n_types_called": lab[~lab.isin(["ambiguous", "filtered"])].nunique(),
            # held-out log-likelihood per spot of the unseen half under the top call (higher = better)
            "heldout_ll_original_ref": FB[idx, PA.argmax(1)].mean(),
            "heldout_ll_corrected_ref": FB_corr[idx, PA.argmax(1)].mean(),
            # same top call from two independent halves of the counts
            "agreement_between_halves": (PA.argmax(1) == PB.argmax(1)).mean(),
            "pct_typed_half_counts": (PA.max(1) >= 0.8).mean(),
        })  # fmt: skip
        print(rows[-1], flush=True)
    rows.append({"variant": "authors' file", "pct_typed": 1 - paper.isin(["ambiguous", "filtered"]).mean(),
                 "pct_ambiguous": (paper == "ambiguous").mean(),
                 "n_types_called": paper[~paper.isin(["ambiguous", "filtered"])].nunique()})  # fmt: skip
    pd.DataFrame(labs).assign(paper=paper).to_csv(f"{OUT}/real_crop10_labels.tsv", sep="\t")
    return save(rows, "real", None)


def exp_speed():
    import torch

    _, filt, _ = load_crop10()
    runs = {"orig": (None, "cpu"), "new@paper": (PAPER, "cpu"), "new": ({}, "cpu")}
    if torch.cuda.is_available():
        runs["new GPU " + torch.cuda.get_device_name(0)] = ({}, "cuda")
    rows = []
    fit(filt, dict(n_iter=2), "cpu")  # warm-up: numba compile
    for name, (v, dev) in runs.items():
        if dev == "cuda" or v is None:
            fit(filt, v, dev)  # warm-up: cuda init / original code's numba compile
        _, t = fit(filt, v, dev)
        rows.append({"variant": name, "spots": filt.adata.n_obs,
                     "threads": os.environ.get("NUMBA_NUM_THREADS"), "total_s": t})  # fmt: skip
        print(rows[-1], flush=True)
    return save(rows, "speed", None)


def save(rows, tag, by):
    os.makedirs(OUT, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n===== {tag} =====")
    if by:
        num = d.drop(columns=["rep"]).groupby(by, sort=False)
        print(num.mean().round(4).join(num.size().rename("n_rep")).to_string())
    else:
        print(d.round(4).T.to_string())
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["sim", "diffusion", "real", "speed"])
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    if "real" in a.exp:
        exp_real()
    if "speed" in a.exp:
        exp_speed()
    if "diffusion" in a.exp:
        exp_diffusion(min(a.reps, 5))
    if "sim" in a.exp:
        exp_sim(a.reps)
    if "sim_small" in a.exp:  # harder than the paper: cells 1-4 spots in radius
        exp_sim(a.reps, r_range=(1, 5), ncells=1500, tag="sim_small_cells")
