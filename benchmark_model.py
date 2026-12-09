"""Check + benchmark for STHD/model.py on simulated VisiumHD-like data with ground truth.

    python benchmark_model.py                 # equivalence vs original + speed + accuracy
    python benchmark_model.py --side 300      # bigger patch (skips the slow original)

Simulation: Voronoi "cells" (~5 spots wide) on a 2um grid, cell types drawn from
tissue regions, 98 types in families of similar profiles, Poisson counts with
10% ambient contamination. It is NOT real data: it ranks settings, it does not
replace validation on the colon sample.
"""

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from time import time

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from STHD import model, sthdio


def simulate(side=100, Z=98, Y=4618, depth=4.0, ambient=0.1, seed=0):
    rng = np.random.default_rng(seed)
    # reference: families of similar cell types
    n_fam = 12
    fam = rng.integers(0, n_fam, Z)
    base = rng.normal(0, 2, Y)
    fam_eff = rng.normal(0, 1.0, (n_fam, Y))
    ct_eff = rng.normal(0, 0.5, (Z, Y)) * (rng.random((Z, Y)) < 0.2)
    lam = np.exp(base + fam_eff[fam] + ct_eff)
    lam /= lam.sum(1, keepdims=True)

    # space: spots -> cells (Voronoi) -> tissue regions, each with a few cell types
    rr, cc = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    xy = np.c_[cc.ravel(), rr.ravel()].astype(float)
    n_cell = side * side // 25
    cell_xy = rng.random((n_cell, 2)) * side
    cell = cKDTree(cell_xy).query(xy)[1]
    n_reg = 8
    reg = cKDTree(rng.random((n_reg, 2)) * side).query(cell_xy)[1]
    reg_types = np.stack([rng.choice(Z, 6, replace=False) for _ in range(n_reg)])
    cell_type = reg_types[reg, rng.integers(0, 6, n_cell)]
    truth = cell_type[cell]

    D = rng.gamma(2.0, depth / 2.0, side * side)
    amb = ambient * lam.mean(0)
    N = sp.vstack(  # chunked: the dense spot x gene matrix does not fit for big patches
        [
            sp.csr_matrix(
                rng.poisson(
                    D[i : i + 5000, None] * ((1 - ambient) * lam[truth[i : i + 5000]] + amb)
                ).astype("float32")
            )
            for i in range(0, side * side, 5000)
        ],
        format="csr",
    )

    genes = [f"g{i}" for i in range(Y)]
    cts = [f"ct{i}" for i in range(Z)]
    adata = anndata.AnnData(
        N,
        obs=pd.DataFrame(
            {"array_row": rr.ravel(), "array_col": cc.ravel()},
            index=[f"s{i}" for i in range(side * side)],
        ),
        var=pd.DataFrame(index=genes),
        obsm={"spatial": xy},
    )
    ref = pd.DataFrame(lam.T, index=genes, columns=cts)
    sthd = sthdio.STHD(adata, None, None, "preload")
    sthd.match_refscrna(ref, cutgene=True)
    return sthd, truth


def run(mod, sthd, n_iter=23, beta=0.1, warm=False, **kw):
    """Returns P, seconds for prepare_constants, seconds for train."""
    t0 = time()
    const = mod.prepare_constants(sthd)
    t1 = time()
    X, Y, Z, F = const[:4]
    w = mod.prepare_training_weights(X, Y, Z, F) if warm else mod.prepare_training_weights(X, Y, Z)
    if mod is model:
        kw["verbose"] = False
        kw.setdefault("entropy", 0.0)  # configs name the entropy explicitly
        kw.setdefault("epsilon", 1e-8)  # paper value, for the equivalence check
    mod.train(n_iter, 1, beta, const, w, **kw)
    return w[2], t1 - t0, time() - t1


def score(P, truth, mapcut=0.8):
    pred = P.argmax(1)
    conf = P.max(1)
    keep = conf >= mapcut
    return {
        "acc_all": (pred == truth).mean(),  # argmax accuracy over every spot
        "assigned": keep.mean(),  # fraction not 'ambiguous'
        "acc_assigned": (pred == truth)[keep].mean() if keep.any() else np.nan,
        "correct_assigned": ((pred == truth) & keep).mean(),  # the number to maximize
        "calib_gap": conf.mean() - (pred == truth).mean(),  # >0 = overconfident
    }


def load_original():
    """The upstream model.py from git HEAD, for comparison."""
    src = subprocess.run(
        ["git", "show", "HEAD:STHD/model.py"], capture_output=True, text=True, check=True
    ).stdout
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    f.write(src)
    f.close()
    spec = importlib.util.spec_from_file_location("model_orig", f.name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=100)
    ap.add_argument("--depth", type=float, nargs="+", default=[2.0, 5.0, 15.0])
    ap.add_argument("--no_orig", action="store_true")
    a = ap.parse_args()

    sthd, truth = simulate(a.side, depth=a.depth[0])
    run(model, sthd, n_iter=2)  # jit warm-up
    P, tc, tt = run(model, sthd)
    print(f"[new ] spots={len(truth)} prepare={tc:.2f}s train(23 it)={tt:.2f}s")

    if not a.no_orig and a.side <= 120:
        orig = load_original()
        small, _ = simulate(20, depth=a.depth[0])
        with open("/dev/null", "w") as devnull:
            out, sys.stdout = sys.stdout, devnull
            try:
                run(orig, small, n_iter=2)  # jit warm-up
                P0, tc0, tt0 = run(orig, sthd)
            finally:
                sys.stdout = out
        print(f"[orig] spots={len(truth)} prepare={tc0:.2f}s train(23 it)={tt0:.2f}s")
        print(f"speedup: prepare x{tc0 / tc:.0f}, train x{tt0 / tt:.0f}")
        dP = np.abs(P - P0).max()
        agree = (P.argmax(1) == P0.argmax(1)).mean()
        print(f"equivalence: max|dP|={dP:.2e}, argmax agreement={agree:.4f}")
        assert agree > 0.999 and dP < 0.05, "new model diverges from the original"

    configs = {
        "paper (23it, beta .1)": dict(),
        "paper, 100it, beta .05": dict(n_iter=100, beta=0.05),
        "entropy=1, 23it": dict(entropy=1.0),
        "entropy=1, 50it": dict(entropy=1.0, n_iter=50),
        "entropy=1, 100it": dict(entropy=1.0, n_iter=100),
        "no neighbors: softmax(F)": dict(entropy=1.0, warm=True, n_iter=1, beta=0.0),
    }
    rows = []
    for depth in a.depth:
        sthd, truth = simulate(a.side, depth=depth, seed=1)
        for name, kw in configs.items():
            P, _, tt = run(model, sthd, **kw)
            rows.append({"depth": depth, "config": name, "train_s": tt, **score(P, truth)})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
