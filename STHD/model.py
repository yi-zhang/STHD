"""STHD model: per-spot cell type probabilities P[a,t] = softmax(W[a,t]),
trained with ADAM to minimize  -LL + beta * CE.

Example:
    X, Y, Z, F, Acsr_row, Acsr_col = model.prepare_constants(sthd_data)
    weights = model.prepare_training_weights(X, Y, Z)
    metrics = model.train(50, 1, 0.1, (X, Y, Z, F, Acsr_row, Acsr_col), weights)
    P = weights[2]

Same math as the original implementation, restructured:
  * F is a sparse matmul (no dense spot x gene matrix, no X*Z*Y loop).
  * the gradients are O(X * neighbors * Z) instead of O(X * neighbors * Z^2):
    the inner sum over cell types does not depend on the outer cell type.
  * one fused parallel pass per iteration; log P comes from a log-softmax,
    so it cannot overflow / hit log(0).
Changes to the model (all off = the paper model; see train.train for defaults):
  * ambient: each spot is (1-ambient) its cell type + ambient the patch-wide
    profile. Absorbs lateral diffusion / background reads.
  * gene_factor + platform_factor(): per-gene platform correction of the
    scRNA-seq reference, re-estimated from the data.
  * entropy > 0 adds entropy * H(P) to the objective (fewer, more reliable calls).
  * prepare_training_weights(..., F=F) warm-starts W at that posterior.
"""

import numpy as np
import scipy.sparse as sp
import squidpy as sq
from numba import njit, prange


def _counts(sthd_data):
    N = sp.csr_matrix(sthd_data.adata.X)  # [X,Y] (a,g) reads per spot per gene
    n = np.asarray(N.sum(axis=1)).ravel().astype("float64")
    ng = np.asarray(N.sum(axis=0)).ravel().astype("float64") + 1e-3  # gene totals
    return N, n, n + 0.1, ng  # D = n + 0.1: spot depth, 0.1 to prevent explod


def _profiles(sthd_data, ambient, gene_factor, ng):
    """[Z,Y] expected gene fractions per cell type.

    ambient=0 and gene_factor=None: the reference as is (paper model).
    gene_factor: per-gene platform factor (reference is scRNA-seq, data is not).
    ambient: every spot is (1-ambient) its cell type + ambient the patch-wide
    profile, which absorbs lateral diffusion / background reads.
    """
    prof = np.asarray(sthd_data.lambda_cell_type_by_gene_matrix, dtype="float64")
    if ambient == 0 and gene_factor is None:
        return prof
    if gene_factor is not None:
        prof = prof * gene_factor
    prof = prof / prof.sum(axis=1, keepdims=True)
    return (1 - ambient) * prof + ambient * ng / ng.sum()


def loglik(sthd_data, ambient=0.0, gene_factor=None):
    """F[a,t] = sum_g N[a,g] * log(D[a] * prof[t,g]) - D[a] * prof[t,g]"""
    N, n, D, ng = _counts(sthd_data)
    prof = _profiles(sthd_data, ambient, gene_factor, ng)
    F = N @ np.log(prof).T
    F += (n * np.log(D))[:, None]
    F -= np.outer(D, prof.sum(axis=1))
    return np.ascontiguousarray(F, dtype="float32")


def platform_factor(sthd_data, P, ambient=0.0, gene_factor=None):
    """Re-estimate the per-gene platform factor given cell type probabilities P:
    observed gene total / gene total expected from P and the current profiles.
    """
    N, n, D, ng = _counts(sthd_data)
    prof = _profiles(sthd_data, ambient, gene_factor, ng)
    expected = (D[:, None] * P).sum(axis=0) @ prof + 1e-3
    old = 1.0 if gene_factor is None else gene_factor
    return np.clip(old * ng / expected, 1e-3, 1e3)


def prepare_constants(sthd_data, ambient=0.0, gene_factor=None):
    adata = sthd_data.adata
    X, Y = adata.shape  # n of spot, n of gene (filtered)
    Z = sthd_data.lambda_cell_type_by_gene_matrix.shape[0]  # n of cell type
    F = loglik(sthd_data, ambient, gene_factor)

    # get neighbor adjacency matrix (must be symmetric)
    sq.gr.spatial_neighbors(
        adata, spatial_key="spatial", coord_type="grid", n_neighs=4, n_rings=2
    )
    A_csr = adata.obsp["spatial_connectivities"]  # [X, X]
    return X, Y, Z, F, A_csr.indptr, A_csr.indices


def prepare_training_weights(X, Y, Z, F=None):
    """F=None: uniform init (original). F given: warm start at softmax(F)."""
    if F is None:
        W = np.ones([X, Z], dtype="float32")
    else:
        W = (F - F.max(axis=1, keepdims=True)).astype("float32")
    logP = np.zeros([X, Z], dtype="float32")  # was eW
    P = np.zeros([X, Z], dtype="float32")
    m = np.zeros([X, Z], dtype="float32")
    v = np.zeros([X, Z], dtype="float32")
    unused = np.zeros(0, dtype="float32")  # was Phi, ll_wat, ce_wat; kept for API
    return W, logP, P, unused, unused, unused, m, v


def early_stop_criteria(metrics, beta, n=5, threshold=0.01):
    if len(metrics) < n:
        return False
    metrics_check = metrics[-n:]
    ll = [i[0] for i in metrics_check]
    ll_ratio = (max(ll) - min(ll)) / np.abs(ll[-1])
    if beta == 0:
        ce_ratio = 0  # in this case we won't check ce for early stopping
    else:
        ce = [i[1] for i in metrics_check]
        ce_ratio = (max(ce) - min(ce)) / np.abs(ce[-1])
    return (ll_ratio < threshold) and (ce_ratio < threshold)


def early_stop_criteria_2(metrics, beta, n=10, threshold=0.01):
    if len(metrics) < n:
        return False
    loss = [-i[0] + beta * i[1] for i in metrics[-n:]]
    return (max(loss) - min(loss)) / np.abs(loss[-1]) < threshold


def train(
    n_iter,
    step_size,
    beta,
    constants,
    weights,
    early_stop=False,
    beta1=0.9,
    beta2=0.999,
    epsilon=None,
    entropy=0.0,
    verbose=True,
    device="cpu",
):
    """device="cpu": numba threads. device="cuda": same update in torch on GPU.

    epsilon: Adam epsilon. The gradient is divided by the number of spots X, so a
    fixed epsilon damps large patches more than small ones. None (default) uses
    0.02 / X, the same damping at every patch size. The paper used 1e-8.
    """
    if epsilon is None:
        epsilon = 0.02 / constants[0]
    if device != "cpu":
        return _train_torch(
            n_iter, step_size, beta, constants, weights, early_stop,
            beta1, beta2, epsilon, entropy, verbose, device,
        )  # fmt: skip
    X, Y, Z, F, Acsr_row, Acsr_col = constants
    W, logP, P, _, _, _, m, v = weights

    metrics = []
    for i in range(n_iter):
        _softmax(W, P, logP)
        ll, ce = _adam_step(
            W, P, logP, F, Acsr_row, Acsr_col, m, v, beta, entropy,
            beta1, beta2, 1 - beta1 ** (i + 1), 1 - beta2 ** (i + 1),
            step_size, epsilon,
        )  # fmt: skip
        metrics.append((ll, ce))
        if verbose:
            print(i, -ll + beta * ce, ll, ce)
        if early_stop and early_stop_criteria_2(metrics, beta):
            break
    return metrics


def _train_torch(
    n_iter, step_size, beta, constants, weights, early_stop,
    beta1, beta2, epsilon, entropy, verbose, device,
):  # fmt: skip
    """Same step as _softmax + _adam_step, on a torch device.

    Writes the result back into the numpy W and P in `weights`.
    ponytail: needs ~8 float32 [X, Z] arrays on the GPU (3 GB per million spots
    at Z=98); patchify if the sample does not fit.
    """
    import torch

    X, Y, Z, F, Acsr_row, Acsr_col = constants
    W_np, P_np = weights[0], weights[2]
    F = torch.as_tensor(F, device=device)
    W = torch.as_tensor(W_np, device=device)
    row = torch.as_tensor(np.asarray(Acsr_row), dtype=torch.int64, device=device)
    col = torch.as_tensor(np.asarray(Acsr_col), dtype=torch.int64, device=device)
    A = torch.sparse_csr_tensor(
        row, col, torch.ones(len(col), device=device), size=(X, X)
    )
    nn = (row[1:] - row[:-1]).to(W.dtype)[:, None]
    m = torch.zeros_like(W)
    v = torch.zeros_like(W)

    metrics = []
    for i in range(n_iter):
        logP = torch.log_softmax(W, dim=1)
        P = logP.exp()
        L = A @ logP  # sum over neighbors of log P
        S = A @ P  # sum over neighbors of P
        pf = (P * F).sum(1, keepdim=True)
        ph = (P * logP).sum(1, keepdim=True)
        pl = (P * L).sum(1, keepdim=True)
        ll_wat = P * (F - entropy * logP - (pf - entropy * ph))
        ce_wat = -P * (L - pl) - (S - nn * P)
        g = (-ll_wat + beta * ce_wat) / X
        m.mul_(beta1).add_(g, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        c1, c2 = 1 - beta1 ** (i + 1), 1 - beta2 ** (i + 1)
        W -= step_size * (m / c1) / ((v / c2).sqrt() + epsilon)
        ll, ce = pf.mean().item(), -pl.mean().item()
        metrics.append((ll, ce))
        if verbose:
            print(i, -ll + beta * ce, ll, ce)
        if early_stop and early_stop_criteria_2(metrics, beta):
            break
    W_np[:] = W.cpu().numpy()
    P_np[:] = P.cpu().numpy()
    return metrics


@njit(parallel=True, fastmath=True)
def _softmax(W, P, logP):
    X, Z = W.shape
    for a in prange(X):
        mx = W[a, 0]
        for t in range(1, Z):
            mx = max(mx, W[a, t])
        s = 0.0
        for t in range(Z):
            e = np.exp(W[a, t] - mx)
            P[a, t] = e
            s += e
        ls = mx + np.log(s)
        for t in range(Z):
            P[a, t] /= s
            logP[a, t] = W[a, t] - ls


@njit(parallel=True, fastmath=True)
def _adam_step(
    W, P, logP, F, Acsr_row, Acsr_col, m, v, beta, entropy,
    beta1, beta2, c1, c2, alpha, epsilon,
):  # fmt: skip
    """One ADAM step on W from the gradient at (P, logP). Returns (ll, ce) at P.

    Relies on the adjacency being symmetric: neighbors of a are also the spots
    that have a as neighbor.
    """
    X, Z = W.shape
    ll = 0.0
    ce = 0.0
    for a in prange(X):
        L = np.zeros(Z, dtype=np.float32)  # sum over neighbors of log P
        S = np.zeros(Z, dtype=np.float32)  # sum over neighbors of P
        start, end = Acsr_row[a], Acsr_row[a + 1]
        for k in range(start, end):
            j = Acsr_col[k]
            for t in range(Z):
                L[t] += logP[j, t]
                S[t] += P[j, t]
        nn = end - start

        pf = 0.0  # sum_t P * F
        ph = 0.0  # sum_t P * log P
        pl = 0.0  # sum_t P * L
        for t in range(Z):
            pf += P[a, t] * F[a, t]
            ph += P[a, t] * logP[a, t]
            pl += P[a, t] * L[t]
        ll += pf
        ce -= pl
        fbar = pf - entropy * ph

        for t in range(Z):
            p = P[a, t]
            ll_wat = p * (F[a, t] - entropy * logP[a, t] - fbar)
            ce_wat = -p * (L[t] - pl) - (S[t] - nn * p)
            g = (-ll_wat + beta * ce_wat) / X
            m[a, t] = m[a, t] * beta1 + (1 - beta1) * g
            v[a, t] = v[a, t] * beta2 + (1 - beta2) * g * g
            W[a, t] -= alpha * (m[a, t] / c1) / ((v[a, t] / c2) ** 0.5 + epsilon)
    return ll / X, ce / X
