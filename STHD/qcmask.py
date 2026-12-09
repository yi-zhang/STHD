## low neighbor count detection to mask some spots with local continuous low count in neighbors.
import matplotlib.pyplot as plt
import numpy as np
import squidpy as sq
from numba import njit
from scipy import sparse


def grid_neighbors(adata, n_rings):
    """Ring distance (1..n_rings) between spots, 4-connected array grid, as CSR.

    Same matrix as squidpy's spatial_neighbors(coord_type="grid", n_neighs=4,
    n_rings=n_rings) "spatial_distances" (ring k = k steps through existing spots),
    built from array_row/array_col instead of a kNN search; ~50x faster on a patch.
    """
    obs = adata.obs
    if "array_row" not in obs or "array_col" not in obs:  # not a Visium grid
        sq.gr.spatial_neighbors(
            adata, spatial_key="spatial", coord_type="grid", n_neighs=4, n_rings=n_rings
        )
        return adata.obsp["spatial_distances"]
    r = obs["array_row"].to_numpy().astype(np.int64)
    c = obs["array_col"].to_numpy().astype(np.int64)
    N = len(r)
    width = c.max() - c.min() + 2  # +1 spare column: c +- 1 never wraps to another row
    key = (r - r.min()) * width + (c - c.min())
    order = np.argsort(key)
    skey = key[order]
    rows, cols = [np.arange(N)], [np.arange(N)]  # diagonal, removed at the end
    for d in (1, -1, width, -width):
        pos = np.minimum(np.searchsorted(skey, key + d), N - 1)
        hit = skey[pos] == key + d
        rows.append(np.nonzero(hit)[0])
        cols.append(order[pos[hit]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    res, walk = adj, adj
    for ring in range(2, n_rings + 1):
        walk = walk @ adj
        walk.data[:] = 1.0
        walk = walk - walk.multiply(res.astype(bool))  # keep spots not reached before
        walk.eliminate_zeros()
        walk.data[:] = ring
        res = res + walk
    res = res - sparse.identity(N, format="csr")
    res.eliminate_zeros()
    res.sort_indices()
    return res


def background_detector(
    adata, layer=None, threshold=50, n_neighs=4, n_rings=4, coord_type="grid"
):
    """Compute neighbor using spatial, default n_neighs =4, n_rings=2
    Add columns in adata.obs: 'neighbor_agg_counts', 'neighbor_agg_log_counts', 'low_count_region'
    Params
    ----------
    adata: scanpy obj with spatial coords
    threshold
        low count filter thresold. e.g. 50 cutoff for aggregated neighbor counts
    layer
        layer in adata used for neighbor counter filtering. should be the layer with raw counts. e.g. layer='count', defaul: adata.X
    n_rings = 2
        # number of rings to check on neighbors
    n_neighs
        For square shape, n_neighs=4. and coord_type = 'grid'
    coord_type
        For square shape, n_neighs=4. and coord_type = 'grid'

    """
    if layer == "count":
        adataX = adata.layers["count"]
    else:
        adataX = adata.X
    X = adata.obs.shape[0]  # n of spot
    D_raw = np.squeeze(
        np.asarray(adataX.sum(axis=1))
    )  # [X] per spot counts. IMPORTANT: DO NOT use .to_df - slow
    # print(D_raw[:10])
    p_background = D_raw.copy()
    if coord_type == "grid" and n_neighs == 4:
        A_csr = grid_neighbors(adata, n_rings)  # [X, X]
    else:
        sq.gr.spatial_neighbors(
            adata,
            spatial_key="spatial",
            coord_type=coord_type,
            n_neighs=n_neighs,
            n_rings=n_rings,
        )
        A_csr = adata.obsp["spatial_distances"]  # [X, X]
    Acsr_row = A_csr.indptr
    Acsr_col = A_csr.indices
    Acsr_val = A_csr.data
    aggregate_neighbor(D_raw, p_background, Acsr_row, Acsr_col, Acsr_val, X)
    adata.obs["neighbor_agg_counts"] = p_background
    adata.obs["neighbor_agg_log_counts"] = np.log(p_background + 1)
    adata.obs["low_count_region"] = (p_background < threshold).astype(int)
    return adata


def visualize_background(sthdata):
    x1, y1, x2, y2 = sthdata.get_sequencing_data_region()
    f, ax = plt.subplots(2, 2, figsize=(15, 15))
    # histogram
    _ = ax[0, 0].hist(
        sthdata.adata.obs["neighbor_agg_counts"],
        bins=500,
    )
    ax[0, 0].set_xlim([-10, 300])
    ax[0, 0].set_title("aggregated neighbor coutns")
    # neighbor agg log counts
    sq.pl.spatial_scatter(
        sthdata.adata,
        color=["neighbor_agg_log_counts"],
        crop_coord=[(x1, y1, x2, y2)],
        # shape='square',
        legend_fontsize=6,
        ax=ax[0, 1],
    )
    #
    img = sthdata.load_img()
    img_crop = sthdata.crop_img(img, x1, y1, x2, y2)
    ax[1, 0].imshow(img_crop)
    # islowcount
    sq.pl.spatial_scatter(
        sthdata.adata,
        color=["low_count_region"],
        crop_coord=[(x1, y1, x2, y2)],
        legend_fontsize=6,
        ax=ax[1, 1],
    )


def filter_background(
    sthdata,
    threshold=50,
    n_neighs=4,
    n_rings=4,
    coord_type="grid",
    low_cts_col="low_count_region",
    inplace=False,
):
    """Filter out low neighbor count barcodes, and return filtered sthd
    Params
    ----------
    sthdata
        STHD obj
    threshold
        low count filter thresold. e.g. 100 cutoff for aggregated neighbor counts
    n_rings = 2
        # number of rings to check on neighbors
    n_neighs
        For square shape, n_neighs=4. and coord_type = 'grid'
    coord_type
        For square shape, n_neighs=4. and coord_type = 'grid'
    low_cts_col
        column to record whether a barcode is in low count
    #neighbor_cts_col
    #    column to record neighbor count aggregated
    inplace
        default False, assign True to save memory for full slide data
    """
    if inplace:
        sthdata_filtered = sthdata
    else:
        sthdata_filtered = sthdata.copy()
    sthdata_filtered.adata = background_detector(
        sthdata_filtered.adata,
        threshold=threshold,
        n_neighs=n_neighs,
        n_rings=n_rings,
        coord_type=coord_type,
    )
    before = sthdata_filtered.adata.shape[0]
    sthdata_filtered.adata = sthdata_filtered.adata[
        sthdata_filtered.adata.obs[low_cts_col] < 1
    ]
    after = sthdata_filtered.adata.shape[0]
    print(f"[Log] filtering background: {before} spots to {after} spots")
    return sthdata_filtered


@njit
def csr_obtain_column_val_for_row(row, column, val, i):
    # get row i's non-zero items' column index
    row_start = row[i]
    row_end = row[i + 1]
    column_indices = column[row_start:row_end]
    values = val[row_start:row_end]
    return column_indices, values


@njit
def aggregate_neighbor(D_raw, p_background, row, column, val, X):
    for a in range(X):
        neighbors, distances = csr_obtain_column_val_for_row(row, column, val, a)
        for i in range(len(neighbors)):
            neighbor = neighbors[i]
            distance = distances[i]
            p_background[a] += D_raw[neighbor] / (distance + 1)
