"""Split data into patches for prediction, or combine patched predictions into a single one.

# Spliting patches from a test large cropped data:
python3 patchify.py \
    --spatial_path ../testdata/crop10_large/adata.h5ad.gzip \
    --full_res_image_path ../testdata/crop10_large/fullresimg_path.json \
    --load_type crop \
    --dx 1500 \
    --dy 1500 \
    --scale_factor 0.07973422 \
    --refile ../testdata/crc_average_expr_genenorm_lambda_98ct_4618gs.txt \
    --save_path ../testdata/crop10_large_patchify \
    --mode split

# Spliting patches from the full-size original data:
python3 patchify.py \
    --spatial_path ../testdata/VisiumHD/square_002um/ \
    --counts_data filtered_feature_bc_matrix.h5 \
    --full_res_image_path ../testdata/VisiumHD/Visium_HD_Human_Colon_Cancer_tissue_image.btf \
    --load_type original \
    --dx 1500 \
    --dy 1500 \
    --scale_factor 0.07973422 \
    --refile ../testdata/crc_average_expr_genenorm_lambda_98ct_4618gs.txt \
    --save_path ../analysis/full_patchify \
    --mode split

# Combine predictions
python3 patchify.py \
    --refile ../testdata/crc_average_expr_genenorm_lambda_98ct_4618gs.txt \
    --save_path ../testdata/crop10_large_patchify \
    --mode combine
"""

import argparse
import multiprocessing
import os
import pathlib

import pandas as pd
from tqdm import tqdm
from STHD import sthdio, train


def _combine_patch(patch_dir):
    """Combine per-patch predictions; barcodes in several (overlapping) patches get
    the mean probability over the patches where they were not filtered (p = -1).
    """
    files = [os.path.join(patch_dir, f) for f in os.listdir(patch_dir)]
    print("[log] Loading patches")
    frames = [train.load_pdata(f) for f in tqdm(files)]
    columns = frames[0].columns.tolist()
    if any(f.columns.tolist() != columns for f in frames):
        raise ValueError("Patches have mismatched column names")
    if columns[:3] != ["x", "y", "STHD_pred_ct"]:
        raise ValueError("Patch column orders are not correct")
    data = pd.concat(frames).drop(columns="STHD_pred_ct")
    del frames

    print("[log] Process probabilities in each barcodes")
    dup = data.index.duplicated(keep=False)
    multi = data[dup]
    filtered = multi.iloc[:, -1] == -1
    all_filtered = filtered.groupby(level=0).transform("all")
    multi = multi[~filtered | all_filtered].groupby(level=0, sort=False).mean()
    return pd.concat([data[~dup], multi])


def _patchify(x1, y1, x2, y2, w, h, dw=10, dh=10):
    # (x1, y1, x2, y2): coordinate of the region to patchify
    # w: width of each path. x1, x2 is in width direction.
    # h: height of each path. y1, y2 is in height direction.
    # dw: overlap pixels in width direction
    # dh: overlap pixels in height direction
    print("Caution!! Patchify should be ran on non-cropped data only!")
    xs = list(range(x1, x2, w)) + [x2]
    ys = list(range(y1, y2, h)) + [y2]
    patches = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            patches.append([xs[i] - dw, ys[j] - dh, xs[i + 1] + dw, ys[j + 1] + dh])
    return patches


def patchify(sthd_data, save_path, x1, y1, x2, y2, dx, dy, scale_factor):
    allregion_path = f"{save_path}/all_region"
    patch_path = f"{save_path}/patches"

    pathlib.Path(allregion_path).mkdir(parents=True, exist_ok=True)
    pathlib.Path(patch_path).mkdir(parents=True, exist_ok=True)

    patches = _patchify(x1, y1, x2, y2, dx, dy)
    # cautious! The patch must contains sequensing data, otherwise it will return error.
    jobs = [(allregion_path, x1, x2, y1, y2, scale_factor)] + [
        (f"{patch_path}/{px1}_{py1}", px1, px2, py1, py2, scale_factor)
        for px1, py1, px2, py2 in patches
    ]
    global _FULL
    _FULL = sthd_data
    if "fork" in multiprocessing.get_all_start_methods():
        # crop + gzip-save is single threaded: one forked worker per patch
        ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
        with multiprocessing.get_context("fork").Pool(min(len(jobs), ncpu)) as pool:
            pool.map(_crop_save, jobs, chunksize=1)
    else:
        for job in jobs:
            _crop_save(job)


def _crop_save(job):
    path, x1, x2, y1, y2, scale_factor = job
    _FULL.crop(x1, x2, y1, y2, scale_factor).save(path)


def merge(save_path, refile):
    allregion_path = f"{save_path}/all_region"
    patch_path = f"{save_path}/patches"

    # load sthd_data that were patchified
    sthdata = train.load_data(allregion_path)
    sthdata, genemeanpd_filtered = train.sthdata_match_refgene(
        sthdata, refile, ref_gene_filter=True, ref_renorm=False
    )
    pdata = _combine_patch(patch_path)

    # Align the pdata's barcode order to sthdata
    align_sthdata_pdata = train.add_pdata(sthdata, pdata)
    pdata_reorder = align_sthdata_pdata.adata.obs[
        [t for t in align_sthdata_pdata.adata.obs.columns if "p_ct_" in t]
    ]
    if [
        "p_ct_" + i for i in genemeanpd_filtered.columns.tolist()
    ] != pdata_reorder.columns.tolist():
        raise ValueError("Cell type order miss aligned")

    # Predict cell types and save results
    sthdata_with_pdata = train.predict(
        sthdata, pdata_reorder.values, genemeanpd_filtered, mapcut=0.8
    )
    _ = train.save_prediction_pdata(sthdata_with_pdata, file_path=allregion_path)


def main(args):
    if args.mode == "combine":
        merge(args.save_path, args.refile)
    elif args.mode == "split":
        # load data
        full_data = sthdio.STHD(
            spatial_path=args.spatial_path,
            counts_data=args.counts_data,
            full_res_image_path=args.full_res_image_path,
            load_type=args.load_type,
        )

        # get boundrary of the input file
        x1, y1, x2, y2 = full_data.get_sequencing_data_region()
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = max(0, x2)
        y2 = max(0, y2)

        # split input into patches
        patchify(
            full_data,
            args.save_path,
            x1,
            y1,
            x2,
            y2,
            args.dx,
            args.dy,
            args.scale_factor,
        )

        # generate command for training through patches
        patch_dir = os.path.join(args.save_path, "patches")
        files = [os.path.join(patch_dir, f) for f in os.listdir(patch_dir)]
        cmd = f"""python3 -m STHD.train --refile {args.refile} --patch_list {" ".join(files)}"""
        print("")
        print("Please copy and run the following command to train through patches:")
        print(cmd)
    else:
        raise ValueError("Unexpected args.mode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spatial_path", type=str)
    parser.add_argument("--counts_data", default="", type=str)
    parser.add_argument("--full_res_image_path", type=str)
    parser.add_argument("--load_type", type=str)
    parser.add_argument("--dx", type=int)
    parser.add_argument("--dy", type=int)
    parser.add_argument("--scale_factor", type=float)
    parser.add_argument("--refile", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True)
    args = parser.parse_args()

    main(args)
