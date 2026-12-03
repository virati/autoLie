"""
Build a region network from a BrainMAT index, for examples/brainmat_network.py.

Everything comes from files BrainMAT already holds; nothing is fitted or invented here:

  nodes  Harvard-Oxford atlas (FSL, shipped in the BrainMAT index): the 96 lateralized
         cortical regions and 14 deep grey nuclei, on BrainMAT's MNI152 2 mm grid.
  W      the HCP842 population tractogram (Yeh 2018, 80 bundles, BrainMAT's download):
         each streamline joins the regions under its two ends; W[i, j] counts them.
  inputs BrainMAT's probabilistic DBS electrode maps (Lead-DBS): one input vector per
         target, the share of the map's mass within 6 mm of each region.
  output BrainMAT's "Convergent depression circuit" (Siddiqi 2021): readout weights,
         the map's mean in each region.

Run it with BrainMAT's environment (it needs BrainMAT's `mat` package, nibabel, scipy):

    /path/to/MaT/.venv/bin/python examples/brainmat_prepare.py \
        --index /path/to/MaT-curated --tracts /path/to/mat-downloads/hcp842/Atlas_80_Bundles \
        --out brainmat_network.npz
"""

import argparse
import glob
import os
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
from scipy import ndimage

DEPRESSION_CIRCUIT = 787859
# Lead-DBS probabilistic electrode locations, as filed in BrainMAT
DBS_TARGETS = {
    9000071: "Depression · SCC",
    9000067: "Addiction · NAc",
    9000072: "OCD · ALIC",
    9000073: "OCD · NAc",
    9000074: "Parkinson's · STN",
    9000069: "Dystonia · GPi",
    9000070: "Essential tremor · VIM",
    9000075: "Tourette · CM-Pv-VOI",
    9000068: "Alzheimer's · fornix",
}
SUBCORTICAL = [3, 4, 5, 6, 8, 9, 10, 14, 15, 16, 17, 18, 19, 20]  # XML indices: nuclei, not WM/ventricles/stem


def labels(xml):
    return {int(e.get("index")): e.text.strip() for e in ET.parse(xml).getroot().iter("label")}


def atlas(index, grid):
    base = os.path.join(index, "atlas/fsl/data/atlases")
    lab = np.zeros(grid.shape, np.int16)
    names = []
    cimg = _nearest(nib.load(f"{base}/HarvardOxford/HarvardOxford-cortl-maxprob-thr25-2mm.nii.gz"), grid)
    for i, name in sorted(labels(f"{base}/HarvardOxford-Cortical-Lateralized.xml").items()):
        names.append(name)
        lab[cimg == i + 1] = len(names)
    simg = _nearest(nib.load(f"{base}/HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz"), grid)
    sub = labels(f"{base}/HarvardOxford-Subcortical.xml")
    for i in SUBCORTICAL:
        names.append(sub[i])
        lab[simg == i + 1] = len(names)
    return lab, names


def _nearest(img, grid):
    """Nearest-neighbour resampling of a label image onto the grid (labels must not blend)."""
    vox = np.indices(grid.shape).reshape(3, -1)
    mm = grid.affine[:3, :3] @ vox + grid.affine[:3, 3:4]
    inv = np.linalg.inv(img.affine)
    src = np.rint(inv[:3, :3] @ mm + inv[:3, 3:4]).astype(int)
    data = np.asarray(img.dataobj)
    ok = np.all((src >= 0) & (src < np.array(data.shape)[:, None]), axis=0)
    out = np.zeros(vox.shape[1], data.dtype)
    out[ok] = data[src[0, ok], src[1, ok], src[2, ok]]
    return out.reshape(grid.shape)


def fill_near(lab, mask, max_mm=6, vox_mm=2):
    """Give unlabeled brain voxels within max_mm of a region that region's label, so streamline
    ends that stop in white matter just under the cortex still land on a region."""
    dist, (i, j, k) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    out = lab[i, j, k]
    out[(dist * vox_mm > max_mm) | ~mask] = 0
    out[lab > 0] = lab[lab > 0]
    return out


def region_means(vol, lab, n):
    v = np.nan_to_num(vol.astype(np.float64))
    s = ndimage.sum(v, lab, index=np.arange(1, n + 1))
    c = ndimage.sum(np.ones_like(v), lab, index=np.arange(1, n + 1))
    return s / np.maximum(c, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="BrainMAT index folder (holds mat.sqlite and atlas/)")
    ap.add_argument("--tracts", required=True, help="HCP842 Atlas_80_Bundles folder (.trk files)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from mat.store import Store

    store = Store(a.index)
    grid = store.grid
    lab, names = atlas(a.index, grid)
    n = len(names)
    lab_fill = fill_near(lab, grid.mask)

    vox = np.indices(grid.shape).reshape(3, -1).T
    mm = vox @ grid.affine[:3, :3].T + grid.affine[:3, 3]
    flat = lab.reshape(-1)
    centroid = np.array([mm[flat == r + 1].mean(0) for r in range(n)])
    size = np.bincount(flat, minlength=n + 1)[1:]

    inv = np.linalg.inv(grid.affine)
    W = np.zeros((n, n))
    trk = sorted(glob.glob(os.path.join(a.tracts, "**/*.trk"), recursive=True))
    total = used = 0
    for path in trk:
        sl = nib.streamlines.load(path).streamlines
        ends = np.array([[s[0], s[-1]] for s in sl])  # (m, 2, 3) mm
        ijk = np.rint(ends @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ijk = np.clip(ijk, 0, np.array(grid.shape) - 1)
        r = lab_fill[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        keep = (r[:, 0] > 0) & (r[:, 1] > 0) & (r[:, 0] != r[:, 1])
        np.add.at(W, (r[keep, 0] - 1, r[keep, 1] - 1), 1)
        total += len(r)
        used += int(keep.sum())
    W = W + W.T

    c = region_means(store.volume(DEPRESSION_CIRCUIT), lab, n)
    # An electrode map is a small blob, often in white matter or a nucleus the atlas lacks (STN),
    # so each region gets the map's mass within 6 mm of it, as a share of the whole map's mass.
    B, assigned, target_names, target_ids = [], [], [], []
    for mid, label in DBS_TARGETS.items():
        v = np.clip(np.nan_to_num(store.volume(mid).astype(np.float64)), 0, None)
        mass = ndimage.sum(v, lab_fill, index=np.arange(1, n + 1))
        if mass.sum() <= 0.25 * v.sum():
            print(f"skip {label}: only {mass.sum() / v.sum():.0%} of the map is within 6 mm of a region")
            continue
        B.append(mass / mass.sum())
        assigned.append(mass.sum() / v.sum())
        target_names.append(label)
        target_ids.append(mid)
    B = np.array(B)

    # A low-resolution brain outline for drawing: the mask projected along each axis.
    m = grid.mask
    outline = {"axial": m.any(2), "sagittal": m.any(0), "coronal": m.any(1)}

    np.savez_compressed(
        a.out, W=W, c=c, B=B, names=np.array(names), targets=np.array(target_names),
        target_ids=np.array(target_ids), assigned=np.array(assigned), centroid=centroid, size=size,
        affine=grid.affine, streamlines_total=total, streamlines_used=used,
        bundles=len(trk), **{f"outline_{k}": v for k, v in outline.items()},
    )
    print(f"{n} regions, {len(trk)} bundles, {used}/{total} streamlines join two regions, "
          f"{int((W > 0).sum() // 2)} edges, {len(B)} DBS targets -> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
