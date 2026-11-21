"""
preview_imzml.py - quick look at an imzML dataset.

Prints metadata and shows: TIC image, mean spectrum, and (optionally) an ion image.

Usage:
    python preview_imzml.py sample.imzML
    python preview_imzml.py sample.imzML --mz 760.585 --tol 0.01

Requires: pip install pyimzml numpy matplotlib
(the matching .ibd file must be in the same folder as the .imzML)
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pyimzml.ImzMLParser import ImzMLParser

# >>> SET YOUR FILE PATH HERE (used when no path is given on the command line) <<<
FILE_PATH = r"/Users/biana/Desktop/BTR code/control sample/Bianka3_image_2.imzML"   # e.g. r"/Users/me/data/sample.imzML"


def build_grid(parser):
    """Return (idx_grid, width, height): idx_grid[y, x] = spectrum index or -1."""
    coords = np.array(parser.coordinates)
    x = coords[:, 0] - coords[:, 0].min()
    y = coords[:, 1] - coords[:, 1].min()
    w, h = x.max() + 1, y.max() + 1
    grid = -np.ones((h, w), dtype=int)
    grid[y, x] = np.arange(len(coords))
    return grid, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=FILE_PATH,
                    help="path to .imzML file (defaults to FILE_PATH in the script)")
    ap.add_argument("--mz", type=float, default=None, help="m/z for an ion image")
    ap.add_argument("--tol", type=float, default=0.01, help="m/z tolerance (Da), default 0.01")
    ap.add_argument("--bin", type=float, default=0.01, help="bin width (Da) for mean spectrum")
    ap.add_argument("--max-spectra", type=int, default=500,
                    help="number of spectra sampled for the mean spectrum preview")
    args = ap.parse_args()

    p = ImzMLParser(args.file)
    n = len(p.coordinates)
    grid, w, h = build_grid(p)

    # ---- metadata -------------------------------------------------------
    first_mz, _ = p.getspectrum(0)
    print("File          :", args.file)
    print("Spectra       :", n)
    print(f"Image size    : {w} x {h} pixels")
    print("Mode          :", "continuous" if p.metadata.file_description.param_by_name.get(
        "continuous") is not None else "processed")
    print(f"m/z (spec 0)  : {first_mz.min():.4f} - {first_mz.max():.4f}, {len(first_mz)} points")

    # ---- TIC image + (optional) ion image ------------------------------
    print("Computing TIC / ion image ...")
    tic = np.full((h, w), np.nan)
    ion = np.full((h, w), np.nan) if args.mz is not None else None
    mz_min, mz_max = np.inf, -np.inf
    for i, (x, y, _) in enumerate(p.coordinates):
        mzs, ints = p.getspectrum(i)
        mzs = np.asarray(mzs)
        ints = np.asarray(ints)
        xi, yi = x - np.array(p.coordinates)[:, 0].min(), y - np.array(p.coordinates)[:, 1].min()
        tic[yi, xi] = ints.sum()
        mz_min, mz_max = min(mz_min, mzs.min()), max(mz_max, mzs.max())
        if ion is not None:
            lo, hi = np.searchsorted(mzs, [args.mz - args.tol, args.mz + args.tol])
            ion[yi, xi] = ints[lo:hi].sum()

    # ---- mean spectrum from a random subset ----------------------------
    rng = np.random.default_rng(0)
    sel = rng.choice(n, size=min(n, args.max_spectra), replace=False)
    edges = np.arange(mz_min, mz_max + args.bin, args.bin)
    acc = np.zeros(len(edges) - 1)
    for i in sel:
        mzs, ints = p.getspectrum(int(i))
        acc += np.histogram(mzs, bins=edges, weights=ints)[0]
    acc /= len(sel)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # ---- plot -----------------------------------------------------------
    ncols = 3 if ion is not None else 2
    fig, ax = plt.subplots(1, ncols, figsize=(5 * ncols, 4.5))
    im = ax[0].imshow(tic, cmap="viridis", interpolation="nearest")
    ax[0].set_title("TIC image")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].plot(centers, acc, lw=0.7)
    ax[1].set_title(f"Mean spectrum ({len(sel)} spectra)")
    ax[1].set_xlabel("m/z")
    ax[1].set_ylabel("Intensity")
    if ion is not None:
        im2 = ax[2].imshow(ion, cmap="inferno", interpolation="nearest")
        ax[2].set_title(f"m/z {args.mz} ± {args.tol}")
        fig.colorbar(im2, ax=ax[2], fraction=0.046)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()