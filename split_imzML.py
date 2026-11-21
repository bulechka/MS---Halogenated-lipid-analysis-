"""
split_imzml.py - split one imzML file that holds two side-by-side images into two files.

How it works
  1. Sums the signal (TIC) of every x column of the whole dataset.
  2. Columns with no signal (no pixels at all, or total intensity <= threshold) are "empty".
  3. The widest run of empty columns between the first and last occupied column is the gap
     separating the two images. Everything left of the gap -> image 1, right of it -> image 2.
     The empty columns themselves are discarded.
  4. Each image is written as its own .imzML/.ibd pair. Spectra are copied exactly as read:
     NO normalisation, same m/z and intensity data types as the source file.

Usage:
    python split_imzml.py sample.imzML
    python split_imzml.py sample.imzML --out split_output
    python split_imzml.py sample.imzML --split-x 120          # manual split position (original x)
    python split_imzml.py sample.imzML --threshold 0.01       # treat columns < 1% of the max as empty

Outputs (in --out, default = folder of the input file):
    <name>_image1.imzML / .ibd,  <name>_image2.imzML / .ibd,  <name>_split_profile.png

Requires: pip install pyimzml numpy matplotlib
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter

# >>> SET YOUR FILE PATH HERE (used when no path is given on the command line) <<<
FILE_PATH = r"/Users/biana/Desktop/BTR code/control sample/Bianka3.imzML"   # e.g. r"/Users/me/data/sample.imzML"


def column_profile(p):
    """Total signal per x column (index 0 = smallest x in the file)."""
    coords = np.array(p.coordinates)
    x0 = coords[:, 0].min()
    col_tic = np.zeros(coords[:, 0].max() - x0 + 1)
    n = len(coords)
    for i in range(n):
        _, ints = p.getspectrum(i)
        col_tic[coords[i, 0] - x0] += np.asarray(ints, dtype=np.float64).sum()
        if (i + 1) % 5000 == 0:
            print(f"  scanned {i + 1}/{n} spectra")
    return x0, col_tic


def find_regions(col_tic, threshold_frac, split_x, x0):
    """Return ((lo1, hi1), (lo2, hi2)) as column indices (inclusive, relative to x0)."""
    occupied = col_tic > threshold_frac * col_tic.max()
    idx = np.where(occupied)[0]
    if len(idx) == 0:
        raise SystemExit("No columns with signal were found.")
    if split_x is not None:                       # manual split
        s = split_x - x0
        left, right = idx[idx < s], idx[idx >= s]
        if len(left) == 0 or len(right) == 0:
            raise SystemExit("--split-x leaves one of the images empty.")
        return (left.min(), left.max()), (right.min(), right.max())
    diffs = np.diff(idx)
    if len(diffs) == 0 or diffs.max() <= 1:
        raise SystemExit("No empty x columns found between signal columns - nothing to split.\n"
                         "Try --threshold 0.01 (ignore low background) or --split-x.")
    g = int(np.argmax(diffs))                     # widest gap
    n_gaps = int((diffs > 1).sum())
    if n_gaps > 1:
        print(f"Note: {n_gaps} gaps found; splitting at the widest one "
              f"({diffs[g] - 1} empty columns).")
    return (idx[0], idx[g]), (idx[g + 1], idx[-1])


def write_region(p, name, x_lo, x_hi, x_shift, mode, mz_dtype, int_dtype, spec_type):
    """Copy every spectrum with x_lo <= x <= x_hi (original x) into a new imzML file."""
    n_written = 0
    with ImzMLWriter(name, mz_dtype=mz_dtype, intensity_dtype=int_dtype,
                     mode=mode, spec_type=spec_type) as w:
        for i, (x, y, z) in enumerate(p.coordinates):
            if x_lo <= x <= x_hi:
                mzs, ints = p.getspectrum(i)
                w.addSpectrum(np.asarray(mzs), np.asarray(ints), (int(x - x_shift), int(y), int(z)))
                n_written += 1
    return n_written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=FILE_PATH,
                    help="path to .imzML file (defaults to FILE_PATH in the script)")
    ap.add_argument("--out", default=None, help="output folder (default: same as input)")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="columns with total signal <= threshold * (max column signal) count as "
                         "empty. Default 0 = only truly empty columns.")
    ap.add_argument("--split-x", type=int, default=None,
                    help="manual split: pixels with x < this go to image 1, the rest to image 2")
    ap.add_argument("--keep-coords", action="store_true",
                    help="keep the original x coordinates (default: image 2 is shifted to start at x=1)")
    ap.add_argument("--spec-type", choices=["centroid", "profile"], default="centroid",
                    help="spectrum type written into the new files' metadata")
    ap.add_argument("--show", action="store_true", help="show the column-profile plot")
    args = ap.parse_args()

    p = ImzMLParser(args.file)
    stem = os.path.splitext(os.path.basename(args.file))[0]
    out_dir = args.out or os.path.dirname(os.path.abspath(args.file))
    os.makedirs(out_dir, exist_ok=True)

    print(f"{len(p.coordinates)} spectra - scanning x columns ...")
    x0, col_tic = column_profile(p)
    (a_lo, a_hi), (b_lo, b_hi) = find_regions(col_tic, args.threshold, args.split_x, x0)
    r1 = (x0 + a_lo, x0 + a_hi)
    r2 = (x0 + b_lo, x0 + b_hi)
    print(f"Image 1: x = {r1[0]}-{r1[1]}  ({r1[1] - r1[0] + 1} columns)")
    print(f"Gap    : x = {r1[1] + 1}-{r2[0] - 1}  (removed)")
    print(f"Image 2: x = {r2[0]}-{r2[1]}  ({r2[1] - r2[0] + 1} columns)")

    # diagnostic plot
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(np.arange(len(col_tic)) + x0, col_tic, lw=0.8, color="k")
    ax.axvspan(r1[1] + 1, r2[0] - 1, color="tab:red", alpha=0.25, label="removed gap")
    ax.axvspan(*r1, color="tab:blue", alpha=0.12, label="image stained")
    ax.axvspan(*r2, color="tab:green", alpha=0.12, label="image unstained")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("Total signal per column")
    ax.legend()
    plot_path = os.path.join(out_dir, f"{stem}_split_profile.png")
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    print(f"Saved {plot_path}")

    # keep the source file's data types and storage mode -> intensities are copied unchanged
    mz_dtype = np.dtype(getattr(p, "mzPrecision", "f")).type
    int_dtype = np.dtype(getattr(p, "intensityPrecision", "f")).type
    mode = "continuous" if len(set(p.mzOffsets)) == 1 else "processed"
    print(f"Writing in '{mode}' mode, m/z {np.dtype(mz_dtype).name}, "
          f"intensity {np.dtype(int_dtype).name}")

    f1 = os.path.join(out_dir, f"{stem}_image_1.imzML")
    f2 = os.path.join(out_dir, f"{stem}_image_2.imzML")
    n1 = write_region(p, f1, r1[0], r1[1], x_shift=(0 if args.keep_coords else r1[0] - 1),
                      mode=mode, mz_dtype=mz_dtype, int_dtype=int_dtype, spec_type=args.spec_type)
    print(f"Wrote {f1}  ({n1} spectra)")
    n2 = write_region(p, f2, r2[0], r2[1], x_shift=(0 if args.keep_coords else r2[0] - 1),
                      mode=mode, mz_dtype=mz_dtype, int_dtype=int_dtype, spec_type=args.spec_type)
    print(f"Wrote {f2}  ({n2} spectra)")
    print(f"Check: {n1} + {n2} = {n1 + n2} of {len(p.coordinates)} spectra "
          f"({len(p.coordinates) - n1 - n2} removed from the gap).")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()