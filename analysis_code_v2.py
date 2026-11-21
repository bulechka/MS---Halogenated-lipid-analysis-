"""
roi_explorer.py - interactive imzML workflow

  1. Choose the REFERENCE IMAGE used for drawing the ROI. Three options:
       [t] TIC image
       [s] select an m/z RANGE on the mean spectrum of the full analysis
           (drag across the peak(s) of interest, then close the window)
       [m] type an m/z value (or a range like 760.5-760.7)
  2. Draw the ROI on that image as a POLYGON (default):
       - left-click to place each corner; the lines connect the points
       - click the first point again to close the shape
       - drag a corner to adjust it; press Esc to start over
     (--shape lasso = freehand, --shape rect = rectangle)
     CLOSE the window to confirm.
  3. The mean mass spectrum of the ROI is shown. CLICK on a peak
     (snaps to the highest point within +/- --snap Da), then close the window.
  4. The filtered ion image of that peak is shown with the ROI outlined.
  5. Back to the menu: pick another peak, redraw ROI, change reference, or quit.

Usage:
    python roi_explorer.py sample.imzML
    python roi_explorer.py sample.imzML --tol 0.005 --bin 0.005 --shape polygon --out results

Requires: pip install pyimzml numpy matplotlib scipy
Needs an interactive matplotlib backend (TkAgg / QtAgg) - run locally, not in a headless server.
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import (LassoSelector, RectangleSelector, PolygonSelector, SpanSelector,
                                Button)
from matplotlib.path import Path
from scipy.signal import find_peaks
from pyimzml.ImzMLParser import ImzMLParser

# >>> SET YOUR FILE PATH HERE (used when no path is given on the command line) <<<
FILE_PATH = r"/Users/biana/Desktop/BTR code/bromine water/Bianka2_image_unstained.imzML"   # e.g. r"/Users/me/data/sample.imzML"

# Image quality settings (can also be set from the command line: --interp, --dpi, --save-dpi)
DISPLAY = {
    "interp": "nearest",   # "nearest" = true pixels; "bicubic"/"lanczos" = smooth, upsampled look
    "dpi": 100,            # on-screen size/sharpness (lower = smaller windows)
    "save_dpi": 600,       # resolution of the saved PNG files
}


# --------------------------------------------------------------------------
# Data handling
# --------------------------------------------------------------------------
class Dataset:
    def __init__(self, path):
        self.p = ImzMLParser(path)
        coords = np.array(self.p.coordinates)
        self.x = coords[:, 0] - coords[:, 0].min()
        self.y = coords[:, 1] - coords[:, 1].min()
        self.w, self.h = self.x.max() + 1, self.y.max() + 1
        self.grid = -np.ones((self.h, self.w), dtype=int)  # spectrum index per pixel
        self.grid[self.y, self.x] = np.arange(len(coords))
        self.n = len(coords)
        # global m/z range (scan every spectrum once)
        lo, hi = np.inf, -np.inf
        for i in range(self.n):
            m, _ = self.p.getspectrum(i)
            lo, hi = min(lo, m.min()), max(hi, m.max())
        self.mz_min, self.mz_max = lo, hi
        self._tic = None
        self._global = {}
        print(f"Loaded {self.n} spectra, {self.w}x{self.h} px, "
              f"m/z {self.mz_min:.3f}-{self.mz_max:.3f}")

    def spectrum(self, i):
        m, s = self.p.getspectrum(int(i))
        return np.asarray(m), np.asarray(s)

    def ion_range_image(self, mz_lo, mz_hi):
        """Summed intensity between mz_lo and mz_hi for every pixel."""
        img = np.full((self.h, self.w), np.nan)
        for i in range(self.n):
            m, s = self.spectrum(i)
            lo, hi = np.searchsorted(m, [mz_lo, mz_hi])
            img[self.y[i], self.x[i]] = s[lo:hi].sum()
        return img

    def ion_image(self, mz, tol):
        return self.ion_range_image(mz - tol, mz + tol)

    def tic_image(self):
        if self._tic is None:
            img = np.full((self.h, self.w), np.nan)
            for i in range(self.n):
                img[self.y[i], self.x[i]] = self.spectrum(i)[1].sum()
            self._tic = img
        return self._tic

    def _mean_spectrum(self, indices, bin_width):
        edges = np.arange(self.mz_min, self.mz_max + bin_width, bin_width)
        acc = np.zeros(len(edges) - 1)
        for i in indices:
            m, s = self.spectrum(i)
            acc += np.histogram(m, bins=edges, weights=s)[0]
        acc /= max(len(indices), 1)
        return 0.5 * (edges[:-1] + edges[1:]), acc

    def global_spectrum(self, bin_width, max_samples):
        """Mean spectrum of the full analysis (evenly sampled if very large). Cached."""
        key = (bin_width, max_samples)
        if key not in self._global:
            idx = np.unique(np.linspace(0, self.n - 1, min(self.n, max_samples)).astype(int))
            print(f"Computing mean spectrum of the full analysis ({len(idx)} spectra) ...")
            self._global[key] = self._mean_spectrum(idx, bin_width)
        return self._global[key]

    def roi_spectrum(self, mask, bin_width):
        """Mean spectrum over the pixels in mask, binned onto a common m/z axis."""
        idx = self.grid[mask]
        idx = idx[idx >= 0]
        mz, inten = self._mean_spectrum(idx, bin_width)
        return mz, inten, len(idx)


# --------------------------------------------------------------------------
# Reference image (used to draw the ROI)
# --------------------------------------------------------------------------
def pick_mz_range(ds, args):
    """Show the full-analysis mean spectrum; user drags to select an m/z range."""
    mz, inten = ds.global_spectrum(args.bin, args.global_samples)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(mz, inten, lw=0.7, color="k")
    ax.set_xlabel("m/z")
    ax.set_ylabel("Mean intensity")
    ax.set_title("Mean spectrum of the full analysis\n"
                 "DRAG to select an m/z range (use the toolbar to zoom first), then CLOSE the window")
    state = {"range": None}

    def on_select(lo, hi):
        if hi - lo < args.bin:               # a plain click -> use value +/- tol
            c = 0.5 * (lo + hi)
            lo, hi = c - args.tol, c + args.tol
        state["range"] = (lo, hi)
        ax.set_xlabel(f"m/z   |   selected: {lo:.4f} - {hi:.4f}")
        fig.canvas.draw_idle()

    try:
        span = SpanSelector(ax, on_select, "horizontal", useblit=True, interactive=True,
                            props=dict(alpha=0.3, facecolor="tab:blue"))
    except TypeError:                         # older matplotlib
        span = SpanSelector(ax, on_select, "horizontal", useblit=True, interactive=True,
                            rectprops=dict(alpha=0.3, facecolor="tab:blue"))
    fig._span = span
    plt.show(block=True)
    return state["range"]


def choose_reference(ds, args):
    """Ask how to build the reference image. Returns (image, label)."""
    print("\nReference image for ROI drawing:\n"
          "  [t] TIC image\n"
          "  [s] select an m/z range from the mean spectrum of the full analysis\n"
          "  [m] type an m/z value or range (e.g. 760.585  or  760.5-760.7)")
    c = input("> ").strip().lower()
    if c == "s":
        rng = pick_mz_range(ds, args)
        if rng is not None:
            print(f"Computing image for m/z {rng[0]:.4f} - {rng[1]:.4f} ...")
            return ds.ion_range_image(*rng), f"m/z {rng[0]:.4f} - {rng[1]:.4f}"
        print("No range selected - using TIC.")
    elif c == "m":
        txt = input("m/z (value or lo-hi): ").strip()
        try:
            if "-" in txt:
                lo, hi = (float(v) for v in txt.split("-"))
            else:
                v = float(txt)
                lo, hi = v - args.tol, v + args.tol
            print(f"Computing image for m/z {lo:.4f} - {hi:.4f} ...")
            return ds.ion_range_image(lo, hi), f"m/z {lo:.4f} - {hi:.4f}"
        except ValueError:
            print("Could not read that - using TIC.")
    print("Computing TIC image ...")
    return ds.tic_image(), "TIC"


# --------------------------------------------------------------------------
# ROI drawing
# --------------------------------------------------------------------------
def select_roi(ds, image, title, shape="polygon"):
    """Show image, let the user draw a ROI, return boolean mask (h, w) or None."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(image, cmap="inferno", interpolation=DISPLAY["interp"])
    fig.colorbar(im, ax=ax, fraction=0.046)
    hints = {
        "polygon": "Click corners to connect lines; click the FIRST point to close. "
                   "Drag corners to adjust, Esc = restart.",
        "lasso": "Hold the mouse button and draw freehand.",
        "rect": "Drag a rectangle.",
    }
    ax.set_title(f"{title}\n{hints[shape]}\nCLOSE the window to confirm", fontsize=9)
    state = {"mask": None}
    yy, xx = np.mgrid[0:ds.h, 0:ds.w]
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    def set_mask(m):
        state["mask"] = m & (ds.grid >= 0)
        ax.set_xlabel(f"ROI: {state['mask'].sum()} pixels")
        fig.canvas.draw_idle()

    def on_poly(verts):
        set_mask(Path(verts).contains_points(pts).reshape(ds.h, ds.w))

    def on_rect(eclick, erelease):
        x0, x1 = sorted([eclick.xdata, erelease.xdata])
        y0, y1 = sorted([eclick.ydata, erelease.ydata])
        set_mask((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1))

    RED = "#FF0000"   # vibrant red for the ROI drawing lines
    line_props = dict(color=RED, linewidth=2)
    handle_props = dict(markeredgecolor=RED, markerfacecolor=RED)
    if shape == "rect":
        sel = RectangleSelector(ax, on_rect, useblit=True, interactive=True,
                                props=dict(edgecolor=RED, facecolor="none", linewidth=2),
                                handle_props=dict(markeredgecolor=RED, markerfacecolor=RED))
    elif shape == "lasso":
        sel = LassoSelector(ax, on_poly, props=line_props)
    else:
        sel = PolygonSelector(ax, on_poly, useblit=True,
                              props=line_props, handle_props=handle_props)
    fig._selector = sel  # keep a reference alive
    plt.show(block=True)
    return state["mask"]


# --------------------------------------------------------------------------
# Peak picking + ion image
# --------------------------------------------------------------------------
def pick_peak(mz, inten, npx, snap):
    """Show ROI spectrum; return the m/z of the clicked (snapped) peak or None."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(mz, inten, lw=0.7, color="k")
    pk, _ = find_peaks(inten, prominence=inten.max() * 0.03)
    top = pk[np.argsort(inten[pk])[::-1][:15]]
    ax.plot(mz[top], inten[top], "v", color="tab:red", ms=5)
    for t in top:
        ax.annotate(f"{mz[t]:.3f}", (mz[t], inten[t]), rotation=90, fontsize=7,
                    xytext=(0, 4), textcoords="offset points", ha="center")
    ax.set_xlabel("m/z")
    ax.set_ylabel("Mean intensity")
    ax.set_title(f"ROI mean spectrum ({npx} pixels)\n"
                 "Click a peak (snaps to local max). Zoom with toolbar; CLOSE window when done")
    state = {"mz": None, "line": None}

    def on_click(ev):
        if ev.inaxes is not ax or ev.button != 1:
            return
        if fig.canvas.toolbar is not None and fig.canvas.toolbar.mode != "":
            return  # ignore clicks while zoom/pan tool is active
        win = (mz >= ev.xdata - snap) & (mz <= ev.xdata + snap)
        if not win.any():
            return
        j = np.where(win)[0][np.argmax(inten[win])]
        state["mz"] = mz[j]
        if state["line"] is not None:
            state["line"].remove()
        state["line"] = ax.axvline(mz[j], color="tab:blue", ls="--")
        ax.set_xlabel(f"m/z   |   selected: {mz[j]:.4f}")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show(block=True)
    return state["mz"]


def save_ion_image(img, mz, tol, mask, out_dir, with_roi=True, cmap="inferno"):
    """Save the ion image as PNG (with/without ROI outline) + raw data (.npy and .csv).
    Files get a running number so earlier saves are never overwritten."""
    os.makedirs(out_dir, exist_ok=True)
    k = 1
    while os.path.exists(os.path.join(out_dir, f"ion_image_{mz:.4f}_{k:02d}.png")):
        k += 1
    base = os.path.join(out_dir, f"ion_image_{mz:.4f}_{k:02d}")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(img, cmap=cmap, interpolation=DISPLAY["interp"])
    if with_roi and mask is not None:
        ax.contour(mask, levels=[0.5], colors="white", linewidths=1)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Intensity")
    ax.set_title(f"m/z {mz:.4f} ± {tol}")
    ax.axis("off")
    fig.savefig(base + ".png", dpi=DISPLAY["save_dpi"], bbox_inches="tight")
    plt.close(fig)
    np.save(base + ".npy", img)
    np.savetxt(base + ".csv", np.nan_to_num(img), delimiter=",")
    if mask is not None:
        np.save(base + "_roi_mask.npy", mask)
    print(f"  saved {base}.png / .npy / .csv")
    return base


def show_ion_image(ds, mz, tol, mask, out_dir, autosave=False):
    img = ds.ion_image(mz, tol)
    fig, ax = plt.subplots(figsize=(7, 6.5))   # small enough for laptop screens
    fig.subplots_adjust(bottom=0.14)
    im = ax.imshow(img, cmap="inferno", interpolation=DISPLAY["interp"])
    ax.contour(mask, levels=[0.5], colors="white", linewidths=1)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Intensity")
    ax.set_title(f"Ion image  m/z {mz:.4f} ± {tol}   (white = ROI)")

    ax_b1 = fig.add_axes([0.15, 0.03, 0.30, 0.06])
    ax_b2 = fig.add_axes([0.52, 0.03, 0.30, 0.06])
    b1 = Button(ax_b1, "Save (with ROI outline)")
    b2 = Button(ax_b2, "Save (clean, no outline)")
    b1.on_clicked(lambda _: save_ion_image(img, mz, tol, mask, out_dir, with_roi=True))
    b2.on_clicked(lambda _: save_ion_image(img, mz, tol, mask, out_dir, with_roi=False))
    fig._buttons = (b1, b2)  # keep references alive
    if autosave:
        save_ion_image(img, mz, tol, mask, out_dir, with_roi=True)
    plt.show(block=True)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=FILE_PATH,
                    help="path to .imzML file (defaults to FILE_PATH in the script)")
    ap.add_argument("--tol", type=float, default=0.01, help="ion image half-window in Da")
    ap.add_argument("--bin", type=float, default=0.01, help="bin width (Da) for spectra")
    ap.add_argument("--snap", type=float, default=0.05, help="peak snapping window (Da)")
    ap.add_argument("--shape", choices=["polygon", "lasso", "rect"], default="polygon")
    ap.add_argument("--global-samples", type=int, default=2000,
                    help="max spectra used for the full-analysis mean spectrum")
    ap.add_argument("--out", default="roi_output", help="output folder")
    ap.add_argument("--autosave", action="store_true",
                    help="also save every ion image automatically when it is shown")
    ap.add_argument("--interp", default=DISPLAY["interp"],
                    help="image interpolation: nearest, bilinear, bicubic, lanczos ...")
    ap.add_argument("--dpi", type=int, default=DISPLAY["dpi"], help="on-screen figure dpi")
    ap.add_argument("--save-dpi", type=int, default=DISPLAY["save_dpi"],
                    help="dpi of saved PNG images")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    DISPLAY.update(interp=args.interp, dpi=args.dpi, save_dpi=args.save_dpi)
    plt.rcParams["figure.dpi"] = DISPLAY["dpi"]

    ds = Dataset(args.file)
    ref = None
    mask = mz_axis = inten = None
    state = "ref"          # ref -> roi -> peak

    while True:
        if state == "ref":
            ref = choose_reference(ds, args)
            state = "roi"

        if state == "roi":
            mask = select_roi(ds, ref[0], ref[1], args.shape)
            if mask is None or mask.sum() == 0:
                print("No ROI drawn (for the polygon, make sure you closed the shape).")
                mask = None
            else:
                print(f"ROI: {mask.sum()} pixels - building mean spectrum ...")
                mz_axis, inten, npx = ds.roi_spectrum(mask, args.bin)
                np.savetxt(os.path.join(args.out, "roi_mean_spectrum.csv"),
                           np.column_stack([mz_axis, inten]), delimiter=",",
                           header="mz,mean_intensity", comments="")
                state = "peak"

        if state == "peak" and mask is not None:
            peak_mz = pick_peak(mz_axis, inten, int(mask.sum()), args.snap)
            if peak_mz is None:
                print("No peak selected.")
            else:
                print(f"Selected peak m/z {peak_mz:.4f} - building ion image ...")
                show_ion_image(ds, peak_mz, args.tol, mask, args.out, args.autosave)

        print("\n[p] pick another peak from this ROI   [r] redraw ROI on same reference image\n"
              "[m] new reference image (TIC / m/z range)   [q] quit")
        choice = input("> ").strip().lower()
        if choice == "q":
            break
        elif choice == "p" and mask is not None:
            state = "peak"
        elif choice == "m":
            state = "ref"
        else:
            state = "roi"


if __name__ == "__main__":
    main()