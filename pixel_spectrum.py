"""
pixel_spectrum.py - click a pixel in an imzML image and inspect its mass spectrum the way
you would in MS analysis software (mMass / flexAnalysis / Xcalibur style).

Left panel : reference image (TIC by default, or an ion image at a chosen m/z / m/z range)
Right panel: mass spectrum of the pixel you click

SPECTRUM MOUSE / KEY CONTROLS
  Left-drag            rubber-band zoom on the m/z axis; the intensity axis auto-fits the
                       tallest peak in the new window
  Right-click          undo the last zoom (step back through the zoom history)
  Double-click         show the full m/z range
  Mouse wheel          zoom in / out around the cursor
  Middle-drag          pan along m/z       (or keys  a / d  to pan left / right)
  Hover                cursor line + readout of the nearest peak: m/z, intensity, relative %
  Peak labels          the strongest peaks in view are labelled; more appear as you zoom
                       ("Labels" box = how many)
  m/z min / max boxes  type an exact window and press Enter
  [Back] [Full view]   same as right-click / double-click
  [Intensity: abs/rel] switch between absolute counts and % of the base peak
  Zoom window is kept when you click other pixels (compare the same region pixel to pixel).

IMAGE
  Left-click a pixel   -> its spectrum is shown (cyan + marks it)
  "Image m/z" box      -> 760.585 (uses +/- --tol), 760.5-760.7 (range) or tic, then Enter

EXPORT
  [Export CSV]  full raw spectrum of the selected pixel (mz, intensity)
  [Save PNG]    the spectrum exactly as displayed (zoom + labels)

Usage:
    python pixel_spectrum.py sample.imzML
    python pixel_spectrum.py sample.imzML --mz 760.585 --tol 0.01 --labels 20

Requires: pip install pyimzml numpy scipy matplotlib
Needs an interactive matplotlib backend (TkAgg / QtAgg) - run locally, not in a headless server.
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button, SpanSelector
from scipy.signal import find_peaks
from pyimzml.ImzMLParser import ImzMLParser


# >>> SET YOUR FILE PATH HERE (used when no path is given on the command line) <<<
FILE_PATH = r"/Users/biana/Desktop/BTR code/bromine vapour sample/Bianka_1_image_unstained.imzML"   # e.g. r"/Users/me/data/sample.imzML"


class Dataset:
    def __init__(self, path):
        self.p = ImzMLParser(path)
        coords = np.array(self.p.coordinates)
        self.x0, self.y0 = coords[:, 0].min(), coords[:, 1].min()
        self.x = coords[:, 0] - self.x0
        self.y = coords[:, 1] - self.y0
        self.w, self.h = self.x.max() + 1, self.y.max() + 1
        self.n = len(coords)
        self.grid = -np.ones((self.h, self.w), dtype=int)   # spectrum index per pixel
        self.grid[self.y, self.x] = np.arange(self.n)
        self._tic = None
        print(f"Loaded {self.n} spectra, {self.w} x {self.h} pixels")

    def spectrum(self, i):
        m, s = self.p.getspectrum(int(i))
        return np.asarray(m, dtype=np.float64), np.asarray(s, dtype=np.float64)

    def range_image(self, lo, hi):
        img = np.full((self.h, self.w), np.nan)
        for i in range(self.n):
            m, s = self.spectrum(i)
            a, b = np.searchsorted(m, [lo, hi])
            img[self.y[i], self.x[i]] = s[a:b].sum()
        return img

    def tic_image(self):
        if self._tic is None:
            print("Computing TIC image ...")
            img = np.full((self.h, self.w), np.nan)
            for i in range(self.n):
                img[self.y[i], self.x[i]] = self.spectrum(i)[1].sum()
            self._tic = img
        return self._tic


def parse_image_request(text, tol):
    """'' / 'tic' -> None;  '760.585' -> (lo, hi);  '760.5-760.7' -> (lo, hi)."""
    t = text.strip().lower()
    if t in ("", "tic"):
        return None
    if "-" in t:
        lo, hi = (float(v) for v in t.split("-"))
        return lo, hi
    v = float(t)
    return v - tol, v + tol


def find_peak_indices(mz, inten):
    """Centroided data: every nonzero point is a peak. Profile data: local maxima."""
    if len(mz) == 0 or inten.max() <= 0:
        return np.array([], dtype=int)
    if len(mz) < 1500:
        return np.where(inten > 0)[0]
    pk, _ = find_peaks(inten, prominence=inten.max() * 0.005)
    return pk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=FILE_PATH,
                    help="path to .imzML file (defaults to FILE_PATH in the script)")
    ap.add_argument("--mz", type=float, default=None, help="initial reference image m/z (default TIC)")
    ap.add_argument("--tol", type=float, default=0.01, help="half-window (Da) for single m/z images")
    ap.add_argument("--style", choices=["auto", "line", "stem"], default="auto",
                    help="spectrum drawing: line (profile), stem (centroid); auto picks by point count")
    ap.add_argument("--labels", type=int, default=12, help="max peak labels shown in view")
    ap.add_argument("--out", default="pixel_spectra", help="folder for exported files")
    ap.add_argument("--dpi", type=int, default=100, help="figure dpi (on screen)")
    ap.add_argument("--save-dpi", type=int, default=300, help="dpi of saved PNG")
    ap.add_argument("--interp", default="nearest", help="image interpolation (nearest, bicubic, ...)")
    args = ap.parse_args()
    plt.rcParams["figure.dpi"] = args.dpi

    ds = Dataset(args.file)

    # ---- figure layout ---------------------------------------------------
    fig = plt.figure(figsize=(14, 7))
    ax_img = fig.add_axes([0.04, 0.22, 0.34, 0.68])
    ax_spec = fig.add_axes([0.47, 0.22, 0.50, 0.68])
    ax_box = fig.add_axes([0.09, 0.07, 0.10, 0.05])
    ax_lo = fig.add_axes([0.52, 0.07, 0.08, 0.05])
    ax_hi = fig.add_axes([0.66, 0.07, 0.08, 0.05])
    ax_nl = fig.add_axes([0.80, 0.07, 0.04, 0.05])
    ax_bk = fig.add_axes([0.47, 0.01, 0.07, 0.05])
    ax_fu = fig.add_axes([0.55, 0.01, 0.09, 0.05])
    ax_ri = fig.add_axes([0.65, 0.01, 0.12, 0.05])
    ax_exp = fig.add_axes([0.78, 0.01, 0.09, 0.05])
    ax_png = fig.add_axes([0.88, 0.01, 0.09, 0.05])

    first = parse_image_request(str(args.mz) if args.mz is not None else "", args.tol)
    img = ds.range_image(*first) if first else ds.tic_image()
    label = f"m/z {first[0]:.4f}-{first[1]:.4f}" if first else "TIC"
    im = ax_img.imshow(img, cmap="inferno", interpolation=args.interp)
    fig.colorbar(im, ax=ax_img, fraction=0.046, pad=0.02)
    ax_img.set_title(f"Reference image: {label}\nclick a pixel", fontsize=10)
    ax_img.autoscale(False)
    marker, = ax_img.plot([], [], "+", color="cyan", ms=16, mew=2)

    ax_spec.set_xlabel("m/z")
    ax_spec.set_ylabel("Intensity")
    ax_spec.set_title("Mass spectrum (click a pixel in the image)", fontsize=10)
    ax_spec.grid(alpha=0.25, lw=0.5)
    cursor = ax_spec.axvline(0, color="tab:red", lw=0.8, ls=":", visible=False)
    readout = ax_spec.text(0.99, 0.985, "", transform=ax_spec.transAxes, ha="right", va="top",
                           fontsize=9, family="monospace",
                           bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

    state = {"idx": None, "mz": None, "int": None, "yd": None, "xy": None, "peaks": None,
             "full": None, "xlim": None, "rel": False, "n_labels": args.labels,
             "labels": [], "artist": None, "busy": False, "history": [],
             "pan": None}

    # ---- drawing -----------------------------------------------------------
    def display_y():
        inten = state["int"]
        if state["rel"]:
            base = inten.max() if inten.size and inten.max() > 0 else 1.0
            return inten / base * 100.0
        return inten

    def build_artist():
        if state["artist"] is not None:
            state["artist"].remove()
        mz, yd = state["mz"], state["yd"]
        style = args.style
        if style == "auto":
            style = "stem" if len(mz) < 1500 else "line"
        if style == "stem":
            state["artist"] = ax_spec.vlines(mz, 0, yd, color="k", lw=0.9)
        else:
            state["artist"], = ax_spec.plot(mz, yd, color="k", lw=0.7)
        ax_spec.set_ylabel("Relative intensity (%)" if state["rel"] else "Intensity")
        if not state["rel"]:
            ax_spec.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        else:
            ax_spec.ticklabel_format(axis="y", style="plain")

    def refresh_view():
        """Auto-fit y to the visible window, relabel peaks, update the m/z boxes."""
        if state["idx"] is None or state["busy"]:
            return
        state["busy"] = True
        try:
            mz, yd = state["mz"], state["yd"]
            x0, x1 = ax_spec.get_xlim()
            state["xlim"] = (x0, x1)
            vis = (mz >= x0) & (mz <= x1)
            ymax = yd[vis].max() if vis.any() else 0
            ax_spec.set_ylim(0, ymax * 1.25 if ymax > 0 else 1)
            y1 = ax_spec.get_ylim()[1]

            for a in state["labels"]:
                a.remove()
            state["labels"] = []
            pk = state["peaks"]
            pk = pk[(mz[pk] >= x0) & (mz[pk] <= x1)]
            pk = pk[np.argsort(yd[pk])[::-1]]
            min_gap = (x1 - x0) * 0.012
            chosen = []
            for j in pk:
                if len(chosen) >= state["n_labels"]:
                    break
                if all(abs(mz[j] - mz[c]) >= min_gap for c in chosen):
                    chosen.append(j)
            for j in chosen:
                state["labels"].append(ax_spec.annotate(
                    f"{mz[j]:.4f}", (mz[j], yd[j]), rotation=90, fontsize=8,
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    color="#333", clip_on=True))
            tb_lo.set_val(f"{x0:.4f}")
            tb_hi.set_val(f"{x1:.4f}")
        finally:
            state["busy"] = False
        fig.canvas.draw_idle()

    ax_spec.callbacks.connect("xlim_changed", lambda _a: refresh_view())

    def load_spectrum(i, col, row):
        state.update(idx=i, xy=(col + ds.x0, row + ds.y0))
        state["mz"], state["int"] = ds.spectrum(i)
        state["yd"] = display_y()
        state["peaks"] = find_peak_indices(state["mz"], state["int"])
        mz = state["mz"]
        pad = (mz.max() - mz.min()) * 0.01 if len(mz) > 1 else 1.0
        state["full"] = (mz.min() - pad, mz.max() + pad)
        px, py = state["xy"]
        top = mz[np.argmax(state["int"])] if mz.size else float("nan")
        ax_spec.set_title(f"Pixel x={px}, y={py}   |   TIC {state['int'].sum():.3g}   |   "
                          f"base peak m/z {top:.4f}", fontsize=10)
        state["busy"] = True
        build_artist()
        ax_spec.set_xlim(state["xlim"] if state["xlim"] is not None else state["full"])
        state["busy"] = False
        refresh_view()

    # ---- zoom / pan --------------------------------------------------------
    def set_window(lo, hi):
        if state["idx"] is None or hi <= lo:
            return
        f0, f1 = state["full"]
        if hi - lo >= f1 - f0:
            lo, hi = f0, f1
        else:
            if lo < f0:
                lo, hi = f0, f0 + (hi - lo)
            if hi > f1:
                lo, hi = f1 - (hi - lo), f1
        ax_spec.set_xlim(lo, hi)        # xlim_changed -> refresh_view
        fig.canvas.draw_idle()

    def push_history():
        cur = ax_spec.get_xlim()
        if not state["history"] or state["history"][-1] != cur:
            state["history"].append(cur)
            del state["history"][:-50]

    def zoom_factor(factor, centre):
        x0, x1 = ax_spec.get_xlim()
        push_history()
        set_window(centre - (centre - x0) * factor, centre + (x1 - centre) * factor)

    def go_back(*_):
        if state["history"]:
            set_window(*state["history"].pop())
        elif state["idx"] is not None:
            set_window(*state["full"])

    def full_view(*_):
        if state["idx"] is not None:
            push_history()
            set_window(*state["full"])

    def on_span(lo, hi):                  # rubber-band zoom
        if state["idx"] is None or hi - lo <= 0:
            return
        x0, x1 = ax_spec.get_xlim()
        if (hi - lo) < (x1 - x0) * 0.003:   # a click, not a drag
            return
        push_history()
        set_window(lo, hi)

    try:
        span = SpanSelector(ax_spec, on_span, "horizontal", useblit=True, button=1,
                            props=dict(alpha=0.25, facecolor="tab:blue"))
    except TypeError:                       # older matplotlib
        span = SpanSelector(ax_spec, on_span, "horizontal", useblit=True, button=1,
                            rectprops=dict(alpha=0.25, facecolor="tab:blue"))
    fig._span = span

    def on_scroll(ev):
        if ev.inaxes is ax_spec and state["idx"] is not None:
            zoom_factor(0.75 if ev.button == "up" else 1.0 / 0.75, ev.xdata)

    def on_press(ev):
        if ev.inaxes is ax_spec and state["idx"] is not None:
            if ev.button == 3:
                go_back()
            elif ev.button == 1 and ev.dblclick:
                full_view()
            elif ev.button == 2:
                state["pan"] = (ev.x, ax_spec.get_xlim())
            return
        if ev.inaxes is ax_img and ev.button == 1:
            on_image_click(ev)

    def on_release(ev):
        if ev.button == 2:
            state["pan"] = None

    def on_motion(ev):
        if state["pan"] is not None and ev.x is not None:
            x_start, (p0, p1) = state["pan"]
            dx = (ev.x - x_start) / ax_spec.bbox.width * (p1 - p0)
            set_window(p0 - dx, p1 - dx)
            return
        if ev.inaxes is not ax_spec or state["idx"] is None or state["busy"]:
            return
        mz, yd, pk = state["mz"], state["yd"], state["peaks"]
        x0, x1 = ax_spec.get_xlim()
        j = None
        if len(pk):                          # snap to a nearby peak if there is one
            k = np.searchsorted(mz[pk], ev.xdata)
            cand = [pk[c] for c in (k - 1, k) if 0 <= c < len(pk)]
            best = min(cand, key=lambda c: abs(mz[c] - ev.xdata))
            if abs(mz[best] - ev.xdata) < (x1 - x0) * 0.01:
                j = best
        if j is None:
            k = int(np.clip(np.searchsorted(mz, ev.xdata), 1, len(mz) - 1)) if len(mz) > 1 else 0
            j = min((k - 1, k), key=lambda c: abs(mz[c] - ev.xdata)) if len(mz) > 1 else 0
        rel = state["int"][j] / state["int"].max() * 100 if state["int"].max() > 0 else 0
        cursor.set_xdata([mz[j], mz[j]])
        cursor.set_visible(True)
        readout.set_text(f"m/z {mz[j]:.4f}\nI   {state['int'][j]:.4g}\nrel {rel:.1f}%")
        fig.canvas.draw_idle()

    def on_key(ev):
        if state["idx"] is None or ev.key not in ("a", "d"):
            return
        x0, x1 = ax_spec.get_xlim()
        step = (x1 - x0) * 0.2 * (-1 if ev.key == "a" else 1)
        set_window(x0 + step, x1 + step)

    def on_range_submit(_):
        if state["busy"]:                    # ignore callbacks from our own set_val()
            return
        try:
            push_history()
            set_window(float(tb_lo.text), float(tb_hi.text))
        except ValueError:
            print("m/z min / max must be numbers")

    def on_labels_submit(text):
        try:
            state["n_labels"] = max(0, int(text))
        except ValueError:
            return
        refresh_view()

    def on_toggle_rel(_):
        state["rel"] = not state["rel"]
        b_ri.label.set_text("Intensity: rel %" if state["rel"] else "Intensity: abs")
        if state["idx"] is not None:
            state["yd"] = display_y()
            build_artist()
            refresh_view()
        fig.canvas.draw_idle()

    # ---- image click / change ----------------------------------------------
    def on_image_click(ev):
        if fig.canvas.toolbar is not None and fig.canvas.toolbar.mode != "":
            return
        col, row = int(round(ev.xdata)), int(round(ev.ydata))
        if not (0 <= col < ds.w and 0 <= row < ds.h):
            return
        i = ds.grid[row, col]
        if i < 0:
            ax_spec.set_title(f"No spectrum at x={col + ds.x0}, y={row + ds.y0}", fontsize=10)
            fig.canvas.draw_idle()
            return
        marker.set_data([col], [row])
        load_spectrum(i, col, row)

    def on_submit(text):
        try:
            req = parse_image_request(text, args.tol)
        except ValueError:
            print("Could not read that - use e.g. 760.585, 760.5-760.7, or tic")
            return
        new = ds.range_image(*req) if req else ds.tic_image()
        lab = f"m/z {req[0]:.4f}-{req[1]:.4f}" if req else "TIC"
        im.set_data(new)
        im.set_clim(np.nanmin(new), np.nanmax(new))
        ax_img.set_title(f"Reference image: {lab}\nclick a pixel", fontsize=10)
        fig.canvas.draw_idle()

    # ---- export ------------------------------------------------------------
    def on_export(_):
        if state["idx"] is None:
            print("Click a pixel first.")
            return
        os.makedirs(args.out, exist_ok=True)
        px, py = state["xy"]
        fname = os.path.join(args.out, f"pixel_x{px}_y{py}.csv")
        np.savetxt(fname, np.column_stack([state["mz"], state["int"]]), delimiter=",",
                   header="mz,intensity", comments="")
        print(f"Saved {fname}")

    def on_save_png(_):
        if state["idx"] is None:
            print("Click a pixel first.")
            return
        os.makedirs(args.out, exist_ok=True)
        px, py = state["xy"]
        x0, x1 = ax_spec.get_xlim()
        fname = os.path.join(args.out, f"pixel_x{px}_y{py}_mz{x0:.2f}-{x1:.2f}.png")
        cursor.set_visible(False)
        readout.set_visible(False)
        fig.canvas.draw()
        ext = ax_spec.get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.dpi_scale_trans.inverted()).padded(0.1)
        fig.savefig(fname, dpi=args.save_dpi, bbox_inches=ext)
        readout.set_visible(True)
        fig.canvas.draw_idle()
        print(f"Saved {fname}")

    # ---- widgets -------------------------------------------------------------
    tb = TextBox(ax_box, "Image m/z ", initial="" if args.mz is None else str(args.mz))
    tb.on_submit(on_submit)
    tb_lo = TextBox(ax_lo, "m/z min ", initial="")
    tb_hi = TextBox(ax_hi, "max ", initial="")
    tb_lo.on_submit(on_range_submit)
    tb_hi.on_submit(on_range_submit)
    tb_nl = TextBox(ax_nl, "Labels ", initial=str(args.labels))
    tb_nl.on_submit(on_labels_submit)
    b_bk = Button(ax_bk, "Back")
    b_bk.on_clicked(go_back)
    b_fu = Button(ax_fu, "Full view")
    b_fu.on_clicked(full_view)
    b_ri = Button(ax_ri, "Intensity: abs")
    b_ri.on_clicked(on_toggle_rel)
    b_exp = Button(ax_exp, "Export CSV")
    b_exp.on_clicked(on_export)
    b_png = Button(ax_png, "Save PNG")
    b_png.on_clicked(on_save_png)
    fig._widgets = (tb, tb_lo, tb_hi, tb_nl, b_bk, b_fu, b_ri, b_exp, b_png)

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


if __name__ == "__main__":
    main()