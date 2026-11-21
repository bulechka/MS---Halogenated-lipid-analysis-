"""
mean_spectrum_html.py - interactive HTML view of the mean spectrum of an imzML file.

  - Drag to zoom into an m/z window (mouse wheel / pinch also zooms, shift-drag pans).
  - The y-axis RESCALES AUTOMATICALLY to the tallest peak inside the visible m/z window,
    so small peaks become readable as you zoom in.
  - The most intense peaks in view are labelled with their m/z; more labels appear as you zoom.
  - Double-click to reset the view. Hover to read m/z and intensity.
  - Camera button saves a high-resolution PNG of the current view.

Mean spectrum
  - continuous-mode files : intensities are averaged on the file's native m/z axis (exact).
  - processed-mode files  : spectra are summed into bins of --bin Da and averaged.
  Intensities are raw (not normalised).

Usage:
    python mean_spectrum_html.py sample.imzML
    python mean_spectrum_html.py sample.imzML --bin 0.005 --labels 20 --out my_spectrum.html

Requires: pip install pyimzml numpy scipy plotly
"""
import argparse
import json
import os
import webbrowser
import numpy as np
import plotly.graph_objects as go
from scipy.signal import find_peaks
from pyimzml.ImzMLParser import ImzMLParser

# >>> SET YOUR FILE PATH HERE (used when no path is given on the command line) <<<
FILE_PATH = r"/Users/biana/Desktop/BTR code/bromine vapour sample/Bianka_1_image_unstained.imzML"   # e.g. r"/Users/me/data/sample.imzML"


def mean_spectrum(p, bin_width, max_spectra):
    n = len(p.coordinates)
    idx = np.arange(n)
    if max_spectra and max_spectra < n:
        idx = np.unique(np.linspace(0, n - 1, max_spectra).astype(int))
    continuous = len(set(p.mzOffsets)) == 1

    if continuous:
        print(f"Continuous-mode file: averaging {len(idx)} spectra on the native m/z axis ...")
        mz = np.asarray(p.getspectrum(0)[0], dtype=np.float64)
        acc = np.zeros(len(mz))
        for k, i in enumerate(idx):
            acc += np.asarray(p.getspectrum(int(i))[1], dtype=np.float64)
            if (k + 1) % 5000 == 0:
                print(f"  {k + 1}/{len(idx)}")
        return mz, acc / len(idx)

    print(f"Processed-mode file: binning {len(idx)} spectra at {bin_width} Da ...")
    lo, hi = np.inf, -np.inf
    for i in idx:
        m = p.getspectrum(int(i))[0]
        lo, hi = min(lo, float(m.min())), max(hi, float(m.max()))
    nbins = int(np.ceil((hi - lo) / bin_width)) + 1
    acc = np.zeros(nbins)
    for k, i in enumerate(idx):
        m, s = p.getspectrum(int(i))
        b = ((np.asarray(m) - lo) / bin_width).astype(np.int64)
        acc += np.bincount(b, weights=np.asarray(s, dtype=np.float64), minlength=nbins)[:nbins]
        if (k + 1) % 5000 == 0:
            print(f"  {k + 1}/{len(idx)}")
    mz = lo + (np.arange(nbins) + 0.5) * bin_width
    return mz, acc / len(idx)


def sig(a, digits=5):
    """Round to significant digits to keep the HTML small."""
    return [float(f"{v:.{digits}g}") for v in a]


# JavaScript run inside the page: rescales y to the visible window and labels top peaks.
JS = """
(function () {
  var gd = document.getElementById('{plot_id}');
  var x = gd.data[0].x, y = gd.data[0].y;
  var PEAKS = __PEAKS__;          // [[mz, intensity], ...] sorted by mz
  var NLABELS = __NLABELS__;
  var busy = false;

  function lowerBound(a, v) {
    var lo = 0, hi = a.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
  }

  function update(ev) {
    if (busy) return;
    var x0, x1;
    if (ev['xaxis.range[0]'] !== undefined) { x0 = ev['xaxis.range[0]']; x1 = ev['xaxis.range[1]']; }
    else if (ev['xaxis.range'] !== undefined) { x0 = ev['xaxis.range'][0]; x1 = ev['xaxis.range'][1]; }
    else if (ev['xaxis.autorange']) { x0 = x[0]; x1 = x[x.length - 1]; }
    else return;

    // y-range: tallest point in view
    var i0 = lowerBound(x, x0), i1 = Math.min(lowerBound(x, x1), x.length - 1);
    var ymax = 0;
    for (var i = i0; i <= i1; i++) if (y[i] > ymax) ymax = y[i];
    if (ymax <= 0) ymax = 1;

    // labels: strongest peaks in view, skipping ones too close to an already labelled peak
    var inView = PEAKS.filter(function (p) { return p[0] >= x0 && p[0] <= x1; });
    inView.sort(function (a, b) { return b[1] - a[1]; });
    var minGap = (x1 - x0) * 0.012, chosen = [];
    for (var k = 0; k < inView.length && chosen.length < NLABELS; k++) {
      var ok = true;
      for (var j = 0; j < chosen.length; j++)
        if (Math.abs(chosen[j][0] - inView[k][0]) < minGap) { ok = false; break; }
      if (ok) chosen.push(inView[k]);
    }
    var anns = chosen.map(function (p) {
      return { x: p[0], y: p[1], text: p[0].toFixed(4), showarrow: false, textangle: -90,
               yshift: 28, font: { size: 10, color: '#444' } };
    });

    busy = true;
    Plotly.relayout(gd, { 'yaxis.range': [0, ymax * 1.18], annotations: anns })
      .then(function () { busy = false; }, function () { busy = false; });
  }

  gd.on('plotly_relayout', update);
  update({ 'xaxis.autorange': true });
})();
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=FILE_PATH,
                    help="path to .imzML file (defaults to FILE_PATH in the script)")
    ap.add_argument("--bin", type=float, default=0.01,
                    help="bin width in Da (processed-mode files only)")
    ap.add_argument("--max-spectra", type=int, default=None,
                    help="average only this many evenly spaced spectra (faster on huge files)")
    ap.add_argument("--prominence", type=float, default=0.002,
                    help="peak-label detection: min prominence as a fraction of the max (default 0.002)")
    ap.add_argument("--labels", type=int, default=15, help="max peak labels shown in view")
    ap.add_argument("--out", default=None, help="output HTML file (default: <name>_mean_spectrum.html)")
    ap.add_argument("--cdn", action="store_true",
                    help="load plotly.js from the internet instead of embedding it (smaller file)")
    ap.add_argument("--no-open", action="store_true", help="do not open the file in the browser")
    args = ap.parse_args()

    p = ImzMLParser(args.file)
    stem = os.path.splitext(os.path.basename(args.file))[0]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.file)),
                                   f"{stem}_mean_spectrum.html")

    mz, inten = mean_spectrum(p, args.bin, args.max_spectra)

    pk, _ = find_peaks(inten, prominence=inten.max() * args.prominence)
    peaks = [[round(float(mz[i]), 5), float(f"{inten[i]:.5g}")] for i in pk]
    print(f"{len(mz)} points, {len(peaks)} labelled-peak candidates")

    fig = go.Figure(go.Scattergl(
        x=sig(mz, 9), y=sig(inten, 5), mode="lines", line=dict(color="#222", width=1),
        hovertemplate="m/z %{x:.4f}<br>Intensity %{y:.4g}<extra></extra>"))
    fig.update_layout(
        template="plotly_white",
        title=f"Mean spectrum - {os.path.basename(args.file)}",
        xaxis=dict(title="m/z", showspikes=True, spikethickness=1),
        yaxis=dict(title="Mean intensity", exponentformat="e", rangemode="tozero"),
        margin=dict(l=70, r=30, t=60, b=60), height=650, hovermode="x",
    )

    js = JS.replace("__PEAKS__", json.dumps(peaks)).replace("__NLABELS__", str(args.labels))
    fig.write_html(
        out, post_script=js, include_plotlyjs="cdn" if args.cdn else True,
        config=dict(scrollZoom=True, displaylogo=False,
                    toImageButtonOptions=dict(format="png", filename=f"{stem}_mean_spectrum", scale=3)))
    print(f"Saved {out}")
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()