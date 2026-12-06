
import os
import sys

import numpy as np
from scipy.signal import find_peaks

try:
    import plotly.graph_objects as go
except ImportError:
    sys.exit(
        "Plotly is required for interactive plots.\n"
        "Install it with:  pip install plotly"
    )


# ----------------------------- CONFIG -----------------------------
TOP_N = 10              # number of strongest peaks to annotate per spectrum
MIN_PROMINENCE = None   # None -> defaults to 2% of that spectrum's max intensity
MIN_HEIGHT = None       # minimum peak intensity, optional (None = no filter)
MIN_DISTANCE = 1        # minimum samples between peaks
# --------------------------------------------------------------------


def load_spectrum(filepath):
    """Load a two-column (m/z, intensity) whitespace-delimited .xy file."""
    data = np.genfromtxt(filepath, delimiter=None)  # None -> any whitespace
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(
            f"Expected two columns (m/z, intensity), got shape {data.shape}"
        )
    mz, intensity = data.T
    # Sort by m/z in case the file isn't ordered - important for peak finding
    order = np.argsort(mz)
    return mz[order], intensity[order]


def detect_peaks(mz, intensity, top_n=10, min_prominence=None, min_height=None,
                  min_distance=1):
    """
    Find peaks in the spectrum and return the indices of the top_n most
    intense ones (by prominence-ranked detection, then sorted by height).
    """
    if min_prominence is None:
        # Default: only flag peaks that stand out from local noise
        min_prominence = 0.02 * np.max(intensity)

    peak_idx, props = find_peaks(
        intensity,
        prominence=min_prominence,
        height=min_height,
        distance=min_distance,
    )

    if len(peak_idx) == 0:
        return np.array([], dtype=int)

    # Rank by intensity and keep the strongest top_n
    order = np.argsort(intensity[peak_idx])[::-1]
    top_idx = peak_idx[order][:top_n]
    return top_idx

AUTOSCALE_Y_ON_X_ZOOM_JS = """
(function() {
    // Plotly represents large numeric arrays as {dtype, bdata} (base64-
    // packed binary) instead of a plain JS array. Decode back to a typed
    // array; pass through unchanged if it's already array-like.
    function toNumericArray(v) {
        if (v && typeof v.length === "number") { return v; }  // plain or typed array
        if (v && v.dtype && v.bdata) {
            var byteStr = atob(v.bdata);
            var bytes = new Uint8Array(byteStr.length);
            for (var i = 0; i < byteStr.length; i++) {
                bytes[i] = byteStr.charCodeAt(i);
            }
            var Ctor = {
                f8: Float64Array, f4: Float32Array,
                i1: Int8Array, u1: Uint8Array,
                i2: Int16Array, u2: Uint16Array,
                i4: Int32Array, u4: Uint32Array,
            }[v.dtype] || Float64Array;
            return new Ctor(bytes.buffer);
        }
        return v;
    }

    var gd = document.getElementsByClassName('plotly-graph-div')[0];
    if (!gd) { return; }

    var isAutoscaling = false;

    gd.on('plotly_relayout', function(eventdata) {
        if (isAutoscaling) { return; }

        var xr0 = eventdata['xaxis.range[0]'];
        var xr1 = eventdata['xaxis.range[1]'];
        var xAutorange = eventdata['xaxis.autorange'];

        var xData = toNumericArray(gd.data[0].x);
        var yData = toNumericArray(gd.data[0].y);

        var xmin, xmax;
        if (xAutorange) {
            // Manual loop instead of Math.min.apply(null, xData): spreading
            // a 300k+ element array as function arguments blows the JS
            // call stack on "reset axes" / double-click.
            xmin = Infinity;
            xmax = -Infinity;
            for (var j = 0; j < xData.length; j++) {
                if (xData[j] < xmin) { xmin = xData[j]; }
                if (xData[j] > xmax) { xmax = xData[j]; }
            }
        } else if (xr0 !== undefined && xr1 !== undefined) {
            xmin = xr0;
            xmax = xr1;
        } else {
            return; // this relayout wasn't an x-axis range change
        }

        var ymax = -Infinity;
        for (var i = 0; i < xData.length; i++) {
            if (xData[i] >= xmin && xData[i] <= xmax && yData[i] > ymax) {
                ymax = yData[i];
            }
        }
        if (!isFinite(ymax)) { return; }

        isAutoscaling = true;
        Plotly.relayout(gd, {'yaxis.range': [0, ymax * 1.1]}).then(function() {
            isAutoscaling = false;
        });
    });
})();
"""


def plot_spectrum(filename, mz, intensity, peak_idx, out_dir):
    """Build an interactive Plotly figure with hover info and peak labels."""
    fig = go.Figure()

    # Main trace
    fig.add_trace(
        go.Scatter(
            x=mz,
            y=intensity,
            mode="lines",
            name=filename,
            line=dict(width=1),
            hovertemplate="m/z: %{x:.4f}<br>Intensity: %{y:.1f}<extra></extra>",
        )
    )

    # Peak markers + text labels
    if len(peak_idx) > 0:
        fig.add_trace(
            go.Scatter(
                x=mz[peak_idx],
                y=intensity[peak_idx],
                mode="markers+text",
                name="Detected peaks",
                marker=dict(color="crimson", size=7, symbol="triangle-down"),
                text=[f"{m:.4f}" for m in mz[peak_idx]],
                textposition="top center",
                hovertemplate="Peak m/z: %{x:.4f}<br>Intensity: %{y:.1f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"Mass Spectrum: {filename}",
        xaxis_title="m/z",
        yaxis_title="Intensity",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    # Nice UX: drag-to-zoom on x, double-click to reset, scroll wheel disabled by default
    fig.update_xaxes(rangeslider_visible=True)

    out_path = os.path.join(out_dir, os.path.splitext(filename)[0] + ".html")
    fig.write_html(out_path, post_script=AUTOSCALE_Y_ON_X_ZOOM_JS)
    print(f"  saved: {out_path}")

    return out_path


def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(folder, "spectra_html")
    os.makedirs(out_dir, exist_ok=True)

    xy_files = sorted(f for f in os.listdir(folder) if f.endswith(".xy"))
    if not xy_files:
        print(f"No .xy files found in {folder}")
        return

    for filename in xy_files:
        filepath = os.path.join(folder, filename)
        print(f"Processing {filename} ...")
        try:
            mz, intensity = load_spectrum(filepath)
        except Exception as e:
            print(f"  skipped ({e})")
            continue

        peak_idx = detect_peaks(
            mz, intensity,
            top_n=TOP_N,
            min_prominence=MIN_PROMINENCE,
            min_height=MIN_HEIGHT,
            min_distance=MIN_DISTANCE,
        )
        print(f"  found {len(peak_idx)} peak(s) to annotate")

        plot_spectrum(filename, mz, intensity, peak_idx, out_dir)


if __name__ == "__main__":
    main()
