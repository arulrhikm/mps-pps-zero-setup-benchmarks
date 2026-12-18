"""
pps_plot_utils.py  –  Shared data loading & styling for PPS benchmark plots.

All plotting scripts import from here so the colour palette, JSONL parsing,
delta-to-Pauli mapping, and aggregation logic live in exactly one place.
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Optional, Set

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"       # ../data from plots/
PLOT_DIR = Path(__file__).parent.parent / "plots"       # ../plots from plotting/
PAPER_PLOT_DIR = Path(__file__).resolve().parents[2] / "plots"   # repo-root plots/ used by main.tex

# ── Visual identity ────────────────────────────────────────────────────────
BACKENDS = {
    "PPS-GPU": {
        "file":   "pps_gpu_benchmark_h100.jsonl",
        "color":  "#2563EB",   # blue
        "marker": "o",
        "ls":     "-",
        "zorder": 4,
        "label":  "PPS-GPU (BlueQubit)",
        "method": "PPS (BlueQubit)",
    },
    "PPS-CPU": {
        "file":   "pps_cpu_benchmark.jsonl",
        "color":  "#EA580C",   # orange (distinct for performance plots)
        "marker": "o",         # SAME circle for unified method plots
        "ls":     "-",
        "zorder": 3,
        "label":  "PPS-CPU (BlueQubit)",
        "method": "PPS (BlueQubit)",
    },
    "PPS-Qiskit": {
        "file":   "pps_qiskit_benchmark.jsonl",
        "color":  "#0891B2",   # teal (green would collide with PPS-GPU H200)
        "marker": "^",
        "ls":     "-",
        "zorder": 2,
        "label":  "Qiskit pauli-prop, IBM (CPU)",
        "method": "Qiskit pauli-prop (IBM)",
    },
    "PauliPropagation.jl": {
        "file":   "pps_julia_benchmark.jsonl",
        "color":  "#7C3AED",   # purple
        "marker": "D",
        "ls":     "-",
        "zorder": 1,
        "label":  "PauliPropagation.jl (CPU)",
        "method": "PauliPropagation.jl",
    },
}

# NVIDIA cuPauliProp speedups over Qiskit pauli-prop at three truncation
# thresholds, read off the published bar chart in the cuQuantum v25.11 blog
# post (lowell2025cuquantum).  These are NOT measured on our hardware: the
# corresponding runtimes are back-computed as t_qiskit_mean / speedup.
CUPAULIPROP_SPEEDUP_VS_QISKIT = {
    1e-4:   56.0,
    5e-5:   108.0,
    2.5e-5: 177.0,
}

# δ → Max Pauli terms (from GPU benchmark tables)
DELTA_TO_PAULIS = {
    0.01:    664,
    0.005:   2_265,
    0.001:   33_143,
    0.0005:  115_667,
    0.0001:  2_166_786,
    5e-05:   7_566_013,
    2.5e-05: 27_570_927,
    1e-05:   149_411_103,
    9e-06:   181_362_123,
    8e-06:   226_590_774,
    7e-06:   291_693_307,
    6e-06:   390_125_351,
    5e-06:   549_853_786,
    4.5e-06: 670_049_692,
    4.0e-06: 835_195_037,
    3.89453125e-06: 877_874_594,
    3.75e-06: 942_528_237,
    3.5e-06: 1_072_416_000,
    3.35e-06: 1_164_011_900,
    3.3e-06: 1_197_165_670,
    3.28e-06: 1_210_779_755,
    3e-06:   1_470_000_000,
    2.9375e-06: 1_533_354_214,
    2.90625e-06: 1_564_846_523,
    2.8984375e-06: 1_572_933_629,
    2.89453125e-06: 1_527_827_263,
}

# Exact reference value for ⟨Z_62⟩ on the 127-qubit kicked Ising model.
# ── UPDATE THIS with your best high-χ MPS or published value ──
#
# WARNING (2026-07-22): this value is UNVALIDATED and every "error" derived from it inherits
# that.  It is a placeholder, not a measurement, and it is also quoted as fact in
# ../../CONCLUSIONS.md ("exact O = 0.2955").  The sweep in data/pps_gpu_benchmark_h100.jsonl has
# not converged to it: <Z_62> runs 0.2157 (delta=1e-5) -> 0.2521 (5e-6) -> 0.2580 (4.5e-6, 670M
# paths), still climbing monotonically, so the true value is not pinned down by this data.
# No exact statevector baseline exists at 127 qubits.  Treat every epsilon computed against
# O_EXACT as provisional until a high-chi MPS or published reference replaces it.
O_EXACT = 0.2955


# ── Matplotlib house style ─────────────────────────────────────────────────
def apply_style():
    """Call once at top of each script."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family":      "serif",
        "font.size":        11,
        "axes.labelsize":   13,
        "axes.titlesize":   13,
        "legend.fontsize":  9.5,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "0.75",
        "xtick.labelsize":  10,
        "ytick.labelsize":  10,
        "figure.dpi":       150,
        "savefig.dpi":      300,
        "savefig.bbox":     "tight",
        "axes.grid":        False,       # we add grids manually
    })


def save_figure(fig, name, paper_name=None, aliases=()):
    """
    Save a figure to pauli_path_tests/plots/ and, when ``paper_name`` is given,
    to the repo-root plots/ directory that main.tex includes.  ``aliases`` are
    extra filenames written alongside ``name`` in the local plots/ directory.
    """
    outs = [PLOT_DIR / a for a in aliases]
    outs.append(PLOT_DIR / name)
    if paper_name is not None:
        PAPER_PLOT_DIR.mkdir(parents=True, exist_ok=True)
        outs.append(PAPER_PLOT_DIR / paper_name)
    for out in outs:
        fig.savefig(out)
        print(f"Saved {out}")


# ── JSONL helpers ──────────────────────────────────────────────────────────
def load_jsonl(filepath):
    """Load a JSONL benchmark file, skipping # comment headers."""
    records = []
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def aggregate(records):
    """
    Group by delta → compute mean ± std for runtime and expectation value.
    Returns dict of numpy arrays sorted with δ descending (large first).
    """
    by_delta = defaultdict(lambda: {"times_ms": [], "exp_vals": []})
    for r in records:
        if "error" in r:
            continue
        
        # Normalize runtime to ms
        rt_ms = r.get("run_time_ms")
        if rt_ms is None:
            rt_s = r.get("run_time_s")
            if rt_s is not None:
                rt_ms = rt_s * 1000.0
        
        # Expectation value normalization
        ev = r.get("expectation_value")
        
        if rt_ms is not None and ev is not None:
            by_delta[r["delta"]]["times_ms"].append(rt_ms)
            by_delta[r["delta"]]["exp_vals"].append(ev)

    deltas = sorted(by_delta.keys(), reverse=True)
    return {
        "delta":       np.array(deltas),
        "time_s_mean": np.array([np.mean(by_delta[d]["times_ms"]) / 1000 for d in deltas]),
        "time_s_std":  np.array([np.std(by_delta[d]["times_ms"],  ddof=1) / 1000
                                 if len(by_delta[d]["times_ms"]) > 1 else 0
                                 for d in deltas]),
        "exp_mean":    np.array([np.mean(by_delta[d]["exp_vals"]) for d in deltas]),
        "exp_std":     np.array([np.std(by_delta[d]["exp_vals"],  ddof=1)
                                 if len(by_delta[d]["exp_vals"]) > 1 else 0
                                 for d in deltas]),
    }


def build_cupauliprop_series(qiskit_agg: dict) -> dict:
    """
    Derive NVIDIA cuPauliProp runtimes from the published speedups over Qiskit
    pauli-prop: t_cupauliprop = t_qiskit_mean / speedup, one point per entry in
    CUPAULIPROP_SPEEDUP_VS_QISKIT.  No interpolation or extrapolation.

    Recomputing against the live Qiskit aggregate (rather than reading the
    cached numbers in data/pps_nvidia_benchmark.jsonl) keeps this curve
    consistent with the Qiskit curve drawn beside it.
    """
    d_map = {float(d): i for i, d in enumerate(qiskit_agg["delta"])}
    deltas, times = [], []
    for delta, speedup in sorted(CUPAULIPROP_SPEEDUP_VS_QISKIT.items(), reverse=True):
        if delta not in d_map:
            raise SystemExit(f"Missing Qiskit pauli-prop mean runtime for delta={delta}")
        deltas.append(delta)
        times.append(float(qiskit_agg["time_s_mean"][d_map[delta]]) / speedup)
    return {
        "delta":       np.array(deltas, dtype=float),
        "time_s_mean": np.array(times, dtype=float),
    }


def thin_dense_gpu_tail(d: dict) -> dict:
    """
    Same δ subsample as the runtime comparison plot for the dense GPU tail:
    drop 9e-6 … 5e-6; keep 4.5e-6 (~670M) and, when present, 3.28e-06 (~1.2B)
    / 2.89453125e-06 (~1.5B) anchors.
    """
    delta = d["delta"]
    drop_mid_band = {9e-06, 8e-06, 7e-06, 6e-06, 5e-06}
    keep_tail = {4.5e-06, 3.28e-06, 2.89453125e-06}
    mask = (~np.isin(delta, list(drop_mid_band))) & ((delta >= 1e-05) | np.isin(delta, list(keep_tail)))
    return {k: np.asarray(v)[mask] for k, v in d.items()}


def inverted_delta_xlim(plot_data: dict, lo_pad: float = 1.06, hi_pad: float = 0.88) -> tuple[float, float]:
    """xlim (left, right) for δ axes using invert_xaxis: large δ left, small δ right."""
    hi = max(float(np.max(v["delta"])) for v in plot_data.values()) * lo_pad
    lo = min(float(np.min(v["delta"])) for v in plot_data.values()) * hi_pad
    return hi, lo


def load_all_backends(
    backend_keys: Optional[Set[str]] = None,
    pps_gpu_benchmark_filename: Optional[str] = None,
):
    """
    Load & aggregate every backend whose file exists. Returns dict.

    backend_keys: if set, only load these BACKENDS keys (e.g. exclude PPS-CPU).
    pps_gpu_benchmark_filename: if set, use this JSONL for PPS-GPU instead of
        BACKENDS[\"PPS-GPU\"][\"file\"] (e.g. MI300X AMD runs).
    """
    data = {}
    for label, cfg in BACKENDS.items():
        if backend_keys is not None and label not in backend_keys:
            continue
        filename = cfg["file"]
        if label == "PPS-GPU" and pps_gpu_benchmark_filename is not None:
            filename = pps_gpu_benchmark_filename
        fp = DATA_DIR / filename
        if not fp.exists():
            print(f"  [skip] {fp.name} not found")
            continue
        raw = load_jsonl(fp)
        data[label] = aggregate(raw)
        print(f"  [ok]   {label:22s}  {len(data[label]['delta']):2d} delta-values  "
              f"({len(raw)} records)")
    return data


def delta_to_paulis(delta_arr):
    """Map an array of δ values to Pauli counts via nearest-key lookup."""
    out = []
    for d in np.atleast_1d(delta_arr):
        closest = min(DELTA_TO_PAULIS.keys(), key=lambda x: abs(x - d))
        out.append(DELTA_TO_PAULIS[closest])
    return np.array(out, dtype=float)


def pauli_label(n):
    """Pretty-print a Pauli count: 664 → '664', 2.2M → '2M', etc."""
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    if n >= 1e6:
        return f"{n/1e6:.0f}M"
    elif n >= 1e3:
        return f"{n/1e3:.0f}K"
    return str(int(n))


def pauli_tick_label(n: float) -> str:
    """Compact Pauli-count label for top-axis ticks aligned to plotted δ values."""
    n = float(abs(n))
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K" if n >= 10_000 else f"{n / 1e3:.1f}K"
    return str(int(round(n)))


def unique_deltas_from_plot_data(plot_data: dict) -> np.ndarray:
    """Union of all δ values actually plotted (one row per distinct δ)."""
    parts: list[np.ndarray] = []
    for v in plot_data.values():
        d = v.get("delta")
        if d is None or len(d) == 0:
            continue
        parts.append(np.asarray(d, dtype=float).ravel())
    if not parts:
        return np.array([], dtype=float)
    return np.unique(np.concatenate(parts))


def add_pauli_top_axis(ax_host, plot_deltas: Optional[np.ndarray] = None):
    """
    Add a secondary top x-axis: Max Pauli terms vs δ.

    If ``plot_deltas`` is set, every distinct plotted δ (within the host xlim)
    gets a tick labeled with the Pauli count from ``DELTA_TO_PAULIS`` (nearest
    table key via ``delta_to_paulis``). Otherwise use a fixed default tick set.
    Call after ``set_xlim`` on the host axis.
    """
    ax2 = ax_host.twiny()
    ax2.set_xscale("log")
    ax2.set_xlim(ax_host.get_xlim())

    lo, hi = sorted(ax_host.get_xlim())

    if plot_deltas is not None and np.size(plot_deltas) > 0:
        u = np.unique(np.asarray(plot_deltas, dtype=float).ravel())
        u = u[np.logical_and(u >= lo * 0.98, u <= hi * 1.02)]
        u = np.sort(u)
        # Drop ticks closer than 0.15 decades to a kept neighbour so labels do not overlap
        # (keeps the finest delta of each cluster).
        keep = [u[0]]
        for x in u[1:]:
            if np.log10(x) - np.log10(keep[-1]) < 0.15:
                keep[-1] = min(keep[-1], x)
            else:
                keep.append(x)
        u = np.array(keep)
        paulis = delta_to_paulis(u)
        labs = [pauli_tick_label(float(p)) for p in paulis]
        rot = 40 if len(u) > 8 else 0
        fs = 7.5 if len(u) > 10 else 9
        ax2.set_xticks(u)
        ax2.set_xticklabels(labs, fontsize=fs, rotation=rot)
    else:
        tick_deltas = [1e-2, 1e-3, 1e-4, 1e-5, 4.5e-06, 2.89453125e-06]
        tick_labels = ["664", "33K", "2M", "149M", "670M", "1.5B"]
        tick_deltas = [d for d in tick_deltas if lo * 0.9 <= d <= hi * 1.1]
        paired = [(d, lab) for d, lab in zip(tick_deltas, tick_labels) if lo * 0.9 <= d <= hi * 1.1]
        ax2.set_xticks([d for d, _ in paired])
        ax2.set_xticklabels([lab for _, lab in paired], fontsize=9)

    ax2.set_xlabel("Max Pauli Terms", fontsize=11, labelpad=2)
    ax2.tick_params(direction="in", length=4)
    ax2.minorticks_off()
    return ax2