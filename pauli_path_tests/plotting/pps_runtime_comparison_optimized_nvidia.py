"""
pps_runtime_comparison_optimized_nvidia.py
══════════════════════════════════════════
Same layout as ``pps_runtime_comparison_optimized.png`` (optimized PPS-GPU,
CPU, Qiskit, Julia) plus **three measured NVIDIA points** estimated from
your measured speedups over PPS-Qiskit at three cutoffs (bar-chart reference):

  δ = 1e-4   → 56×
  δ = 5e-5   → 108×
  δ = 2.5e-5 → 177×

Runtime at each δ is ``t_qiskit_mean / published_speedup``.
No interpolation or extrapolation is used.

The speedups and the derivation now live in ``pps_plot_utils`` so this script
and the paper figure (``pps_runtime_comparison.py``) share one definition.

Output: plots/pps_runtime_comparison_optimized_nvidia.png
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pps_plot_utils as U


def _thin_dense_gpu_tail(d: dict) -> dict:
    """
    Keep all points except the ultra-dense low-delta tail, where we keep
    representative anchors to reduce marker clutter.
    """
    delta = d["delta"]
    # Remove points in the mid-band (149M .. 670M) to reduce clutter.
    drop_mid_band = {9e-06, 8e-06, 7e-06, 6e-06, 5e-06}
    keep_tail = {4.5e-06, 2.89453125e-06}
    mask = (~np.isin(delta, list(drop_mid_band))) & ((delta >= 1e-05) | np.isin(delta, list(keep_tail)))
    return {k: np.asarray(v)[mask] for k, v in d.items()}


# ── Load ───────────────────────────────────────────────────────────────────
U.apply_style()
print("Loading benchmarks...")
data = U.load_all_backends()

optimized_gpu_fp = U.DATA_DIR / "pps_gpu_optimized_benchmark.jsonl"
mi300x_label = "PPS-GPU AMD MI300X (BlueQubit)"
if optimized_gpu_fp.exists():
    optimized_gpu_raw = U.load_jsonl(optimized_gpu_fp)
    data[mi300x_label] = U.aggregate(optimized_gpu_raw)
    print(
        "  [ok]   PPS-GPU AMD MI300X       "
        f"{len(data[mi300x_label]['delta']):2d} delta-values  "
        f"({len(optimized_gpu_raw)} records)"
    )

if "PPS-Qiskit" not in data:
    raise SystemExit("Qiskit pauli-prop data required to derive cuPauliProp runtimes")

nvidia_series = U.build_cupauliprop_series(data["PPS-Qiskit"])
print(
    f"  [ok]   cuPauliProp (from Qiskit / speedup)  {len(nvidia_series['delta']):2d} delta-values"
)

# ── Figure ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")

series_cfg = [
    ("PPS-GPU", {"label": "PPS-GPU NVIDIA H100 (BlueQubit)", "marker": "o", "color": "#2563EB", "zorder": 5}),
    (mi300x_label, {"label": mi300x_label, "marker": "s", "color": "#DC2626", "zorder": 5}),
    ("PPS-CPU", {"label": "PPS-CPU (BlueQubit)", "marker": "o", "color": "#EA580C", "zorder": 4}),
    ("PPS-Qiskit", {"label": "Qiskit pauli-prop, IBM (CPU)", "marker": "^", "color": "#0891B2", "zorder": 3}),
    ("PauliPropagation.jl", {"label": "PauliPropagation.jl (CPU)", "marker": "D", "color": "#7C3AED", "zorder": 2}),
]

for label, cfg in series_cfg:
    if label not in data:
        continue
    d = data[label]
    if label in {"PPS-GPU", mi300x_label}:
        d = _thin_dense_gpu_tail(d)
    ax.plot(
        d["delta"],
        d["time_s_mean"],
        marker=cfg.get("marker", "o"),
        linestyle="-",
        linewidth=1.6,
        color=cfg.get("color", "#333333"),
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=7,
        label=cfg.get("label", label),
        zorder=cfg.get("zorder", 1),
    )

# NVIDIA (three measured points only)
ax.plot(
    nvidia_series["delta"],
    nvidia_series["time_s_mean"],
    marker="D",
    linestyle="-",
    linewidth=1.2,
    color="#111111",
    markeredgecolor="white",
    markeredgewidth=0.6,
    markersize=7,
    label="cuPauliProp (NVIDIA GPU, published)",
    zorder=5,
)

ax.set_yscale("log")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_ylabel("Run Time (s)")
ax.set_xlabel(r"Truncation Threshold ($\delta$)")
ax.set_title(
    "Run Time vs Truncation Threshold",
    loc="center",
    fontweight="bold",
    pad=35,
)
ax.grid(True, which="major", ls="--", alpha=0.35)
ax.grid(True, which="minor", ls=":", alpha=0.15)

handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc="upper left")

ax_top = U.add_pauli_top_axis(ax)

if mi300x_label in data:
    gpu_min = data[mi300x_label]["delta"].min()
    other_mins = [data[l]["delta"].min() for l in data if l != mi300x_label]
    cpu_boundary = min(other_mins) if other_mins else gpu_min
    if gpu_min < cpu_boundary:
        ax.axvspan(
            gpu_min,
            cpu_boundary,
            alpha=0.06,
            color="#2563EB",
            zorder=0,
        )

out = U.PLOT_DIR / "pps_runtime_comparison_optimized_nvidia.png"
fig.savefig(out)
print(f"\nSaved {out.name}")
plt.close(fig)
