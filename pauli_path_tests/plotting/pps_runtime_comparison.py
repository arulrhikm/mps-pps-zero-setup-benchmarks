"""
pps_runtime_comparison.py
═════════════════════════
PPS runtime vs truncation threshold δ across backends, with BlueQubit
PPS-GPU split by measured hardware (NVIDIA H100, AMD MI300X, NVIDIA H200).

Keeps PPS-CPU, Qiskit pauli-prop, and PauliPropagation.jl for the cross-platform
comparison, and overlays the three GPU SKUs on the same axes.

Also overlays NVIDIA cuPauliProp (dashed black, three points).  Those runtimes
are not measured here: they are derived from the speedups over Qiskit
pauli-prop published in the cuQuantum v25.11 blog post.  See
U.build_cupauliprop_series.

Outputs:
  plots/pps_runtime_comparison_optimized.png
  plots/pps_runtime_comparison.png
  (and, if present, ../../plots/pp_runtime_comparison.png for the paper)
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pps_plot_utils as U

GPU_HW = [
    (
        "pps_gpu_benchmark_h100.jsonl",
        {
            "label": "PPS-GPU NVIDIA H100 (BlueQubit)",
            "marker": "o",
            "color": "#2563EB",
            "zorder": 6,
        },
    ),
    (
        "pps_gpu_benchmark_mi300x.jsonl",
        {
            "label": "PPS-GPU AMD MI300X (BlueQubit)",
            "marker": "s",
            "color": "#DC2626",
            "zorder": 6,
        },
    ),
    (
        "pps_gpu_benchmark_h200.jsonl",
        {
            "label": "PPS-GPU NVIDIA H200 (BlueQubit)",
            "marker": "^",
            "color": "#059669",
            "zorder": 6,
        },
    ),
]

DROP_MID_BAND = {9e-06, 8e-06, 7e-06, 6e-06, 5e-06}
ANCHOR_670M = 4.5e-06


def valid_gpu_records(raw: list[dict]) -> list[dict]:
    out = []
    for r in raw:
        if r.get("status") == "error" or "error" in r:
            continue
        if "expectation_value" not in r:
            continue
        ev = float(r["expectation_value"])
        if not np.isfinite(ev) or abs(ev) < 1e-12:
            continue
        out.append(r)
    return out


def thin_gpu_hw(d: dict) -> dict:
    delta = np.asarray(d["delta"], dtype=float)
    if delta.size == 0:
        return d
    finest = float(np.min(delta))
    keep = (
        (~np.isin(delta, list(DROP_MID_BAND)))
        & (
            (delta >= 1e-05)
            | np.isclose(delta, ANCHOR_670M)
            | np.isclose(delta, finest)
        )
    )
    return {k: np.asarray(v)[keep] for k, v in d.items()}


def plot_series(ax, d: dict, cfg: dict) -> None:
    ax.plot(
        d["delta"],
        d["time_s_mean"],
        marker=cfg.get("marker", "o"),
        linestyle=cfg.get("ls", "-"),
        linewidth=1.6,
        color=cfg.get("color", "#333333"),
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=7,
        label=cfg.get("label"),
        zorder=cfg.get("zorder", 1),
    )


U.apply_style()
print("Loading benchmarks...")
# CPU / Qiskit / Julia only from the shared loader (GPU comes from HW files).
data = U.load_all_backends(backend_keys={"PPS-CPU", "PPS-Qiskit", "PauliPropagation.jl"})

plot_data: dict = {}
fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")

# Hardware GPU overlays first (higher visual priority in legend order below).
for filename, cfg in GPU_HW:
    fp = U.DATA_DIR / filename
    if not fp.exists():
        print(f"  [skip] {filename} (missing)")
        continue
    raw = valid_gpu_records(U.load_jsonl(fp))
    agg = thin_gpu_hw(U.aggregate(raw))
    plot_data[cfg["label"]] = agg
    plot_series(ax, agg, cfg)
    print(
        f"  [ok]   {cfg['label']:<42} "
        f"{len(agg['delta']):2d} delta-values  ({len(raw)} records)"
    )

# Remaining backends
for label in ("PPS-CPU", "PPS-Qiskit", "PauliPropagation.jl"):
    if label not in data:
        continue
    cfg = U.BACKENDS[label]
    d = data[label]
    plot_data[label] = d
    plot_series(ax, d, {**cfg, "label": cfg.get("label", label)})

# NVIDIA cuPauliProp: three published points, derived from the Qiskit means.
# Deliberately kept out of plot_data — that dict drives the x-limits, the Pauli
# top-axis ticks, and the GPU-only shading, which should reflect measured runs
# only.  Its three delta values already appear in the other series anyway.
if "PPS-Qiskit" in data:
    cupauliprop = U.build_cupauliprop_series(data["PPS-Qiskit"])
    plot_series(
        ax,
        cupauliprop,
        {
            "label": "cuPauliProp (NVIDIA GPU, published)",
            "marker": "D",
            "color": "#111111",
            "ls": "--",
            "zorder": 7,
        },
    )
    print(
        f"  [ok]   {'cuPauliProp (NVIDIA, published)':<42} "
        f"{len(cupauliprop['delta']):2d} delta-values  (derived from Qiskit means)"
    )

ax.set_yscale("log")
ax.set_xscale("log")
ax.invert_xaxis()
if plot_data:
    ax.set_xlim(*U.inverted_delta_xlim(plot_data))
ax.set_ylabel("Run Time (s)")
ax.set_xlabel(r"Truncation Threshold ($\delta$)")
ax.set_title(
    "Run Time vs Truncation Threshold",
    loc="center",
    fontweight="bold",
    pad=10,
)
ax.grid(True, which="major", ls="--", alpha=0.35)
ax.grid(True, which="minor", ls=":", alpha=0.15)

handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=8.5)

U.add_pauli_top_axis(
    ax,
    U.unique_deltas_from_plot_data(plot_data) if plot_data else None,
)

# Shade GPU-only regime using the finest GPU delta across HW series.
gpu_labels = [c["label"] for _, c in GPU_HW if c["label"] in plot_data]
if gpu_labels:
    gpu_min = min(float(np.min(plot_data[l]["delta"])) for l in gpu_labels)
    other = [float(np.min(plot_data[l]["delta"])) for l in plot_data if l not in gpu_labels]
    cpu_boundary = min(other) if other else gpu_min
    if gpu_min < cpu_boundary:
        ax.axvspan(gpu_min, cpu_boundary, alpha=0.06, color="#2563EB", zorder=0)

U.save_figure(
    fig,
    "pps_runtime_comparison.png",
    paper_name="pp_runtime_comparison.png",
    aliases=("pps_runtime_comparison_optimized.png",),   # legacy filename
)
plt.close(fig)
