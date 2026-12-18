"""
pps_runtime_comparison_gpu_hw.py
════════════════════════════════
PPS-GPU runtime vs δ for measured hardware: NVIDIA H100, AMD MI300X, NVIDIA H200.

Uses the same dense mid-band thinning as the other PPS plots, then keeps
4.5e-6 (~670M) plus each series' finest *valid* δ. Invalid points (errors,
collapsed expectation) are dropped before plotting.

H200 note: the 2.89453125e-06 (~1.5B) run was corrupt (⟨Z⟩=0, runtime
regressed) and was removed from data; the next largest valid H200 point is
3.28e-06 (~1.21B). MI300X keeps its valid ~1.5B point.

Output: plots/pps_runtime_comparison_gpu_hw.png
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pps_plot_utils as U


GPU_SERIES = [
    (
        "pps_gpu_benchmark_h100.jsonl",
        {
            "label": "PPS-GPU NVIDIA H100 (BlueQubit)",
            "marker": "o",
            "color": "#2563EB",
            "zorder": 5,
        },
    ),
    (
        "pps_gpu_benchmark_mi300x.jsonl",
        {
            "label": "PPS-GPU AMD MI300X (BlueQubit)",
            "marker": "s",
            "color": "#DC2626",
            "zorder": 5,
        },
    ),
    (
        "pps_gpu_benchmark_h200.jsonl",
        {
            "label": "PPS-GPU NVIDIA H200 (BlueQubit)",
            "marker": "^",
            "color": "#059669",
            "zorder": 5,
        },
    ),
]

DROP_MID_BAND = {9e-06, 8e-06, 7e-06, 6e-06, 5e-06}
ANCHOR_670M = 4.5e-06


def valid_records(raw: list[dict]) -> list[dict]:
    """Keep only successful runs with a sane expectation value."""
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
    """
    Drop dense mid-band markers; keep all δ >= 1e-5, the 670M anchor,
    and the finest remaining δ for this series.
    """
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


U.apply_style()
print("Loading GPU hardware benchmarks...")
plot_data = {}
for filename, cfg in GPU_SERIES:
    fp = U.DATA_DIR / filename
    if not fp.exists():
        print(f"  [skip] {filename} (missing)")
        continue
    raw = valid_records(U.load_jsonl(fp))
    agg = thin_gpu_hw(U.aggregate(raw))
    plot_data[cfg["label"]] = agg
    finest = float(np.min(agg["delta"])) if len(agg["delta"]) else float("nan")
    print(
        f"  [ok]   {cfg['label']:<42} "
        f"{len(agg['delta']):2d} delta-values  ({len(raw)} records)  "
        f"finest={finest:.3e}"
    )

if not plot_data:
    raise SystemExit("No GPU benchmark JSONL files found under data/")

fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")

for label, d in plot_data.items():
    cfg = next(c for fn, c in GPU_SERIES if c["label"] == label)
    ax.plot(
        d["delta"],
        d["time_s_mean"],
        marker=cfg["marker"],
        linestyle="-",
        linewidth=1.6,
        color=cfg["color"],
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=7,
        label=label,
        zorder=cfg["zorder"],
    )

ax.set_yscale("log")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlim(*U.inverted_delta_xlim(plot_data))
ax.set_ylabel("Run Time (s)")
ax.set_xlabel(r"Truncation Threshold ($\delta$)")
ax.set_title(
    "PPS-GPU Runtime vs Truncation Threshold (H100 / MI300X / H200)",
    loc="center",
    fontweight="bold",
    pad=10,
)
ax.grid(True, which="major", ls="--", alpha=0.35)
ax.grid(True, which="minor", ls=":", alpha=0.15)

handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc="upper left")

U.add_pauli_top_axis(ax, U.unique_deltas_from_plot_data(plot_data))

out = U.PLOT_DIR / "pps_runtime_comparison_gpu_hw.png"
fig.savefig(out)
print(f"\nSaved {out.name}")
plt.close(fig)
