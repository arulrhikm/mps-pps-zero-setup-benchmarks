"""
PPS GPU benchmark — LOCAL pauli_path_gpu runtime (Brev VM workflow).

Runs the 127-qubit, 20-step kicked-Ising/Trotter circuit and sweeps truncation
threshold delta for <Z_62>, writing resumable JSONL results.

This script is intentionally local-only:
  - No BlueQubit API token
  - No bq.run/device="pauli-path.gpu"
  - Uses local pauli-path-gpu module on the VM

Usage:
  python pps_gpu_benchmark.py
  python pps_gpu_benchmark.py --output ../data/pps_gpu_benchmark_h200.jsonl
  python pps_gpu_benchmark.py --fresh

On Brev, ``pps_gpu`` lives next to ``benchmarking`` under ``~/`` (same as
``run_pp.py``). This script adds that parent directory to ``sys.path`` automatically.
Optional: ``export PPS_GPU_HOME=~/pps_gpu`` or the directory that contains ``pps_gpu/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np
from bluequbit.library.helpers.hardware_connectivites import IBM_127_HEAVY_HEX_MAP
from qiskit import QuantumCircuit

# Extended sweep used by the PPS GPU benchmark notebook/results.
DEFAULT_DELTAS = [
    1.0e-2,
    5.0e-3,
    1.0e-3,
    5.0e-4,
    1.0e-4,
    5.0e-5,
    2.5e-5,
    1.0e-5,
    9.0e-6,
    8.0e-6,
    7.0e-6,
    6.0e-6,
    5.0e-6,
    4.5e-6,
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run BlueQubit PPS GPU delta sweep")
    p.add_argument(
        "--output",
        default=None,
        help="Output JSONL path (default: ../data/pps_gpu_benchmark.jsonl).",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Truncate output and start fresh instead of resuming.",
    )
    p.add_argument(
        "--deltas",
        nargs="+",
        type=float,
        default=DEFAULT_DELTAS,
        help="Delta values to sweep (default: extended PPS GPU sweep).",
    )
    p.add_argument(
        "--num-qubits",
        type=int,
        default=127,
        help="Number of qubits (default: 127).",
    )
    p.add_argument(
        "--num-trotter-steps",
        type=int,
        default=20,
        help="Number of Trotter steps (default: 20).",
    )
    p.add_argument(
        "--observable-qubit",
        type=int,
        default=62,
        help="Observable index for <Z_i> (default: 62).",
    )
    p.add_argument(
        "--rx-angle",
        type=float,
        default=float(np.pi / 4),
        help="RX angle (default: pi/4).",
    )
    p.add_argument(
        "--rzz-angle",
        type=float,
        default=float(-np.pi / 2),
        help="RZZ angle (default: -pi/2).",
    )
    return p.parse_args()


def output_path(arg_output: str | None) -> str:
    if arg_output:
        return os.path.abspath(arg_output)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(script_dir), "data", "pps_gpu_benchmark.jsonl")


def load_completed(path: str) -> dict[float, dict]:
    done: dict[float, dict] = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                r = json.loads(s)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok" and "delta" in r and "expectation_value" in r:
                done[float(r["delta"])] = r
    return done


def write_header(path: str, n: int, steps: int, deltas: list[float]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            f"# PPS GPU sweep | backend=pauli-path.gpu | num_qubits={n} | "
            f"num_trotter_steps={steps}\n"
        )
        f.write(f"# deltas={deltas}\n")


def ensure_pps_gpu_import_path() -> None:
    """
    Brev layout: ~/pps_gpu/ package, ~/benchmarking/ repo — not under benchmarking/.
    run_pp.py works from ~ because ~ is on sys.path; runs from ~/benchmarking/... are not.
    """
    env = os.environ.get("PPS_GPU_HOME")
    candidates: list[str] = []
    if env:
        env = os.path.expanduser(env)
        if os.path.basename(env) == "pps_gpu":
            candidates.append(os.path.dirname(os.path.abspath(env)))
        else:
            candidates.append(env)
    home = os.path.expanduser("~")
    candidates.append(home)

    for parent in candidates:
        if not parent:
            continue
        pkg = os.path.join(parent, "pps_gpu")
        if os.path.isdir(pkg):
            if parent not in sys.path:
                sys.path.insert(0, parent)
            return


def _as_float_list(x: Any) -> list[float]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [float(v) for v in x]
    if hasattr(x, "tolist"):
        return [float(v) for v in x.tolist()]
    return [float(x)]


def _as_int_list(x: Any) -> list[int]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    if hasattr(x, "tolist"):
        return [int(v) for v in x.tolist()]
    return [int(x)]


def _looks_like_gate_times(xs: list[float]) -> bool:
    """Gate times are typically small floats; Pauli counts are large ints."""
    if not xs:
        return False
    # Prefer float-ish / small magnitudes as times.
    return max(abs(x) for x in xs) < 1e5 and any(not float(x).is_integer() for x in xs[:8])


def _split_stats_pair(a: Any, b: Any) -> tuple[list[int], list[float]]:
    """
    Brev pps_gpu simulator.run order is:
      ev, _run_time, gate_times, num_paulis, ...
    so nested stats are usually (gate_times, num_paulis), NOT (hist, times).
    Older notebooks used (num_paulis_hist, gate_times).
    """
    a_f, b_f = _as_float_list(a), _as_float_list(b)
    if _looks_like_gate_times(a_f) and not _looks_like_gate_times(b_f):
        return _as_int_list(b), a_f
    if _looks_like_gate_times(b_f) and not _looks_like_gate_times(a_f):
        return _as_int_list(a), b_f
    # Default to VM order: (gate_times, num_paulis)
    return _as_int_list(b), a_f


def run_local_expectation(
    pauli_path_gpu: Any,
    qc: QuantumCircuit,
    pauli_sum: list,
    delta: float,
) -> tuple[float, int, float, list[int], list[float]]:
    """
    Call local get_expectation_value and normalize return shape.

    Supported shapes:
      - 5-tuple (legacy notebook): (ev, num_paulis_hist, gate_times, _, _)
      - 2-tuple (Brev VM): (ev, run_time) OR (ev, (gate_times, num_paulis, ...))
    """
    t0 = time.perf_counter()
    raw = pauli_path_gpu.get_expectation_value(
        qc,
        pauli_sum,
        truncation_threshold=float(delta),
        return_internal_stats=True,
    )
    wall_s = time.perf_counter() - t0

    hist: list[int] = []
    gate_times_s: list[float] = []
    run_time_s: float | None = None

    if isinstance(raw, tuple):
        if len(raw) >= 5:
            # Legacy: (ev, hist, gate_times, ...)
            # Also tolerate VM-like: (ev, run_time, gate_times, num_paulis, ...)
            ev = raw[0]
            if _looks_like_gate_times(_as_float_list(raw[2])) or isinstance(
                raw[1], (int, float, np.floating, np.integer)
            ):
                # VM simulator.run-style packing into get_expectation_value return
                run_time_s = float(raw[1])
                gate_times_s = _as_float_list(raw[2])
                hist = _as_int_list(raw[3])
            else:
                hist = _as_int_list(raw[1])
                gate_times_s = _as_float_list(raw[2])
        elif len(raw) == 2:
            ev, stats = raw
            if isinstance(stats, (int, float, np.floating, np.integer)):
                # (ev, run_time) — no Pauli hist in this return shape
                run_time_s = float(stats)
            elif isinstance(stats, tuple) and len(stats) >= 2:
                hist, gate_times_s = _split_stats_pair(stats[0], stats[1])
            elif isinstance(stats, dict):
                hist = _as_int_list(
                    stats.get(
                        "num_paulis",
                        stats.get("num_paulis_hist", stats.get("max_paulis_hist", [])),
                    )
                )
                gate_times_s = _as_float_list(
                    stats.get("gate_times_s", stats.get("gate_times", []))
                )
                if not hist and "max_paulis" in stats:
                    hist = [int(stats["max_paulis"])]
                if "run_time" in stats or "run_time_s" in stats:
                    run_time_s = float(stats.get("run_time_s", stats.get("run_time")))
            else:
                # Maybe stats itself is the num_paulis vector
                hist = _as_int_list(stats)
        else:
            raise ValueError(
                f"get_expectation_value returned tuple of length {len(raw)}; "
                f"types={[type(x).__name__ for x in raw]}"
            )
    else:
        ev = raw

    ev = float(np.real(ev))
    max_paulis = int(max(hist)) if hist else 0
    if run_time_s is None:
        run_time_s = float(np.sum(gate_times_s)) if gate_times_s else wall_s
    if max_paulis == 0:
        # Keep EV/runtime, but make the bad hist obvious in logs.
        print(
            f"  [warn] max_paulis=0; raw return type="
            f"{type(raw).__name__}"
            + (f" len={len(raw)}" if isinstance(raw, tuple) else "")
            + (
                f" second={type(raw[1]).__name__}"
                if isinstance(raw, tuple) and len(raw) > 1
                else ""
            )
        )
    return ev, max_paulis, float(run_time_s), hist, gate_times_s


def build_circuit(n: int, steps: int, rzz_angle: float, rx_angle: float) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for _ in range(steps):
        for q0, q1 in IBM_127_HEAVY_HEX_MAP:
            qc.rzz(rzz_angle, q0, q1)
        for i in range(n):
            qc.rx(rx_angle, i)
    return qc


def main() -> None:
    args = parse_args()
    out = output_path(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    if args.fresh:
        completed = {}
        write_header(out, args.num_qubits, args.num_trotter_steps, args.deltas)
        print("Starting fresh (--fresh).")
    elif os.path.exists(out):
        completed = load_completed(out)
        print(f"Resuming: {len(completed)} delta points already complete.")
    else:
        completed = {}
        write_header(out, args.num_qubits, args.num_trotter_steps, args.deltas)
        print("Starting fresh.")

    ensure_pps_gpu_import_path()
    try:
        from pps_gpu import pauli_path_gpu
    except Exception as e:
        raise SystemExit(
            "Failed to import local pps_gpu.pauli_path_gpu. "
            "On Brev: source ~/pps-local/bin/activate; expect ~/pps_gpu next to ~/benchmarking. "
            "Or set PPS_GPU_HOME to the folder containing pps_gpu/."
        ) from e

    print("Building circuit...")
    qc = build_circuit(args.num_qubits, args.num_trotter_steps, args.rzz_angle, args.rx_angle)
    print(f"Depth: {qc.depth()}  Gates: {qc.size()}")

    pauli_str = "I" * (args.num_qubits - 1 - args.observable_qubit) + "Z" + "I" * args.observable_qubit
    pauli_sum = [(pauli_str, 1.0)]

    print(f"\n{'=' * 80}")
    print(f"{'delta':<12} {'<Z_62>':<14} {'max_paulis':>12} {'run_time_s':>12}  status")
    print("-" * 80)

    for delta in args.deltas:
        if float(delta) in completed:
            r = completed[float(delta)]
            print(
                f"{delta:<12.2e} {r.get('expectation_value', float('nan')):<14.6f} "
                f"{int(r.get('max_paulis', 0)):>12,} {float(r.get('run_time_s', 0.0)):>12.3f}  skip"
            )
            continue

        try:
            ev, max_paulis, run_time_s, num_paulis_hist, gate_times_s = run_local_expectation(
                pauli_path_gpu,
                qc,
                pauli_sum,
                float(delta),
            )
            run_time_ms = run_time_s * 1000.0
            row = {
                "delta": float(delta),
                "delta_label": f"{float(delta):.2E}",
                "expectation_value": ev,
                "max_paulis": max_paulis,
                "num_paulis_hist": num_paulis_hist,
                "gate_times_s": gate_times_s,
                "run_time_s": run_time_s,
                "run_time_ms": float(run_time_ms),
                "num_qubits": args.num_qubits,
                "num_trotter_steps": args.num_trotter_steps,
                "rx_angle": args.rx_angle,
                "rzz_angle": args.rzz_angle,
                "observable": f"Z_{args.observable_qubit}",
                "backend": "pauli-path.gpu.local",
                "status": "ok",
            }
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(
                f"{delta:<12.2e} {ev:<14.6f} {max_paulis:>12,} {run_time_s:>12.3f}  ok"
            )
        except Exception as e:
            err = {
                "delta": float(delta),
                "delta_label": f"{float(delta):.2E}",
                "error": str(e),
                "backend": "pauli-path.gpu.local",
                "status": "error",
            }
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(err) + "\n")
                f.flush()
            print(f"{delta:<12.2e} {'ERROR':<14} {'-':>12} {'-':>12}  {e}")

    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
