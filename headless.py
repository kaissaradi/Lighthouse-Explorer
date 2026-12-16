#!/usr/bin/env python
"""Headless Lighthouse-Explorer driver.

Runs ``core.lh_qc_pipeline.run_qc_pipeline`` over a channel list without the
PyQt5 GUI and dumps each channel's ``final_times`` (the LH ground truth) to a
single .npz, plus a JSON summary.

Must run in the ``lighthouse_qc`` conda env.  Lighthouse has no editable
install, so this script puts its own directory on ``sys.path`` -- no
PYTHONPATH needed.

The load path mirrors ``gui/qc_worker.RecordingLoaderWorker``: map the file
copy-on-write, estimate per-segment baselines, subtract them in place, *then*
run QC.  The baseline subtraction is not optional -- ``run_qc_pipeline``
thresholds on absolute ADC counts, so un-baselined Litke data (DC offset of a
few hundred counts) rejects every channel at valley detection.

``--highpass HZ`` replaces the baseline step with a zero-phase 3rd-order
Butterworth high-pass, channel by channel (the filter MEA-fieldlab's
qa_lighthouse.py uses). Zero phase means spike times do not move. The default
is unfiltered, which is what every earlier Lighthouse ground truth used.

All spike times written (``.npz`` and Phy) count from the first sample of the
RECORDING, not of the loaded window, so ``--start-min`` output lines up with
sorts of the whole file. ``meta.sample_offset`` records the window start.

QC workers are held at 1 by default: higher values hit Numba/TBB fork problems
and the process can be killed (see LH docs/debug/batch_qc_freeze_handoff.md).

Example
-------
    conda activate lighthouse_qc
    python scripts/lh_headless.py \
        --bin 06-03-spikesortertestdata/chunk1.bin \
        --n-channels 519 --channels 0-63 \
        --duration-min 1 \
        --out lighthouse/chunk1_ch0-63.npz \
        --export-phy lighthouse/chunk1_ch0-63_phy --array litke519_30um
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

DEFAULT_LH_ROOT = os.path.dirname(os.path.abspath(__file__))

# Mirrors gui/qc_worker.py
BASELINE_SEGMENT_LEN = 100_000

# What the GUI actually runs.  ``LoadPanel.get_params`` returns these four QC
# knobs from its widgets and ``MainWindow.on_load_requested`` does
# ``lh_params.update(params)``, so the widget values -- not DEFAULT_PARAMS --
# are what every GUI batch has ever used.  Two of the four disagree with
# DEFAULT_PARAMS, and both are acceptance knobs, so a headless run on
# DEFAULT_PARAMS is not comparable to a GUI batch.  Values read off
# gui/panels.py setValue() calls (lines 123/129/134/139).
GUI_PARAMS = {
    "min_valid_count": 300,      # DEFAULT_PARAMS: 50
    "support_min_bl_bulk": 0.70,  # same as DEFAULT_PARAMS
    "min_trough": -2000,         # DEFAULT_PARAMS: -2500
    "bin_width": 10.0,           # same as DEFAULT_PARAMS
}


def baseline_stride(n_samples: int, fs: float) -> int:
    """Longer recordings get a coarser subsample; QC only needs approximate
    baselines.  Copied from ``qc_worker.RecordingLoaderWorker``."""
    minutes = n_samples / max(1.0, float(fs)) / 60.0
    if minutes > 30:
        return 100
    if minutes > 10:
        return 50
    if minutes > 2:
        return 20
    return 10


def window_start(path: str, n_channels: int, dtype: str, start_min: float,
                 fs: float) -> tuple[int, int | None]:
    """(first sample of the loaded window, Litke array_id or None).

    Same arithmetic as core.loader: int(start_min * 60 * fs), clamped to the
    recording length.
    """
    start = int(start_min * 60.0 * fs)
    if os.path.isdir(path):
        import bin2py
        reader = bin2py.PyBinFileReader(path, is_row_major=True)
        total, array_id = int(reader.length), int(reader.header.array_id)
    else:
        total = os.path.getsize(path) // (n_channels * np.dtype(dtype).itemsize)
        array_id = None
    return max(0, min(start, total)), array_id


def highpass_inplace(raw: np.ndarray, hz: float, fs: float, threads: int = 4) -> None:
    """Zero-phase 3rd-order Butterworth high-pass, written back as int16."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.signal import butter, sosfiltfilt

    sos = butter(3, float(hz), btype="high", fs=float(fs), output="sos")

    def one(c):
        y = sosfiltfilt(sos, np.asarray(raw[:, c], dtype=np.float64))
        np.clip(np.rint(y), -32768, 32767, out=y)
        raw[:, c] = y.astype(np.int16)

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as ex:
        list(ex.map(one, range(raw.shape[1])))


def parse_channels(spec: str, n_channels: int) -> list[int]:
    """Parse ``all``, ``0-63``, ``1,5,9`` or a mix into a sorted channel list."""
    spec = (spec or "all").strip()
    if spec == "all":
        return list(range(n_channels))

    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))

    bad = [c for c in out if c < 0 or c >= n_channels]
    if bad:
        raise SystemExit(f"channels out of range [0,{n_channels}): {sorted(bad)}")
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, help="raw int16 .bin/.dat, time-major [T, C]")
    ap.add_argument("--n-channels", type=int, required=True)
    ap.add_argument("--channels", default="all", help="'all', '0-63', '1,5,9' (default: all)")
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--fs", type=float, default=20_000.0)
    ap.add_argument("--dtype", default="int16")
    ap.add_argument("--start-min", type=float, default=0.0)
    ap.add_argument("--duration-min", type=float, default=None,
                    help="minutes to load; omit for the whole file")
    ap.add_argument("--workers", type=int, default=1,
                    help="QC workers. Keep at 1 -- see module docstring.")
    ap.add_argument("--native-threads", type=int, default=1,
                    help="BLAS/OpenMP threads per channel")
    ap.add_argument("--no-baseline", action="store_true",
                    help="skip baseline subtraction (only if the file is already "
                         "baselined; otherwise every channel rejects)")
    ap.add_argument("--highpass", type=float, default=0.0, metavar="HZ",
                    help="zero-phase high-pass at HZ (e.g. 300) instead of the "
                         "baseline step; default 0 = unfiltered")
    ap.add_argument("--filter-threads", type=int, default=4,
                    help="threads for --highpass (default 4)")
    ap.add_argument("--gui-defaults", action="store_true",
                    help="use the GUI's effective parameters instead of "
                         "DEFAULT_PARAMS (see GUI_PARAMS)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="override a DEFAULT_PARAMS entry, repeatable. "
                         "Values are parsed as JSON, e.g. --param min_trough=-200")
    ap.add_argument("--export-phy", default=None, metavar="DIR",
                    help="also write a Phy/Kilosort folder via core.ks_export "
                         "(one unit per accepted channel); needs --array")
    ap.add_argument("--array", "--channel-positions", dest="array", default=None,
                    help="electrode layout for --export-phy: litke512_60um, "
                         "litke519_30um, litke519_120um, or a channel_positions.npy")
    ap.add_argument("--lh-root", default=DEFAULT_LH_ROOT)
    args = ap.parse_args()

    if args.workers != 1:
        print(f"WARNING: workers={args.workers}; LH is only validated at 1.", file=sys.stderr)

    lh_root = os.path.abspath(args.lh_root)
    if not os.path.isdir(os.path.join(lh_root, "core")):
        raise SystemExit(f"no Lighthouse core/ under {lh_root}")
    sys.path.insert(0, lh_root)

    from core import native_thread_limits
    from core import loader
    from core.lh_qc_pipeline import (
        DEFAULT_PARAMS,
        compute_baselines_int16_deriv_robust,
        run_qc_pipeline,
        scale_count_params,
        subtract_segment_baselines_int16,
    )

    channels = parse_channels(args.channels, args.n_channels)

    from core.geometry import load_positions
    positions = None
    if args.export_phy:
        if not args.array:
            raise SystemExit("--export-phy needs --array (there is no safe default layout)")
        positions = load_positions(args.array, args.n_channels)   # fail before the load
    start_sample, array_id = window_start(args.bin, args.n_channels, args.dtype,
                                          args.start_min, args.fs)
    if array_id is not None:
        print(f"Litke header array_id {array_id}")

    if os.path.isdir(args.bin):
        # Litke .bin folder: read into RAM (TTL row stripped by the loader).
        raw = loader.load_litke_as_writable_array(
            args.bin, n_channels=args.n_channels, dtype=args.dtype,
            start_min=args.start_min, duration_min=args.duration_min,
            fs=int(args.fs), chunk_samples=100_000,
        )
    else:
        # writable=True is copy-on-write: baselines are subtracted in memory,
        # the file on disk is never modified.
        raw = loader.load_raw_readonly(
            args.bin, n_channels=args.n_channels, dtype=args.dtype,
            start_min=args.start_min, duration_min=args.duration_min,
            fs=int(args.fs), writable=True,
        )

    n_samples = raw.shape[0]
    print(f"{os.path.basename(args.bin.rstrip('/'))}: {raw.shape} "
          f"({n_samples / args.fs:.1f} s @ {args.fs:g} Hz), {len(channels)} channels")

    if args.highpass > 0:
        t0 = time.time()
        highpass_inplace(raw, args.highpass, args.fs, args.filter_threads)
        print(f"high-pass {args.highpass:g} Hz (zero-phase) in {time.time() - t0:.1f} s; "
              "baseline step skipped")
    elif not args.no_baseline:
        t0 = time.time()
        stride = baseline_stride(n_samples, args.fs)
        with native_thread_limits(args.native_threads):
            baselines = compute_baselines_int16_deriv_robust(
                raw, segment_len=BASELINE_SEGMENT_LEN, stride=stride)
            subtract_segment_baselines_int16(raw, baselines,
                                             segment_len=BASELINE_SEGMENT_LEN)
        print(f"baselines subtracted (stride {stride}) in {time.time() - t0:.1f} s")

    params = dict(DEFAULT_PARAMS)
    if args.gui_defaults:
        for key, val in GUI_PARAMS.items():
            if params.get(key) != val:
                print(f"gui default: {key} = {val!r} (DEFAULT_PARAMS {params[key]!r})")
            params[key] = val
    # Explicit --param still wins, so a sweep can move one knob off the GUI base.
    for kv in args.param:
        if "=" not in kv:
            raise SystemExit(f"--param needs KEY=VALUE, got {kv!r}")
        key, val = kv.split("=", 1)
        key = key.strip()
        if key not in DEFAULT_PARAMS:
            raise SystemExit(f"unknown param {key!r}; not in DEFAULT_PARAMS")
        try:
            params[key] = json.loads(val)
        except json.JSONDecodeError:
            params[key] = val
        print(f"param override: {key} = {params[key]!r} (was {DEFAULT_PARAMS[key]!r})")

    arrays: dict[str, np.ndarray] = {}
    summary: list[dict] = []
    qc_results: dict[int, object] = {}   # kept only for --export-phy
    t_all = time.time()

    for i, ch in enumerate(channels):
        t0 = time.time()
        try:
            with native_thread_limits(args.native_threads):
                res = run_qc_pipeline(raw_data=raw, ch=ch, n_sorter_spikes=-1,
                                      params=params, fs=args.fs)
            ft = np.asarray(res.final_times, dtype=np.int64).ravel()
            if args.export_phy:
                qc_results[ch] = res
            row = {
                "channel": ch,
                "n_final": int(ft.size),
                "reject_reason": res.reject_reason,
                "verdict": res.km_info.get("verdict"),
                "firing_rate_hz": res.biophysics.get("firing_rate_hz"),
                "isi_violations_pct": res.biophysics.get("isi_violations_pct"),
                "seconds": round(time.time() - t0, 2),
            }
        except Exception as e:  # one bad channel must not lose the batch
            ft = np.array([], dtype=np.int64)
            row = {"channel": ch, "n_final": 0, "reject_reason": f"ERROR: {e}",
                   "verdict": None, "firing_rate_hz": None,
                   "isi_violations_pct": None, "seconds": round(time.time() - t0, 2)}

        arrays[f"ch{ch:04d}"] = ft + start_sample      # recording-relative
        summary.append(row)
        print(f"[{i + 1}/{len(channels)}] ch {ch:4d}  n={row['n_final']:6d}  "
              f"{row['seconds']:6.2f}s  {row['reject_reason'] or row['verdict'] or 'accepted'}",
              flush=True)

    accepted = [r for r in summary if r["reject_reason"] is None and r["n_final"] > 0]
    meta = {
        "bin": os.path.abspath(args.bin),
        "n_channels": args.n_channels,
        "dtype": args.dtype,
        "fs": args.fs,
        "start_min": args.start_min,
        "duration_min": args.duration_min,
        "n_samples_loaded": int(n_samples),
        "sample_offset": int(start_sample),
        "time_origin": "recording",
        "array_id": array_id,
        "array": args.array,
        "highpass_hz": float(args.highpass) or None,
        "baseline_subtracted": bool(args.highpass <= 0 and not args.no_baseline),
        "count_scale": scale_count_params(params, n_samples, args.fs)["count_scale"],
        "channels": channels,
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
        "lh_root": lh_root,
        "wall_seconds": round(time.time() - t_all, 2),
        "n_accepted": len(accepted),
        "n_total_spikes": int(sum(r["n_final"] for r in summary)),
    }

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, meta=json.dumps(meta), summary=json.dumps(summary), **arrays)
    with open(os.path.splitext(out)[0] + "_summary.json", "w") as fh:
        json.dump({"meta": meta, "channels": summary}, fh, indent=2)

    print(f"\n{len(accepted)}/{len(channels)} channels accepted, "
          f"{meta['n_total_spikes']} LH spikes, {meta['wall_seconds']:.1f} s")
    print(f"wrote {out}")

    # Reject-reason histogram: with acceptance rates this low, *why* channels
    # fail is the actual result, not a footnote.
    from collections import Counter
    hist = Counter((r["reject_reason"] or "ACCEPTED").split(":")[0] for r in summary)
    print("\nreject reasons:")
    for reason, n in hist.most_common():
        print(f"  {n:5d}  {reason}")

    if args.export_phy:
        from core.ks_export import export_phy_folder
        try:
            info = export_phy_folder(
                args.export_phy, qc_results, n_channels=args.n_channels,
                fs=args.fs, channel_positions=positions,
                dat_path=os.path.abspath(args.bin), dtype=args.dtype,
                sample_offset=start_sample, hp_filtered=False)
            print(f"\nphy export: {info['n_units']} units, {info['n_spikes']} spikes "
                  f"-> {info['out_dir']}")
        except ValueError as e:
            print(f"\nphy export skipped: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
