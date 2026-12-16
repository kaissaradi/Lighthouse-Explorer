# Lighthouse

Lighthouse finds high-confidence spike trains on a multi-electrode array, one
channel at a time, with no spike sorter involved. Its output is a partial ground
truth: the channels where one cell's spikes clearly stand out from the noise.
Use it to ask "of the spikes Lighthouse is sure of, how many did sorter X find?"

It runs two ways: a PyQt GUI to browse the array and inspect one channel, and a
headless command (`headless.py`) that runs every channel and writes a Phy folder.

## How a channel is judged

1. **Valley test.** Every local minimum on the channel is histogrammed by
   amplitude (10 ADC bins). The tallest peak is noise; the tallest peak to its
   left is the spike population. The valley is the emptiest bin between them.
   The channel passes if the spike side holds enough events and several times
   the valley bin's count (`min_valid_count`, `ratio_*`).
2. **Early rejects.** Too many events in the valley bin (`max_valley_count`) or
   too many spike pairs 0.5-1.5 ms apart (`isi_10_30_max`).
3. **One cell, not two.** PCA + 2-cluster k-means on the spike side across the
   loudest channels; a two-cell verdict rejects the channel.
4. **Edge cleanup (BL/TR).** The weakest spikes are checked against the cell's
   waveform and doubtful ones dropped; the strongest events just under the
   valley are checked and kept if they match. If this step cannot run, the
   channel is rejected (`bltr_failed`).
5. **Double detections.** Minima closer than `double_detect_ms` (0.5 ms) are one
   spike; the deepest is kept.
6. **Enough spikes.** At least `min_final_spikes` remain.

The count limits (`min_valid_count`, `ratio_step`, `max_valley_count`,
`isi_10_30_max`, `min_final_spikes`) are rates: each is "per
`count_ref_minutes` (5) minutes" and is rescaled to the length analysed, so a
30-min run applies the same rates as a 5-min run. `--param count_ref_minutes=null`
restores raw counts.

Each channel is judged alone. One cell seen on several electrodes (around its
soma or along its axon) appears as several units; deduplicate before counting
cells.

## Setup

```bash
conda create -n lighthouse_qc python=3.9
conda activate lighthouse_qc
pip install -r requirements.txt
```

Litke `.bin` folders also need `bin2py` (built from the lab's
artificial-retina-software-pipeline `utilities/`). Flat int16 `.bin`/`.dat`
files do not.

## Headless run (all channels, Phy output)

```bash
python headless.py --bin /path/to/raw/20260603A/data005 --n-channels 519 \
    --duration-min 5 --gui-defaults \
    --out out/data005.npz --export-phy out/data005_phy --array litke519_30um
```

- `--bin`: a Litke folder or a flat time-major int16 file.
- `--array`: the electrode layout, required with `--export-phy`. Use
  `litke512_60um`, `litke519_30um`, `litke519_120um` (`core/probes/`), or a
  `channel_positions.npy`. There is no default: the file header's array ID is
  printed but not trusted, and a wrong layout fails silently downstream.
- `--start-min` / `--duration-min`: the window. Output times count from the
  start of the recording, not of the window.
- `--highpass 300`: zero-phase 3rd-order Butterworth high-pass instead of the
  baseline step. Default is unfiltered with per-segment baselines removed.
  Neither is better everywhere. Measured 2026-12-15 (first 5 min,
  `--gui-defaults`, cells counted after cross-channel dedup):

  | recording | array | unfiltered cells | 300 Hz cells |
  |---|---|---:|---:|
  | 20260603A data005 | 519 / 30 um (id 1551) | 31 | 21 |
  | 20260603A data007 | 519 / 30 um (id 1551) | 24 | 23 |
  | 20260421A data002 | 519 / 30 um (id 1551) | 13 | 11 |
  | 20260422A data002 | 519 / 30 um (id 1551) | 46 | 43 |
  | 20260429A data002 | 519 / 30 um (id 1561) | 9 | 13 |
  | 20260429A data000 | 512 / 60 um (id 551) | 1 | 11 |

  On channels both accept, the trains agree to 99.1-99.7%. Use `--highpass 300`
  on 60 um arrays.
- `--gui-defaults`: the parameter values the GUI uses (recommended).
- `--param KEY=VALUE`: override any parameter in `DEFAULT_PARAMS`.

The whole window is read into RAM: about 1.25 GB per minute at 519 channels.
A 5-min, 519-channel window takes about 2-3 min on one core.

### Outputs

- `<name>.npz`: spike times per channel (`ch0000`, ...) plus `meta` and
  `summary` JSON strings.
- `<name>_summary.json`: per channel, accepted or the reject reason.
- `<name>_phy/` (with `--export-phy`): a Phy / Kilosort folder, one unit per
  accepted channel: `spike_times`, `spike_clusters`, `spike_templates`,
  `amplitudes`, `templates` (mean waveform, 61 samples, trough at sample 20),
  `channel_map`, `channel_positions`, `similar_templates`, `templates_ind`,
  `params.py`, `cluster_group.tsv`, `cluster_info.tsv`, and
  `lh_unit_detect_channels.npy` (each unit's channel). `params.py` points at
  the raw recording with `hp_filtered = False`.

## GUI

```bash
PYTHONPATH=. python run.py
```

Load a recording, pick channels, run QC, and export Phy (the export asks for
the array layout). Keep QC workers at 1: higher values can trigger Numba/TBB
fork problems (see `docs/debug/batch_qc_freeze_handoff.md`).

## Tests

```bash
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python -m pytest -q tests
```

## Layout

```
headless.py            all-channel run without the GUI
run.py                 GUI entry point
core/lh_qc_pipeline.py the per-channel QC pipeline and DEFAULT_PARAMS
core/ks_export.py      Phy / Kilosort folder writer
core/geometry.py       Litke electrode layouts (core/probes/*.npy)
core/loader.py         Litke and flat-binary loading
core/spike_match.py    Lighthouse-vs-sorter spike matching (GUI)
gui/                   Qt GUI
lh_deps/               valley detection, snippet extraction, EI helpers
docs/                  specs, plans, debugging notes
tests/                 pytest suite
```
