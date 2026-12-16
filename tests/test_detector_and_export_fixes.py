"""Tests for the 2026-12 detector/export fixes.

- one trough counted twice -> collapse_double_detections
- BL/TR failure no longer adds unchecked noise-side events -> channel rejected
- count limits are rates -> scale_count_params
- Phy export: required layout, recording-relative times, hp_filtered flag
- headless runner: window start, zero-phase high-pass
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

import core.lh_qc_pipeline as qc
from core.geometry import PRESETS, load_positions, presets_for
from core.ks_export import export_phy_folder
from tests.factories import make_qc_result


# ---------------------------------------------------------------- doubles

def test_collapse_keeps_deepest_of_a_close_pair():
    trace = np.zeros(1000, dtype=np.int16)
    trace[100], trace[102] = -150, -200      # one trough, two minima
    trace[500] = -180                         # a separate spike
    out = qc.collapse_double_detections(np.array([100, 102, 500]), trace, 10)
    assert out.tolist() == [102, 500]


def test_collapse_leaves_separated_spikes_alone():
    trace = -100 * np.ones(1000, dtype=np.int16)
    t = np.array([100, 111, 200, 400])        # gaps 11, 89, 200 > 10
    assert qc.collapse_double_detections(t, trace, 10).tolist() == t.tolist()


def test_collapse_merges_a_chain_into_one_event():
    trace = np.zeros(1000, dtype=np.int16)
    trace[[100, 105, 110]] = [-120, -130, -125]
    out = qc.collapse_double_detections(np.array([100, 105, 110]), trace, 5)
    assert out.tolist() == [105]


def test_collapse_disabled_with_zero_gap():
    trace = np.zeros(100, dtype=np.int16)
    assert qc.collapse_double_detections(np.array([10, 11]), trace, 0).tolist() == [10, 11]


# ---------------------------------------------------------------- rates

def test_scale_counts_identity_at_reference_length():
    p = dict(qc.DEFAULT_PARAMS)
    out = qc.scale_count_params(p, n_samples=5 * 60 * 20_000, fs=20_000.0)
    for k in qc.COUNT_PARAMS:
        assert out[k] == p[k], k
    assert out["count_scale"] == pytest.approx(1.0)


def test_scale_counts_triples_at_three_times_the_length():
    p = dict(qc.DEFAULT_PARAMS)
    out = qc.scale_count_params(p, n_samples=15 * 60 * 20_000, fs=20_000.0)
    assert out["max_valley_count"] == 3 * p["max_valley_count"]
    assert out["isi_10_30_max"] == 3 * p["isi_10_30_max"]
    assert out["min_final_spikes"] == 3 * p["min_final_spikes"]
    assert out["min_valid_count"] == 3 * p["min_valid_count"]
    assert out["ratio_step"] == 3 * p["ratio_step"]
    # non-count parameters are untouched
    assert out["support_n_probe_per_side"] == p["support_n_probe_per_side"]
    assert out["min_trough"] == p["min_trough"]


def test_scale_counts_never_below_one_and_can_be_disabled():
    p = dict(qc.DEFAULT_PARAMS)
    tiny = qc.scale_count_params(p, n_samples=2_000, fs=20_000.0)
    assert all(tiny[k] >= 1 for k in qc.COUNT_PARAMS)
    p["count_ref_minutes"] = None
    off = qc.scale_count_params(p, n_samples=15 * 60 * 20_000, fs=20_000.0)
    assert all(off[k] == p[k] for k in qc.COUNT_PARAMS)


# ------------------------------------------------------- pipeline wiring

def _stub_pipeline(monkeypatch, *, bltr_ok, left_times):
    """Run run_qc_pipeline with steps 1-3 stubbed; returns the params it saw."""
    seen = {}
    template = make_qc_result(channel=0, n_lh=1)
    valley = template.valley
    valley.left_times = np.asarray(left_times, dtype=np.int64)
    valley.valley_count = 0

    def fake_valley(raw, ch, params):
        seen.update(params)
        return valley

    def fake_km(raw, left, ch, params):
        return template.pca_km, dict(proceed=True, verdict="ONE UNIT (stub)")

    def fake_bltr(raw, valley, ch, params):
        if not bltr_ok:
            return qc._empty_bltr_result()
        b = qc._empty_bltr_result()
        b.ok = True
        return b

    monkeypatch.setattr(qc, "run_valley_detection", fake_valley)
    monkeypatch.setattr(qc, "run_pca_kmeans_on_left_spikes", fake_km)
    monkeypatch.setattr(qc, "run_bltr_support", fake_bltr)
    return seen


def _raw_with_spikes(times, n=200_000, n_ch=4):
    raw = np.zeros((n, n_ch), dtype=np.int16)
    raw[np.asarray(times), 0] = -200
    return raw


def test_pipeline_rejects_channel_when_bltr_fails(monkeypatch):
    left = np.arange(1_000, 150_000, 500)
    _stub_pipeline(monkeypatch, bltr_ok=False, left_times=left)
    params = dict(qc.DEFAULT_PARAMS, min_final_spikes=1)
    r = qc.run_qc_pipeline(_raw_with_spikes(left), 0, params=params)
    assert r.reject_reason == "bltr_failed"
    assert r.final_times.size == 0


def test_pipeline_collapses_double_detections(monkeypatch):
    spikes = np.arange(1_000, 150_000, 500)
    doubles = spikes[:10] + 2                  # ten troughs seen twice
    left = np.sort(np.r_[spikes, doubles])
    _stub_pipeline(monkeypatch, bltr_ok=True, left_times=left)
    params = dict(qc.DEFAULT_PARAMS, min_final_spikes=1)
    r = qc.run_qc_pipeline(_raw_with_spikes(spikes), 0, params=params)
    assert r.reject_reason is None
    assert r.final_times.tolist() == spikes.tolist()


def test_pipeline_scales_counts_to_window_length(monkeypatch):
    left = np.arange(1_000, 100_000, 500)
    seen = _stub_pipeline(monkeypatch, bltr_ok=True, left_times=left)
    raw = _raw_with_spikes(left, n=120_000)                    # 6 s
    qc.run_qc_pipeline(raw, 0, params=dict(qc.DEFAULT_PARAMS))
    assert seen["count_scale"] == pytest.approx(raw.shape[0] / (5 * 60 * 20_000))


# ---------------------------------------------------------------- export

def _two_units():
    r0 = make_qc_result(channel=0, n_lh=3)
    r0.final_times = np.array([100, 200, 300], dtype=np.int64)
    r1 = make_qc_result(channel=1, n_lh=2)
    r1.final_times = np.array([150, 250], dtype=np.int64)
    return {0: r0, 1: r1}


def test_export_requires_positions():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="channel_positions is required"):
            export_phy_folder(tmp, _two_units(), n_channels=2)


def test_export_rejects_wrong_size_positions():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match=r"\[2, 2\]"):
            export_phy_folder(tmp, _two_units(), n_channels=2,
                              channel_positions=np.zeros((3, 2)))


def test_export_applies_sample_offset_and_writes_flag():
    with tempfile.TemporaryDirectory() as tmp:
        export_phy_folder(tmp, _two_units(), n_channels=2,
                          channel_positions=np.zeros((2, 2)), sample_offset=1_200_000)
        st = np.load(os.path.join(tmp, "spike_times.npy")).ravel()
        assert st.tolist() == [1_200_100, 1_200_150, 1_200_200, 1_200_250, 1_200_300]
        with open(os.path.join(tmp, "params.py")) as fh:
            assert "hp_filtered = False" in fh.read()


# -------------------------------------------------------------- geometry

@pytest.mark.parametrize("name,n,pitch", [
    ("litke512_60um", 512, 60.0),
    ("litke519_30um", 519, 30.0),
    ("litke519_120um", 519, 120.0),
])
def test_presets_have_expected_size_and_pitch(name, n, pitch):
    p = load_positions(name, n)
    assert p.shape == (n, 2)
    d = np.hypot(*(p[:, None, :] - p[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert np.median(d.min(axis=1)) == pytest.approx(pitch)


def test_geometry_rejects_unknown_and_mismatched():
    with pytest.raises(ValueError, match="unknown array"):
        load_positions("litke999", 519)
    with pytest.raises(ValueError, match="512 channels"):
        load_positions("litke512_60um", 519)
    assert sorted(presets_for(519)) == ["litke519_120um", "litke519_30um"]
    assert set(PRESETS) == {"litke512_60um", "litke519_30um", "litke519_120um"}


# -------------------------------------------------------------- headless

def test_window_start_matches_loader_for_flat_file():
    import headless
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.bin")
        np.zeros((3 * 60 * 1000, 4), dtype=np.int16).tofile(path)   # 3 min at 1 kHz
        start, array_id = headless.window_start(path, 4, "int16", 1.0, 1000.0)
        assert (start, array_id) == (60_000, None)
        start, _ = headless.window_start(path, 4, "int16", 10.0, 1000.0)
        assert start == 3 * 60 * 1000                                # clamped


def test_highpass_removes_dc_and_keeps_trough_time():
    import headless
    fs = 20_000.0
    raw = np.full((40_000, 2), 400, dtype=np.int16)                 # DC offset
    raw[20_000:20_005, 0] += np.array([-50, -150, -250, -150, -50], dtype=np.int16)
    headless.highpass_inplace(raw, 300.0, fs, threads=2)
    assert abs(float(np.median(raw[:, 1]))) <= 1
    assert int(np.argmin(raw[:, 0])) == 20_002                       # zero phase
