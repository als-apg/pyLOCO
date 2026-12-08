"""The points the outlier test rejects reach the caller.

With ``outlier_rejection=True`` each iteration rejects the points of the
response whose model residual lies beyond ``sigma_outlier`` standard
deviations.  The iteration callback receives them as indices into the
measured response flattened column by column (``order="F"``; the
dispersion column, when included, is the last column) and their count.
"""

import contextlib
import io

import at
import numpy as np
import pytest

import pyLOCO.response_matrix as response_matrix_module
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import pyloco
from pyLOCO.response_matrix import response_matrix

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167
NOISE = 1e-8
OUTLIER = 1e-3


def _ring():
    half_drift = at.Drift("Dr", 0.25)
    drift = at.Drift("Dr", 0.5)
    bend = at.Dipole("Bend", 1.0, 2 * np.pi / 80)
    cell = at.Lattice(
        [
            half_drift, bend, drift, at.Monitor("BPM_F"),
            at.Corrector("HCOR_F", 0.0, [0.0, 0.0]),
            at.Corrector("VCOR_F", 0.0, [0.0, 0.0]),
            at.Quadrupole("QF", 0.5, 1.2), drift, bend, drift,
            at.Monitor("BPM_D"),
            at.Corrector("HCOR_D", 0.0, [0.0, 0.0]),
            at.Corrector("VCOR_D", 0.0, [0.0, 0.0]),
            at.Quadrupole("QD", 0.5, -1.2), half_drift,
        ],
        energy=1e9,
    )
    ring = cell * 8
    bpm = np.asarray(at.get_refpts(ring, at.Monitor), dtype=int)
    hcor = np.asarray(at.get_refpts(ring, "HCOR*"), dtype=int)
    vcor = np.asarray(at.get_refpts(ring, "VCOR*"), dtype=int)
    frequency = HARMONIC_NUMBER * 2.99792458e8 / ring.circumference
    return ring, bpm, hcor, vcor, frequency


def _fit(ring, bpm, hcor, vcor, frequency, measured, output_dir,
         outlier_rejection=True, remove_coupling=False, **options):
    steps = [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]
    fit_list = ("hbpm_gain", "vbpm_gain")
    with contextlib.redirect_stdout(io.StringIO()):
        return pyloco(
            ring.deepcopy(), algorithm="gn", nIter=2,
            used_bpms_ords=bpm, used_cor_ords=[hcor, vcor],
            quads_ords=[], skew_ords=[], CAVords=[], quads_tilt_ind=[],
            nHBPM=len(bpm), nVBPM=len(bpm),
            nHorCOR=len(hcor), nVerCOR=len(vcor),
            orm_measured=measured, weights=np.ones((2 * len(bpm), 1)),
            includeDispersion=True,
            measured_eta_x=measured[:len(bpm), -1],
            measured_eta_y=measured[len(bpm):, -1],
            CMstep=steps, rfStep=RF_STEP, Frequency=frequency,
            harmonic_number=HARMONIC_NUMBER,
            fit_list=fit_list,
            fit_cfg=FitInitConfig(fit_list=fit_list, CMstep=steps),
            remove_coupling_=remove_coupling, show_svd_plot=False,
            outlier_rejection=outlier_rejection, sigma_outlier=10,
            output_dir=output_dir, **options,
        )


@pytest.mark.parametrize("remove_coupling", [False, True])
def test_planted_outliers_are_returned(tmp_path, monkeypatch, remove_coupling):
    ring, bpm, hcor, vcor, frequency = _ring()
    monkeypatch.setattr(response_matrix_module.fixed_parameters, "Frequency", frequency)
    measured = response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor],
        dkick=[[KICK] * len(hcor), [KICK] * len(vcor)],
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=HARMONIC_NUMBER,
    ))
    measured = measured + NOISE * np.random.default_rng(7).standard_normal(measured.shape)
    n_rows, n_columns = measured.shape
    # Horizontal BPM / horizontal corrector, vertical BPM / vertical
    # corrector and the dispersion column: kept with and without the
    # coupling terms, so the indices are the same in both fits.
    planted = [(3, 1), (n_rows - 2, n_columns - 3), (n_rows // 2 + 5, n_columns - 1)]
    for row, column in planted:
        measured[row, column] += OUTLIER
    expected = np.sort([column * n_rows + row for row, column in planted])

    records = []
    result = _fit(
        ring, bpm, hcor, vcor, frequency, measured, tmp_path,
        iteration_metrics_callback=records.append, remove_coupling=remove_coupling,
    )

    assert [record["iteration"] for record in records] == [1, 2]
    for record in records:
        assert np.array_equal(record["outlier_indices"], expected)
        assert record["outlier_count"] == 3
    assert len(result) == 8

    # A caller that does not ask gets the same result tuple.
    assert len(_fit(ring, bpm, hcor, vcor, frequency, measured, tmp_path)) == 8


def test_no_outliers_without_rejection(tmp_path, monkeypatch):
    ring, bpm, hcor, vcor, frequency = _ring()
    monkeypatch.setattr(response_matrix_module.fixed_parameters, "Frequency", frequency)
    measured = response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor],
        dkick=[[KICK] * len(hcor), [KICK] * len(vcor)],
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=HARMONIC_NUMBER,
    ))
    measured[3, 1] += OUTLIER
    records = []
    _fit(
        ring, bpm, hcor, vcor, frequency, measured, tmp_path,
        iteration_metrics_callback=records.append, outlier_rejection=False,
    )
    assert records and all(
        record["outlier_count"] == 0 and record["outlier_indices"].size == 0
        for record in records
    )
