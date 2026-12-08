"""Skew-quadrupole parameters can start from the lattice's own values.

The default initial policy starts the skew block at zero while the
quadrupole block starts from the lattice.  The fit writes the skew value
absolutely, so for a lattice that already carries skew gradients the
first step starts from the wrong point and replaces them.  The policy
``"skews:attr"`` reads the start values from the lattice instead (the
attribute ``FitInitConfig.skew_attr`` at ``skew_attr_index``).
"""

import contextlib
import io

import at
import numpy as np
import pytest

import pyLOCO.response_matrix as response_matrix_module
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.initial_fit import build_initial_fit_parameters
from pyLOCO.pyloco import pyloco
from pyLOCO.response_matrix import response_matrix

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167
SKEWS = np.array([2e-3, -1e-3, 5e-4])


def _ring():
    half_drift = at.Drift("Dr", 0.25)
    drift = at.Drift("Dr", 0.5)
    bend = at.Dipole("Bend", 1.0, 2 * np.pi / 40)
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
    ring = cell * 4
    bpm = np.asarray(at.get_refpts(ring, at.Monitor), dtype=int)
    hcor = np.asarray(at.get_refpts(ring, "HCOR*"), dtype=int)
    vcor = np.asarray(at.get_refpts(ring, "VCOR*"), dtype=int)
    skews = [int(q) for q in at.get_refpts(ring, at.Quadrupole)[:3]]
    for element, value in zip(skews, SKEWS):
        ring[element].PolynomA[1] = value
    frequency = HARMONIC_NUMBER * 2.99792458e8 / ring.circumference
    return ring, bpm, hcor, vcor, skews, frequency


def _config(from_lattice, fit_list, steps):
    config = FitInitConfig(fit_list=fit_list, CMstep=steps)
    if from_lattice:
        config.init_policy["skew_quads"] = "skews:attr"
    return config


def _fit(from_lattice, output_dir):
    ring, bpm, hcor, vcor, skews, frequency = _ring()
    measured = response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor],
        dkick=[[KICK] * len(hcor), [KICK] * len(vcor)],
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=HARMONIC_NUMBER,
    ))
    steps = [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]
    fit_list = ("skew_quads",)
    states = []
    with contextlib.redirect_stdout(io.StringIO()):
        pyloco(
            ring, algorithm="gn", nIter=2,
            used_bpms_ords=bpm, used_cor_ords=[hcor, vcor],
            quads_ords=[], skew_ords=skews, CAVords=[], quads_tilt_ind=[],
            nHBPM=len(bpm), nVBPM=len(bpm),
            nHorCOR=len(hcor), nVerCOR=len(vcor),
            orm_measured=measured, weights=np.ones((2 * len(bpm), 1)),
            includeDispersion=True,
            measured_eta_x=measured[:len(bpm), -1],
            measured_eta_y=measured[len(bpm):, -1],
            CMstep=steps, rfStep=RF_STEP, Frequency=frequency,
            harmonic_number=HARMONIC_NUMBER,
            fit_list=fit_list, skew_individuals=True,
            fit_cfg=_config(from_lattice, fit_list, steps),
            remove_coupling_=False, show_svd_plot=False,
            initial_state_callback=states.append,
            iteration_metrics_callback=states.append,
            output_dir=output_dir,
        )
    return states, ring, skews


@pytest.fixture
def ring_frequency(monkeypatch):
    frequency = _ring()[-1]
    monkeypatch.setattr(response_matrix_module.fixed_parameters, "Frequency", frequency)


def test_skews_start_from_the_lattice_and_stay_there(tmp_path, ring_frequency):
    states, ring, skews = _fit(True, tmp_path)
    assert [state["iteration"] for state in states] == [0, 1, 2]
    assert np.array_equal(states[0]["fit_parameters"], SKEWS)
    for state in states[1:]:
        assert np.max(np.abs(state["fit_parameters"] - SKEWS)) < 1e-8
    assert np.max(np.abs([ring[q].PolynomA[1] for q in skews] - SKEWS)) < 1e-8


def test_default_start_is_unchanged(tmp_path, ring_frequency):
    states, _, _ = _fit(False, tmp_path)
    assert np.array_equal(states[0]["fit_parameters"], np.zeros(len(SKEWS)))


@pytest.mark.parametrize("individuals", [True, False])
def test_policy_reads_individuals_and_families(individuals):
    ring, _, _, _, skews, _ = _ring()
    if individuals:
        skew_ords, expected = skews, SKEWS
    else:
        ring[skews[1]].PolynomA[1] = SKEWS[0]
        skew_ords, expected = [[skews[0], skews[1]], [skews[2]]], SKEWS[[0, 2]]
    steps = [np.full(8, KICK), np.full(8, KICK)]
    vector, blocks = build_initial_fit_parameters(
        ring=ring, fit_list=("skew_quads",), nHBPM=8, nVBPM=8,
        nHorCOR=8, nVerCOR=8, quads_ords=[], skew_ords=skew_ords,
        CMstep=steps, skew_individuals=individuals,
        config=_config(True, ("skew_quads",), steps),
    )
    assert np.array_equal(vector[blocks["skew_quads"]], expected)
