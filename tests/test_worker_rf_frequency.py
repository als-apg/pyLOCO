"""The RF frequency must reach the tilt and dispersion Jacobian workers.

The dispersion column uses ``dp = -c * rfStep * h / f**2``.  The Jacobian
workers are spawned processes that start from the module defaults, so a
frequency that is not handed to them is the module default, and for a ring
with another RF frequency their dispersion column is off by
``(f / f_default)**2``.  Each worker result is compared with the same finite
difference evaluated in the calling process with the ring's own frequency.
"""

import at
import numpy as np
import pytest

from pyLOCO import config as pyloco_config
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import (
    calculate_quads_dispersion_jacobian,
    calculate_quads_tilt_jacobian,
)
from pyLOCO.response_matrix import response_matrix
from pyLOCO.set_parameters import set_correction_tilt

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167
RTOL = 1e-6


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
    quads = np.asarray(at.get_refpts(ring, at.Quadrupole), dtype=int)[:3]
    frequency = HARMONIC_NUMBER * 2.99792458e8 / ring.circumference
    # The premise: this ring's RF frequency is far from the module default.
    assert frequency / pyloco_config.fixed_parameters.Frequency > 4
    return ring, bpm, hcor, vcor, quads, frequency


def _steps(hcor, vcor):
    return [[KICK] * len(hcor), [KICK] * len(vcor)]


def _response(ring, bpm, hcor, vcor, frequency):
    return response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor], dkick=_steps(hcor, vcor),
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=HARMONIC_NUMBER,
    ))


def _assert_relative_close(actual, reference):
    atol = 1e-12 * np.max(np.abs(reference))
    assert np.max(np.abs(reference)) > 0
    assert np.allclose(actual, reference, rtol=RTOL, atol=atol)


def test_rf_frequency_reaches_the_tilt_jacobian_workers(tmp_path):
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    c_model = _response(ring, bpm, hcor, vcor, frequency)
    fit_cfg = FitInitConfig()
    j, deltas = calculate_quads_tilt_jacobian(
        ring, c_model, _steps(hcor, vcor), [hcor, vcor], bpm, quads,
        None, np.eye(2 * len(bpm)), True,
        np.zeros(len(hcor)), np.zeros(len(vcor)), RF_STEP,
        auto_correct_delta=False, processes=2, includeDispersion=True,
        output_dir=tmp_path, quads_tilt_fit=np.zeros(len(quads)),
        fit_cfg=fit_cfg, Frequency=frequency, harmonic_number=HARMONIC_NUMBER,
    )

    reference = []
    for quad, delta in zip(quads, np.ravel(deltas)):
        tilted = ring.deepcopy()
        set_correction_tilt(tilted, [delta], [quad], individuals=True, config=fit_cfg)
        reference.append((_response(tilted, bpm, hcor, vcor, frequency) - c_model) / delta)
    reference = np.stack(reference, axis=0)

    _assert_relative_close(j[..., -1], reference[..., -1])


@pytest.mark.parametrize("worker_mode,transport", [
    ("rf_only", "per_task"),
    ("rf_only", "initializer"),
    ("legacy_full_orm", "per_task"),
])
def test_rf_frequency_reaches_the_dispersion_jacobian_workers(tmp_path, monkeypatch, worker_mode, transport):
    monkeypatch.chdir(tmp_path)
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    c_model = _response(ring, bpm, hcor, vcor, frequency)
    j_eta, deltas = calculate_quads_dispersion_jacobian(
        ring=ring, C_model=c_model, dkick=_steps(hcor, vcor),
        used_cor_ind=[hcor, vcor], bpm_indexes=bpm, quads_ind=quads,
        dk=None, C=np.eye(2 * len(bpm)), individuals=True,
        HCMCoupling=np.zeros(len(hcor)), VCMCoupling=np.zeros(len(vcor)),
        rf_step=RF_STEP, CAVords=[], auto_correct_delta=False,
        fit_cfg=FitInitConfig(), orm_calculator="Linear",
        use_mp=True, workers=2, mp_worker_mode=worker_mode,
        worker_transport=transport,
        frequency=frequency, harmonic_number=HARMONIC_NUMBER,
    )

    reference = []
    for quad, delta in zip(quads, np.ravel(deltas)):
        k0 = ring[quad].PolynomB[1]
        ring[quad].PolynomB[1] = k0 + delta
        plus = _response(ring, bpm, hcor, vcor, frequency)[:, -1]
        ring[quad].PolynomB[1] = k0 - delta
        minus = _response(ring, bpm, hcor, vcor, frequency)[:, -1]
        ring[quad].PolynomB[1] = k0
        reference.append((plus - minus) / (2.0 * delta))
    reference = np.stack(reference, axis=0)

    _assert_relative_close(j_eta, reference)
