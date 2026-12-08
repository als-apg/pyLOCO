"""The harmonic number must reach the model and every Jacobian worker.

The dispersion column of the response is the orbit change for an RF step,
which the Linear calculator turns into a momentum offset through
``dp = -c * rfStep * h / f**2``.  The numerical Jacobian runs in spawned
worker processes, which start from the module defaults, so a harmonic
number that only lives in the parent process never reaches them and the
dispersion column of the Jacobian is off by ``default / h``.
"""

import at
import numpy as np

import pyLOCO.pyloco as pyloco_module
import pyLOCO.response_matrix as response_matrix_module
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import calculate_quads_jacobian, pyloco
from pyLOCO.response_matrix import response_matrix

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167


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
    return ring, bpm, hcor, vcor, quads, frequency


def _steps(hcor, vcor):
    return [[KICK] * len(hcor), [KICK] * len(vcor)]


def _response(ring, bpm, hcor, vcor, frequency, harmonic_number):
    return response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor], dkick=_steps(hcor, vcor),
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=harmonic_number,
    ))


def jacobian(ring, bpm, hcor, vcor, quads, frequency, output_dir, n_workers, **options):
    """Numerical quadrupole Jacobian with the dispersion column, in workers."""
    c_model = _response(ring, bpm, hcor, vcor, frequency, HARMONIC_NUMBER)
    return calculate_quads_jacobian(
        ring, c_model, _steps(hcor, vcor), [hcor, vcor], bpm, quads,
        None, np.eye(2 * len(bpm)), True,
        np.zeros(len(hcor)), np.zeros(len(vcor)), RF_STEP,
        block="quads", CAVords=[], auto_correct_delta=False,
        fit_cfg=FitInitConfig(), output_dir=output_dir, processes=n_workers,
        includeDispersion=True, orm_calculator="Linear", Frequency=frequency,
        **options,
    )


def reference_jacobian(ring, bpm, hcor, vcor, quads, frequency, deltas):
    """The same central difference, evaluated in this process."""
    columns = []
    for quad, delta in zip(quads, deltas):
        k0 = ring[quad].PolynomB[1]
        ring[quad].PolynomB[1] = k0 + delta
        plus = _response(ring, bpm, hcor, vcor, frequency, HARMONIC_NUMBER)
        ring[quad].PolynomB[1] = k0 - delta
        minus = _response(ring, bpm, hcor, vcor, frequency, HARMONIC_NUMBER)
        ring[quad].PolynomB[1] = k0
        columns.append((plus - minus) / (2.0 * delta))
    return np.stack(columns, axis=0)


def test_harmonic_number_is_an_argument_and_reaches_the_workers(tmp_path):
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    j, deltas = jacobian(
        ring, bpm, hcor, vcor, quads, frequency, tmp_path, n_workers=2,
        harmonic_number=HARMONIC_NUMBER,
    )
    j_reference = reference_jacobian(ring, bpm, hcor, vcor, quads, frequency, deltas)
    assert np.allclose(j[..., -1], j_reference[..., -1], rtol=1e-6)


def test_module_harmonic_number_reaches_the_workers(tmp_path, monkeypatch):
    """A caller that passes nothing gets the module value of the calling
    process, not the default the spawned workers start from."""
    # The fixed_parameters object the fitting module reads.
    monkeypatch.setattr(pyloco_module.fixed_parameters, "HarmNumber", HARMONIC_NUMBER)
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    j, deltas = jacobian(ring, bpm, hcor, vcor, quads, frequency, tmp_path, n_workers=2)
    j_reference = reference_jacobian(ring, bpm, hcor, vcor, quads, frequency, deltas)
    assert np.allclose(j[..., -1], j_reference[..., -1], rtol=1e-6)


def test_harmonic_number_reaches_the_fit_model(tmp_path, monkeypatch):
    ring, bpm, hcor, vcor, _, frequency = _ring()
    # The fit's model response takes the RF frequency from fixed_parameters.
    monkeypatch.setattr(response_matrix_module.fixed_parameters, "Frequency", frequency)
    measured = _response(ring, bpm, hcor, vcor, frequency, HARMONIC_NUMBER)
    models = []
    steps = [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]
    pyloco(
        ring.deepcopy(),
        algorithm="gn",
        nIter=1,
        used_bpms_ords=bpm,
        used_cor_ords=[hcor, vcor],
        quads_ords=[], skew_ords=[], CAVords=[], quads_tilt_ind=[],
        nHBPM=len(bpm), nVBPM=len(bpm),
        nHorCOR=len(hcor), nVerCOR=len(vcor),
        orm_measured=measured,
        weights=np.ones((2 * len(bpm), 1)),
        includeDispersion=True,
        measured_eta_x=measured[:len(bpm), -1],
        measured_eta_y=measured[len(bpm):, -1],
        CMstep=steps, rfStep=RF_STEP, Frequency=frequency,
        harmonic_number=HARMONIC_NUMBER,
        fit_list=("hbpm_gain", "vbpm_gain"),
        fit_cfg=FitInitConfig(fit_list=("hbpm_gain", "vbpm_gain"), CMstep=steps),
        remove_coupling_=False,
        show_svd_plot=False,
        initial_model_orm_callback=models.append,
        output_dir=tmp_path,
    )
    assert np.allclose(models[0][:, -1], measured[:, -1], rtol=1e-9)
