"""The ``Frequency`` argument of pyloco() must reach the fit's model.

The dispersion column of the response is the orbit change for an RF step,
which the Linear calculator turns into a momentum offset through
``dp = -c * rfStep * h / f**2``.  A model response built without the
frequency takes the module value (``fixed_parameters.Frequency``), so for a
ring whose RF frequency is not the module default its dispersion column is
off by ``(f / f_default)**2`` although the caller passed ``Frequency``.
The energy shifts of the correctors are normalised with ``alpha * f / rfStep``
and must take the same frequency.
"""

import contextlib
import io

import at
import numpy as np

import pyLOCO.pyloco as pyloco_module
import pyLOCO.response_matrix as response_matrix_module
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import pyloco
from pyLOCO.response_matrix import response_matrix

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167
ERROR = 0.005
K_ERR = 3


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
    quads = np.asarray(at.get_refpts(ring, at.Quadrupole), dtype=int)
    frequency = HARMONIC_NUMBER * 2.99792458e8 / ring.circumference
    # The premise: this ring's RF frequency is far from the module default.
    assert frequency / pyloco_module.fixed_parameters.Frequency > 4
    return ring, bpm, hcor, vcor, quads, frequency


def _measured(ring, bpm, hcor, vcor, frequency, **options):
    """Response with the dispersion column, the frequency given explicitly."""
    return response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor],
        dkick=[[KICK] * len(hcor), [KICK] * len(vcor)],
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=HARMONIC_NUMBER, **options,
    ))


def fit(ring, bpm, hcor, vcor, quads, measured, eta, output_dir, fit_list,
        include_dispersion=True, **options):
    """Run pyloco; return (fit dict of the last iteration, initial model,
    final model)."""
    steps = [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]
    models = []
    with contextlib.redirect_stdout(io.StringIO()):
        _, fit_dict, _, model_after, *_ = pyloco(
            ring.deepcopy(),
            used_bpms_ords=bpm,
            used_cor_ords=[hcor, vcor],
            quads_ords=quads, skew_ords=[], CAVords=[], quads_tilt_ind=[],
            nHBPM=len(bpm), nVBPM=len(bpm),
            nHorCOR=len(hcor), nVerCOR=len(vcor),
            orm_measured=measured,
            weights=np.ones((2 * len(bpm), 1)),
            includeDispersion=include_dispersion,
            measured_eta_x=eta[:len(bpm)],
            measured_eta_y=eta[len(bpm):],
            CMstep=steps, rfStep=RF_STEP,
            fit_list=fit_list,
            quad_individuals=True,
            fit_cfg=FitInitConfig(fit_list=fit_list, CMstep=steps, individuals=True),
            remove_coupling_=False,
            show_svd_plot=False,
            initial_model_orm_callback=models.append,
            output_dir=output_dir,
            **options,
        )
    return fit_dict[max(fit_dict)], models[0], model_after


def _two_workers(monkeypatch):
    monkeypatch.setenv("PYLOCO_MAX_WORKERS", "2")


def _set_module_frequency(patch, frequency):
    # The fixed_parameters objects the fitting and response modules read.
    patch.setattr(pyloco_module.fixed_parameters, "Frequency", frequency)
    patch.setattr(response_matrix_module.fixed_parameters, "Frequency", frequency)


def test_frequency_argument_reaches_the_fit_model(tmp_path, monkeypatch):
    """The argument alone gives the model, trial and final responses that
    the module value set to the ring's frequency gives."""
    _two_workers(monkeypatch)
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    truth = ring.deepcopy()
    truth[quads[K_ERR]].PolynomB[1] *= 1.0 + ERROR
    measured = _measured(truth, bpm, hcor, vcor, frequency)
    args = (ring, bpm, hcor, vcor, quads, measured, measured[:, -1])
    options = dict(algorithm="lm", nIter=1, fit_list=("quads",),
                   Frequency=frequency, harmonic_number=HARMONIC_NUMBER)

    by_argument = fit(*args, tmp_path / "argument", **options)
    with monkeypatch.context() as patch:
        _set_module_frequency(patch, frequency)
        by_module = fit(*args, tmp_path / "module", **options)
        reference = response_matrix(ring, config=RMConfig(
            bpm_ords=bpm, cm_ords=[hcor, vcor],
            dkick=[[KICK] * len(hcor), [KICK] * len(vcor)],
            calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
            HarmNumber=HARMONIC_NUMBER,
        ))

    fit_argument, initial_argument, final_argument = by_argument
    fit_module, initial_module, final_module = by_module
    assert np.allclose(initial_argument, reference, rtol=1e-9, atol=0)
    assert np.allclose(initial_argument[:, -1], initial_module[:, -1], rtol=1e-9, atol=0)
    assert np.allclose(final_argument, final_module, rtol=1e-9, atol=0)
    assert np.allclose(fit_argument["quads"], fit_module["quads"], rtol=1e-9, atol=0)


def test_quadrupole_error_is_found_with_the_frequency_argument(tmp_path, monkeypatch):
    _two_workers(monkeypatch)
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    truth = ring.deepcopy()
    truth[quads[K_ERR]].PolynomB[1] *= 1.0 + ERROR
    measured = _measured(truth, bpm, hcor, vcor, frequency)
    k0 = np.array([ring[q].PolynomB[1] for q in quads])

    fit_dict, _, _ = fit(
        ring, bpm, hcor, vcor, quads, measured, measured[:, -1], tmp_path,
        algorithm="gn", nIter=3, fit_list=("quads",),
        svd_selection_method="threshold", svd_threshold=1e-10,
        Frequency=frequency, harmonic_number=HARMONIC_NUMBER,
    )

    fitted = (np.asarray(fit_dict["quads"], dtype=float).ravel() - k0) / k0
    assert abs(fitted[K_ERR] / ERROR - 1) < 1e-3
    assert np.max(np.abs(np.delete(fitted, K_ERR))) < 1e-5


def test_energy_shift_normalisation_takes_the_frequency_argument(tmp_path, monkeypatch):
    """Fitted energy shifts do not depend on whether the ring's frequency is
    given as the argument or as the module value."""
    _two_workers(monkeypatch)
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    truth = ring.deepcopy()
    truth[quads[K_ERR]].PolynomB[1] *= 1.0 + ERROR
    # At fixed path length every corrector kick shifts the beam energy.
    measured = _measured(truth, bpm, hcor, vcor, frequency, fixedpathlength=True)
    fit_list = ("quads", "HCMEnergyShift", "VCMEnergyShift")
    args = (ring, bpm, hcor, vcor, quads, measured[:, :-1], measured[:, -1])
    # A truncated SVD makes the solution depend on the column normalisation.
    options = dict(algorithm="gn", nIter=1, fit_list=fit_list, include_dispersion=False,
                   apply_normalization=True, normalization_mode="componentwise",
                   svd_selection_method="user_input", cut_=len(quads) + 2,
                   Frequency=frequency, harmonic_number=HARMONIC_NUMBER)

    by_argument, _, _ = fit(*args, tmp_path / "argument", **options)
    with monkeypatch.context() as patch:
        _set_module_frequency(patch, frequency)
        by_module, _, _ = fit(*args, tmp_path / "module", **options)

    for key in ("HCMEnergyShift", "VCMEnergyShift"):
        shifts = np.asarray(by_module[key], dtype=float)
        assert np.max(np.abs(shifts)) > 0
        assert np.allclose(by_argument[key], shifts, rtol=1e-9, atol=1e-12 * np.max(np.abs(shifts)))


def test_no_frequency_is_the_module_value(tmp_path, monkeypatch):
    """A caller that passes nothing gets the module value of the calling
    process, bit for bit."""
    _two_workers(monkeypatch)
    ring, bpm, hcor, vcor, quads, _ = _ring()
    default = pyloco_module.fixed_parameters.Frequency
    truth = ring.deepcopy()
    truth[quads[K_ERR]].PolynomB[1] *= 1.0 + ERROR
    measured = _measured(truth, bpm, hcor, vcor, default, fixedpathlength=True)
    args = (ring, bpm, hcor, vcor, quads, measured, measured[:, -1])
    options = dict(algorithm="lm", nIter=1, fit_list=("quads", "HCMEnergyShift", "VCMEnergyShift"),
                   apply_normalization=True, normalization_mode="componentwise")

    nothing = fit(*args, tmp_path / "nothing", **options)
    explicit = fit(*args, tmp_path / "explicit", Frequency=default, **options)

    for passed_nothing, passed_default in zip(nothing[1:], explicit[1:]):
        assert np.array_equal(passed_nothing, passed_default)
    for key in ("quads", "HCMEnergyShift", "VCMEnergyShift"):
        assert np.array_equal(nothing[0][key], explicit[0][key])
