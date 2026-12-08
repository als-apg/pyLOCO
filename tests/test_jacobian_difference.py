"""The difference scheme of the numerical Jacobian is an argument.

The numerical quadrupole and skew-quadrupole Jacobians are a central
difference, ``[C(K + dK) - C(K - dK)] / (2 dK)``.  A one-sided (forward)
difference, ``[C(K + dK) - C(K)] / dK``, is the scheme of other LOCO
implementations; a fit that is to reproduce one of them needs the same
scheme and the same starting steps.  The two differ by
``[C(K + dK) - 2 C(K) + C(K - dK)] / (2 dK)``, which is of first order
in the step.
"""

import contextlib
import io

import at
import numpy as np
import pytest

import pyLOCO.pyloco as pyloco_module
import pyLOCO.response_matrix as response_matrix_module
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import (
    calculate_quads_dispersion_jacobian,
    calculate_quads_jacobian,
    pyloco,
)
from pyLOCO.response_matrix import response_matrix

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167
# Fixed steps large enough that the two schemes differ well above
# rounding: a relative quadrupole step and an absolute skew step.
QUAD_STEP = 1e-2
SKEW_STEP = 5e-3

ATTRIBUTES = {"quads": "PolynomB", "skew_quads": "PolynomA"}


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


def _response(ring, bpm, hcor, vcor, frequency):
    return response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor], dkick=_steps(hcor, vcor),
        calculator="Linear", includeDispersion=True, rfStep=RF_STEP,
        Frequency=frequency, HarmNumber=HARMONIC_NUMBER,
    ))


def jacobian(setup, block, step, output_dir, n_workers, **options):
    """Numerical Jacobian of one block with a fixed step, in workers."""
    ring, bpm, hcor, vcor, quads, frequency = setup
    c_model = _response(ring, bpm, hcor, vcor, frequency)
    if block == "quads":
        step = np.asarray([step * ring[q].PolynomB[1] for q in quads])
    return calculate_quads_jacobian(
        ring, c_model, _steps(hcor, vcor), [hcor, vcor], bpm, quads,
        step, np.eye(2 * len(bpm)), True,
        np.zeros(len(hcor)), np.zeros(len(vcor)), RF_STEP,
        block=block, CAVords=[], auto_correct_delta=False,
        fit_cfg=FitInitConfig(), output_dir=output_dir, processes=n_workers,
        includeDispersion=True, orm_calculator="Linear", Frequency=frequency,
        harmonic_number=HARMONIC_NUMBER, **options,
    )


def responses(setup, block, deltas):
    """C(K - dK), C(K), C(K + dK) per parameter, in this process."""
    ring, bpm, hcor, vcor, quads, frequency = setup
    attribute = ATTRIBUTES[block]
    out = []
    for quad, delta in zip(quads, deltas):
        values = getattr(ring[quad], attribute)
        k0 = values[1]
        evaluated = []
        for sign in (-1.0, 0.0, 1.0):
            values[1] = k0 + sign * delta
            evaluated.append(_response(ring, bpm, hcor, vcor, frequency))
        values[1] = k0
        out.append(evaluated)
    return out


def _close(actual, expected):
    """rtol 1e-6 with an absolute floor 1e-9 of the largest reference value."""
    return np.allclose(actual, expected, rtol=1e-6, atol=1e-9 * np.max(np.abs(expected)))


@pytest.mark.parametrize("block, step", [("quads", QUAD_STEP), ("skew_quads", SKEW_STEP)])
@pytest.mark.parametrize("n_workers", [1, 2])
def test_forward_jacobian_is_the_one_sided_difference(tmp_path, block, step, n_workers):
    setup = _ring()
    j_forward, deltas = jacobian(
        setup, block, step, tmp_path, n_workers, jacobian_difference="forward",
    )
    j_central, central_deltas = jacobian(setup, block, step, tmp_path, n_workers)
    assert np.array_equal(deltas, central_deltas)

    triples = responses(setup, block, deltas)
    forward = np.stack([(p - c) / d for (_, c, p), d in zip(triples, deltas)])
    central = np.stack([(p - m) / (2 * d) for (m, _, p), d in zip(triples, deltas)])
    second_order = np.stack(
        [(p - 2 * c + m) / (2 * d) for (m, c, p), d in zip(triples, deltas)]
    )

    assert _close(j_forward, forward)
    assert _close(j_central, central)
    # The schemes differ by the second-order term, and by a visible amount.
    assert _close(j_forward - j_central, second_order)
    assert np.max(np.abs(second_order)) > 1e-4 * np.max(np.abs(central))


def test_central_is_the_default(tmp_path):
    setup = _ring()
    j_default, d_default = jacobian(setup, "skew_quads", SKEW_STEP, tmp_path, 2)
    j_central, d_central = jacobian(
        setup, "skew_quads", SKEW_STEP, tmp_path, 2, jacobian_difference="central",
    )
    assert np.array_equal(j_default, j_central)
    assert np.array_equal(d_default, d_central)


def test_unknown_difference_is_refused(tmp_path):
    with pytest.raises(ValueError, match="difference"):
        jacobian(_ring(), "quads", QUAD_STEP, tmp_path, 1, jacobian_difference="backward")


def test_pyloco_hands_scheme_and_skew_step_to_the_jacobian(tmp_path, monkeypatch):
    ring, bpm, hcor, vcor, quads, frequency = _ring()
    monkeypatch.setattr(response_matrix_module.fixed_parameters, "Frequency", frequency)
    measured = _response(ring, bpm, hcor, vcor, frequency)
    seen = []
    compute_jacobian = pyloco_module.compute_jacobian

    def spy(*args, **kwargs):
        seen.append((kwargs.get("jacobian_difference"), kwargs.get("delta_skew_")))
        return compute_jacobian(*args, **kwargs)

    monkeypatch.setattr(pyloco_module, "compute_jacobian", spy)
    steps = [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]
    fit_list = ("skew_quads",)

    def fit(**options):
        with contextlib.redirect_stdout(io.StringIO()):
            pyloco(
                ring.deepcopy(), algorithm="gn", nIter=1,
                used_bpms_ords=bpm, used_cor_ords=[hcor, vcor],
                quads_ords=[], skew_ords=list(quads), CAVords=[], quads_tilt_ind=[],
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
                remove_coupling_=False, show_svd_plot=False,
                output_dir=tmp_path, **options,
            )

    fit()
    fit(jacobian_difference="forward", delta_skew=SKEW_STEP)
    assert seen == [
        ("central", pyloco_module.fixed_parameters.delta_skew),
        ("forward", SKEW_STEP),
    ]


def test_forward_dispersion_column_in_full_response_workers(tmp_path):
    """The dispersion column of the analytical calculators, computed in the
    full-response workers, takes the forward difference too."""
    setup = _ring()
    ring, bpm, hcor, vcor, quads, frequency = setup
    deltas = np.asarray([QUAD_STEP * ring[q].PolynomB[1] for q in quads])
    j_eta, used = calculate_quads_dispersion_jacobian(
        ring, _response(ring, bpm, hcor, vcor, frequency), _steps(hcor, vcor),
        [hcor, vcor], bpm, quads, deltas, np.eye(2 * len(bpm)), True,
        np.zeros(len(hcor)), np.zeros(len(vcor)), RF_STEP,
        CAVords=[], auto_correct_delta=False, fit_cfg=FitInitConfig(),
        use_mp=True, workers=2, mp_worker_mode="legacy_full_orm",
        difference="forward", harmonic_number=HARMONIC_NUMBER,
        frequency=frequency,
    )
    triples = responses(setup, "quads", used)
    forward = np.stack([(p - c)[:, -1] / d for (_, c, p), d in zip(triples, used)])
    assert _close(j_eta, forward)
