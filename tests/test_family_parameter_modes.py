"""A family parameter can scale or offset its members instead of setting them.

A family ("group") parameter (``individuals=False``) is one absolute value
written into every member, so magnets that share a power supply but differ
in the lattice cannot be fitted as one parameter.
``FitInitConfig.group_mode`` chooses, per block (``"quads"``,
``"skew_quads"``), how the parameter acts on the members:

- ``"absolute"`` (default): every member gets the value;
- ``"scale"``: member i gets ``K_i,0 * s``, start ``s = 1``;
- ``"offset"``: member i gets ``K_i,0 + d``, start ``d = 0``;

with ``K_i,0`` the member's value in the lattice the fit starts from.
"""

import contextlib
import io

import at
import numpy as np
import pytest

import pyLOCO.pyloco as pyloco_module
import pyLOCO.response_matrix as response_matrix_module
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import calculate_quads_jacobian, pyloco
from pyLOCO.response_matrix import response_matrix
import pyLOCO.set_parameters as set_parameters

KICK = 1e-5
RF_STEP = -3000.0
HARMONIC_NUMBER = 167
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
    qf = [int(q) for q in at.get_refpts(ring, "QF")]
    qd = [int(q) for q in at.get_refpts(ring, "QD")]
    # Three families: QF of cells 1-2, QF of cells 3-4, all QD.
    families = [qf[:2], qf[2:], qd]
    frequency = HARMONIC_NUMBER * 2.99792458e8 / ring.circumference
    return ring, bpm, hcor, vcor, families, frequency


def _steps(hcor, vcor):
    return [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]


def _response(ring, bpm, hcor, vcor, frequency, include_dispersion=True):
    return response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor], dkick=_steps(hcor, vcor),
        calculator="Linear", includeDispersion=include_dispersion,
        rfStep=RF_STEP, Frequency=frequency, HarmNumber=HARMONIC_NUMBER,
    ))


def _values(ring, members, block):
    return np.array([getattr(ring[q], ATTRIBUTES[block])[1] for q in members])


def _set(ring, members, block, values):
    for q, value in zip(members, values):
        getattr(ring[q], ATTRIBUTES[block])[1] = value


def _config(fit_list, steps, **modes):
    config = FitInitConfig(fit_list=fit_list, CMstep=steps)
    config.group_mode.update(modes)
    return config


def _fit(ring, measured, setup, block, ords, config, nIter=3,
         individuals=False, other_ords=(), **options):
    """Fit `block` over the families `ords`; `other_ords` are the other block's."""
    _, bpm, hcor, vcor, _, frequency = setup
    steps = _steps(hcor, vcor)
    fit_list = (block,)
    with contextlib.redirect_stdout(io.StringIO()):
        return pyloco(
            ring, algorithm="gn", nIter=nIter,
            used_bpms_ords=bpm, used_cor_ords=[hcor, vcor],
            quads_ords=ords if block == "quads" else list(other_ords),
            skew_ords=ords if block == "skew_quads" else list(other_ords),
            CAVords=[], quads_tilt_ind=[],
            nHBPM=len(bpm), nVBPM=len(bpm),
            nHorCOR=len(hcor), nVerCOR=len(vcor),
            orm_measured=measured, weights=np.ones((2 * len(bpm), 1)),
            includeDispersion=True,
            measured_eta_x=measured[:len(bpm), -1],
            measured_eta_y=measured[len(bpm):, -1],
            CMstep=steps, rfStep=RF_STEP, Frequency=frequency,
            harmonic_number=HARMONIC_NUMBER,
            fit_list=fit_list,
            quad_individuals=individuals, skew_individuals=individuals,
            fit_cfg=config, remove_coupling_=False, show_svd_plot=False,
            **options,
        )


@pytest.fixture
def setup(monkeypatch):
    setup = _ring()
    monkeypatch.setattr(response_matrix_module.fixed_parameters, "Frequency", setup[-1])
    return setup


def _unequal_quad_setup(setup):
    """Family 0 has strengths K and 1.1 K; measured with it scaled by 1.005."""
    ring, bpm, hcor, vcor, families, frequency = setup
    k = _values(ring, families[0], "quads")
    _set(ring, families[0], "quads", [k[0], 1.1 * k[0]])
    truth = ring.deepcopy()
    _set(truth, families[0], "quads", _values(ring, families[0], "quads") * 1.005)
    return _response(truth, bpm, hcor, vcor, frequency)


def test_scale_fits_a_family_of_unequal_members(setup, tmp_path):
    ring, _, hcor, vcor, families, _ = setup
    measured = _unequal_quad_setup(setup)
    config = _config(("quads",), _steps(hcor, vcor), quads="scale")
    states = []
    _, fit_dicts, fitted, *_ = _fit(
        ring.deepcopy(), measured, setup, "quads", families, config,
        output_dir=tmp_path, initial_state_callback=states.append,
    )
    assert np.array_equal(states[0]["fit_parameters"], np.ones(3))
    s = fit_dicts[max(fit_dicts)]["quads"]
    assert abs(s[0] - 1.005) < 2e-6
    assert np.max(np.abs(s[1:] - 1.0)) < 1e-5
    k = _values(fitted, families[0], "quads")
    assert k[1] / k[0] == pytest.approx(1.1, rel=1e-12)
    assert k[0] == pytest.approx(1.2 * s[0], rel=1e-12)
    # The caller's configuration is not changed by the fit.
    assert getattr(config, "group_reference", None) is None


def test_offset_fits_a_skew_family_of_unequal_members(setup, tmp_path):
    ring, bpm, hcor, vcor, families, frequency = setup
    skews = [[families[0][0], families[2][1]], [families[1][0]]]
    start = np.array([2e-3, -1e-3])
    _set(ring, skews[0], "skew_quads", start)
    _set(ring, skews[1], "skew_quads", [5e-4])
    truth = ring.deepcopy()
    d = 3e-4
    _set(truth, skews[0], "skew_quads", start + d)
    measured = _response(truth, bpm, hcor, vcor, frequency)
    config = _config(("skew_quads",), _steps(hcor, vcor), skew_quads="offset")
    states = []
    _, fit_dicts, fitted, *_ = _fit(
        ring.deepcopy(), measured, setup, "skew_quads", skews, config,
        nIter=2, output_dir=tmp_path, initial_state_callback=states.append,
    )
    assert np.array_equal(states[0]["fit_parameters"], np.zeros(2))
    fitted_d = fit_dicts[max(fit_dicts)]["skew_quads"]
    assert abs(fitted_d[0] - d) < 1e-8
    assert abs(fitted_d[1]) < 1e-8
    values = _values(fitted, skews[0], "skew_quads")
    assert values[0] - values[1] == pytest.approx(start[0] - start[1], rel=1e-12)
    assert values[0] == pytest.approx(start[0] + fitted_d[0], rel=1e-12)


# (block, mode, parameter value at which the column is evaluated, step)
JACOBIAN_CASES = [
    ("quads", "scale", 1.003, 1e-3),
    ("skew_quads", "offset", 2e-4, 5e-4),
    ("skew_quads", "scale", 1.2, 1e-2),
]


def _jacobian_setup(block, mode, value):
    ring, bpm, hcor, vcor, families, frequency = _ring()
    members = families[0]
    if block == "quads":
        start = np.array([1.2, 1.32])
    else:
        start = np.array([2e-3, -1e-3])
    _set(ring, members, block, start)
    config = FitInitConfig()
    config.group_mode[block] = mode
    config.group_reference = {block: set_parameters.record_group_reference(ring, [members], block, config)}
    # Evaluate away from the start point: the column is d C / d(parameter).
    set_parameters.set_correction(ring, [value], [members], individuals=False, block=block, config=config)
    return ring, bpm, hcor, vcor, members, frequency, start, config


def _numerical_column(block, mode, value, step, difference, n_workers, tmp_path):
    ring, bpm, hcor, vcor, members, frequency, _, config = _jacobian_setup(block, mode, value)
    c_model = _response(ring, bpm, hcor, vcor, frequency)
    jacobian, deltas = calculate_quads_jacobian(
        ring, c_model, _steps(hcor, vcor), [hcor, vcor], bpm, [members],
        step, np.eye(2 * len(bpm)), False,
        np.zeros(len(hcor)), np.zeros(len(vcor)), RF_STEP,
        block=block, CAVords=[], auto_correct_delta=False,
        fit_cfg=config, output_dir=tmp_path, processes=n_workers,
        includeDispersion=True, orm_calculator="Linear", Frequency=frequency,
        harmonic_number=HARMONIC_NUMBER, jacobian_difference=difference,
    )
    return jacobian, deltas


def _independent_column(block, mode, value, step, difference):
    """The difference of the model response with every member moved."""
    ring, bpm, hcor, vcor, members, frequency, start, _ = _jacobian_setup(block, mode, value)

    def response_at(parameter):
        probe = ring.deepcopy()
        members_values = start * parameter if mode == "scale" else start + parameter
        _set(probe, members, block, members_values)
        return _response(probe, bpm, hcor, vcor, frequency)

    if difference == "forward":
        return (response_at(value + step) - response_at(value)) / step
    return (response_at(value + step) - response_at(value - step)) / (2 * step)


@pytest.mark.parametrize("block, mode, value, step", JACOBIAN_CASES)
@pytest.mark.parametrize("difference", ["central", "forward"])
@pytest.mark.parametrize("n_workers", [1, 2])
def test_jacobian_column_is_the_difference_with_every_member_moved(
        tmp_path, block, mode, value, step, difference, n_workers):
    jacobian, deltas = _numerical_column(
        block, mode, value, step, difference, n_workers, tmp_path,
    )
    expected = _independent_column(block, mode, value, step, difference)
    assert jacobian.shape == (1,) + expected.shape
    assert np.array_equal(deltas, [step])
    assert np.allclose(jacobian[0], expected, rtol=1e-6, atol=1e-12 * np.max(np.abs(expected)))
    assert np.max(np.abs(expected)) > 0


@pytest.mark.parametrize("difference", ["central", "forward"])
def test_quadrupole_offset_column_with_the_default_step(tmp_path, difference):
    """No step given: d moves by 1e-3 of the largest start value."""
    block, mode, value = "quads", "offset", 0.05
    jacobian, deltas = _numerical_column(block, mode, value, None, difference, 1, tmp_path)
    step = 1e-3 * 1.32
    assert np.array_equal(deltas, [step])
    expected = _independent_column(block, mode, value, step, difference)
    assert np.allclose(jacobian[0], expected, rtol=1e-6, atol=1e-12 * np.max(np.abs(expected)))


def test_jacobian_workers_without_shared_memory(tmp_path, monkeypatch):
    """The same column when the workers receive the arrays by pickle."""
    def refuse(*args, **kwargs):
        raise PermissionError("shared memory unavailable")

    monkeypatch.setattr(pyloco_module.shared_memory, "SharedMemory", refuse)
    block, mode, value, step = JACOBIAN_CASES[0]
    for difference in ("central", "forward"):
        jacobian, _ = _numerical_column(block, mode, value, step, difference, 2, tmp_path)
        expected = _independent_column(block, mode, value, step, difference)
        assert np.allclose(jacobian[0], expected, rtol=1e-6, atol=1e-12 * np.max(np.abs(expected)))


def _uniform_fit(setup, tmp_path, config):
    ring, bpm, hcor, vcor, families, frequency = setup
    truth = ring.deepcopy()
    _set(truth, families[1], "quads", _values(ring, families[1], "quads") * 1.005)
    measured = _response(truth, bpm, hcor, vcor, frequency)
    return _fit(ring.deepcopy(), measured, setup, "quads", families, config,
                output_dir=tmp_path)


def _all_strengths(ring, families):
    return np.concatenate([_values(ring, members, "quads") for members in families])


def test_scale_and_absolute_agree_on_uniform_families(setup, tmp_path):
    _, _, hcor, vcor, families, _ = setup
    steps = _steps(hcor, vcor)
    absolute = _uniform_fit(setup, tmp_path, _config(("quads",), steps))
    scale = _uniform_fit(setup, tmp_path, _config(("quads",), steps, quads="scale"))
    k_absolute = _all_strengths(absolute[2], families)
    k_scale = _all_strengths(scale[2], families)
    assert np.max(np.abs(k_scale / k_absolute - 1.0)) < 1e-9
    k_fit = absolute[1][max(absolute[1])]["quads"]
    s_fit = scale[1][max(scale[1])]["quads"]
    assert np.allclose(s_fit * np.array([1.2, 1.2, -1.2]), k_fit, rtol=1e-9, atol=0)


def test_default_is_absolute(setup, tmp_path):
    _, _, hcor, vcor, families, _ = setup
    steps = _steps(hcor, vcor)
    assert FitInitConfig().group_mode == {"quads": "absolute", "skew_quads": "absolute"}
    default = _uniform_fit(setup, tmp_path, _config(("quads",), steps))
    explicit = _uniform_fit(
        setup, tmp_path,
        _config(("quads",), steps, quads="absolute", skew_quads="absolute"),
    )
    assert all(np.array_equal(a, b) for a, b in zip(default[0], explicit[0]))
    assert np.array_equal(
        _all_strengths(default[2], families), _all_strengths(explicit[2], families)
    )


def test_absolute_still_refuses_unequal_members(setup, tmp_path):
    ring, bpm, hcor, vcor, families, frequency = setup
    _set(ring, families[0], "quads", [1.2, 1.32])
    with pytest.raises(ValueError, match="contains different nominal strengths"):
        calculate_quads_jacobian(
            ring, _response(ring, bpm, hcor, vcor, frequency), _steps(hcor, vcor),
            [hcor, vcor], bpm, [families[0]], None, np.eye(2 * len(bpm)), False,
            np.zeros(len(hcor)), np.zeros(len(vcor)), RF_STEP,
            block="quads", CAVords=[], fit_cfg=FitInitConfig(),
            output_dir=tmp_path, processes=1, includeDispersion=True,
            Frequency=frequency, harmonic_number=HARMONIC_NUMBER,
        )


def test_individual_parameters_ignore_the_mode():
    ring, _, _, _, families, _ = _ring()
    config = FitInitConfig()
    config.group_mode["quads"] = "scale"
    set_parameters.set_correction(ring, [0.5, 0.7], families[0], individuals=True,
                   block="quads", config=config)
    assert np.array_equal(_values(ring, families[0], "quads"), [0.5, 0.7])


@pytest.mark.parametrize("options, match", [
    ({"quad_jacobian_calculator": "Analytical"}, "Analytical"),
    ({"continue_from_previous": True, "previous_fit_dict": {0: {"quads": [1.0]}}},
     "continue_from_previous"),
])
def test_unsupported_combinations_are_refused(setup, tmp_path, options, match):
    ring, bpm, hcor, vcor, families, frequency = setup
    measured = _response(ring, bpm, hcor, vcor, frequency)
    config = _config(("quads",), _steps(hcor, vcor), quads="scale")
    with pytest.raises(ValueError, match=match):
        _fit(ring, measured, setup, "quads", families, config, nIter=1,
             output_dir=tmp_path, **options)


def test_unknown_mode_is_refused(setup, tmp_path):
    ring, bpm, hcor, vcor, families, frequency = setup
    measured = _response(ring, bpm, hcor, vcor, frequency)
    config = _config(("quads",), _steps(hcor, vcor), quads="relative")
    with pytest.raises(ValueError, match="group_mode"):
        _fit(ring, measured, setup, "quads", families, config, nIter=1,
             output_dir=tmp_path)


def test_a_mode_on_individual_parameters_is_refused(setup, tmp_path):
    ring, bpm, hcor, vcor, families, frequency = setup
    measured = _response(ring, bpm, hcor, vcor, frequency)
    config = _config(("quads",), _steps(hcor, vcor), quads="scale")
    individual = [q for members in families for q in members]
    with pytest.raises(ValueError, match="quad_individuals=True"):
        _fit(ring, measured, setup, "quads", individual, config, nIter=1,
             individuals=True, output_dir=tmp_path)


def test_a_mode_on_a_block_not_fitted_changes_nothing(setup, tmp_path):
    """Skews set to "scale" (all zero, which a fitted block refuses) while
    only the quadrupoles are fitted: the fit is the absolute one."""
    _, _, hcor, vcor, families, _ = setup
    steps = _steps(hcor, vcor)
    skews = [[families[0][0], families[2][0]]]

    def fit(config):
        ring, bpm, _, _, _, frequency = setup
        truth = ring.deepcopy()
        _set(truth, families[1], "quads", _values(ring, families[1], "quads") * 1.005)
        measured = _response(truth, bpm, hcor, vcor, frequency)
        return _fit(ring.deepcopy(), measured, setup, "quads", families, config,
                    nIter=1, other_ords=skews, output_dir=tmp_path)

    absolute = fit(_config(("quads",), steps))
    with_mode = fit(_config(("quads",), steps, skew_quads="scale"))
    assert np.array_equal(absolute[0][-1], with_mode[0][-1])
    assert all(
        np.array_equal(absolute[1][0][key], with_mode[1][0][key])
        for key in absolute[1][0]
        if absolute[1][0][key] is not None
    )


def test_a_jacobian_file_is_refused_in_scale_mode_and_used_in_absolute(
        setup, tmp_path, monkeypatch):
    ring, bpm, hcor, vcor, families, frequency = setup
    steps = _steps(hcor, vcor)
    truth = ring.deepcopy()
    _set(truth, families[1], "quads", _values(ring, families[1], "quads") * 1.005)
    measured = _response(truth, bpm, hcor, vcor, frequency)
    saved = _fit(ring.deepcopy(), measured, setup, "quads", families,
                 _config(("quads",), steps), nIter=1,
                 save_jacobians=True, output_dir=tmp_path / "first")
    (jacobian_file,) = (tmp_path / "first" / "jacobians" / "quads").glob("*.h5")

    def not_computed(*args, **kwargs):
        raise AssertionError("the Jacobian file was not used")

    monkeypatch.setattr(pyloco_module, "calculate_quads_jacobian", not_computed)
    loaded = _fit(ring.deepcopy(), measured, setup, "quads", families,
                  _config(("quads",), steps), nIter=1,
                  quad_jacobian_file=jacobian_file, force_recompute=False,
                  output_dir=tmp_path / "second")
    assert np.array_equal(saved[0][0], loaded[0][0])

    with pytest.raises(ValueError, match="precomputed Jacobian file"):
        _fit(ring.deepcopy(), measured, setup, "quads", families,
             _config(("quads",), steps, quads="scale"), nIter=1,
             quad_jacobian_file=jacobian_file, force_recompute=False,
             output_dir=tmp_path / "third")
