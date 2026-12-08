"""pyloco(fixedpathlength=True) must fit with the fixed-path-length model.

A storage ring runs at a fixed RF frequency, so a horizontal corrector kick
changes the closed orbit at a fixed path length: the orbit response carries
the dispersion term that ``response_matrix(fixedpathlength=True)`` adds.  The
measured response below is simulated directly with pyAT at fixed path length
(``find_sync_orbit``), one quadrupole is changed by +0.5 %, and the
quadrupoles alone are fitted.  The error must come back at its value.
"""

import at
import numpy as np

from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.pyloco import pyloco
from pyLOCO.response_matrix import response_matrix

KICK = 1e-5
ERROR = 0.005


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
    ring = cell * 20
    bpm = np.asarray(at.get_refpts(ring, at.Monitor), dtype=int)
    hcor = np.asarray(at.get_refpts(ring, "HCOR*"), dtype=int)
    vcor = np.asarray(at.get_refpts(ring, "VCOR*"), dtype=int)
    quads = np.asarray(at.get_refpts(ring, at.Quadrupole), dtype=int)
    return ring, bpm, hcor, vcor, quads


def _fixed_path_length_orm(ring, bpm, hcor, vcor, kick=KICK):
    """Orbit response at fixed path length, simulated with pyAT alone."""
    columns = []
    for plane, cors in ((0, hcor), (1, vcor)):
        for cor in cors:
            orbits = []
            for sign in (+1.0, -1.0):
                ring[cor].KickAngle[plane] = sign * kick / 2.0
                _, orbit = at.find_sync_orbit(ring, 0.0, refpts=bpm)
                orbits.append(np.concatenate((orbit[:, 0], orbit[:, 2])))
            ring[cor].KickAngle[plane] = 0.0
            columns.append(orbits[0] - orbits[1])
    return np.column_stack(columns)


def _model_orm(ring, bpm, hcor, vcor, fixedpathlength):
    return response_matrix(ring, config=RMConfig(
        bpm_ords=bpm, cm_ords=[hcor, vcor],
        dkick=[[KICK] * len(hcor), [KICK] * len(vcor)],
        calculator="Linear", includeDispersion=False,
        fixedpathlength=fixedpathlength,
    ))


def fit_quads_alone(ring, bpm, hcor, vcor, quads, measured, output_dir, **options):
    """Fit the quadrupoles alone; return their fitted relative changes."""
    steps = [np.full(len(hcor), KICK), np.full(len(vcor), KICK)]
    k0 = np.array([ring[q].PolynomB[1] for q in quads])
    _, fit_dict, *_ = pyloco(
        ring.deepcopy(),
        algorithm="gn",
        nIter=3,
        used_bpms_ords=bpm,
        used_cor_ords=[hcor, vcor],
        quads_ords=quads,
        skew_ords=[],
        CAVords=[],
        quads_tilt_ind=[],
        nHBPM=len(bpm), nVBPM=len(bpm),
        nHorCOR=len(hcor), nVerCOR=len(vcor),
        orm_measured=measured,
        weights=np.ones((2 * len(bpm), 1)),
        includeDispersion=False,
        measured_eta_x=np.zeros(len(bpm)),
        measured_eta_y=np.zeros(len(bpm)),
        CMstep=steps,
        rfStep=-3000.0,
        fit_list=("quads",),
        quad_individuals=True,
        fit_cfg=FitInitConfig(fit_list=("quads",), CMstep=steps, individuals=True),
        remove_coupling_=False,
        outlier_rejection=False,
        svd_selection_method="threshold",
        svd_threshold=1e-10,
        show_svd_plot=False,
        output_dir=output_dir,
        **options,
    )
    fitted = np.asarray(fit_dict[max(fit_dict)]["quads"], dtype=float).ravel()
    return (fitted - k0) / k0


def test_pyat_simulation_is_the_fixed_path_length_model():
    """Guard on the test's own premise: the simulated measurement is the
    fixed-path-length model, and differs from the constant-momentum one."""
    ring, bpm, hcor, vcor, _ = _ring()
    simulated = _fixed_path_length_orm(ring, bpm, hcor, vcor)
    with_term = _model_orm(ring, bpm, hcor, vcor, fixedpathlength=True)
    without_term = _model_orm(ring, bpm, hcor, vcor, fixedpathlength=False)
    scale = np.max(np.abs(simulated))
    assert np.max(np.abs(with_term - simulated)) < 1e-6 * scale
    assert np.max(np.abs(without_term - simulated)) > 1e-3 * scale


def test_fixed_path_length_reaches_the_fit_model(tmp_path):
    ring, bpm, hcor, vcor, quads = _ring()
    k_err = 4
    truth = ring.deepcopy()
    truth[quads[k_err]].PolynomB[1] *= 1.0 + ERROR
    measured = _fixed_path_length_orm(truth, bpm, hcor, vcor)

    fitted = fit_quads_alone(
        ring, bpm, hcor, vcor, quads, measured, tmp_path, fixedpathlength=True,
    )

    assert abs(fitted[k_err] / ERROR - 1) < 1e-3
    assert np.max(np.abs(np.delete(fitted, k_err))) < 1e-5
