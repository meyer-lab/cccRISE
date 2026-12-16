"""Resample a cohort to test how stable a CCC-RISE fit is.

Jackknife refits leave out one patient at a time (`jackknife_units`,
`leave_out_patient`), and seed refits start the same data from other seeds
(`replicate_seed`). To compare each refit with the original fit, use
`rank_selection.per_component_fms`.
"""

from typing import Any, cast

import anndata
import numpy as np


def jackknife_units(data: anndata.AnnData, patient_name: str) -> np.ndarray:
    """List the patients that jackknife refits leave out, in sorted order.

    Because the order is fixed, jackknife replicate ``i`` always leaves out
    the same patient. Pass each patient to `leave_out_patient`.
    """
    return np.unique(np.asarray(data.obs[patient_name]).astype(str))


def leave_out_patient(
    data: anndata.AnnData, patient_name: str, patient: str
) -> anndata.AnnData:
    """Remove every cell of one patient for a jackknife refit.

    The patient loses all of their conditions. No cells are resampled, so the
    other conditions keep their cells and labels.

    Parameters
    ----------
    data : anndata.AnnData
        Prepared single-cell data.
    patient_name : str
        Column of ``data.obs`` that holds each cell's patient.
    patient : str
        The patient to leave out, e.g., from `jackknife_units`.

    Returns
    -------
    anndata.AnnData
        A copy without the patient's cells. Its gene means in ``var["means"]``
        are recomputed from the remaining cells, because RISE centers the data
        with them and the communication scores add them back.

    Raises
    ------
    ValueError
        If no cell belongs to `patient`.
    """
    keep = np.asarray(data.obs[patient_name]).astype(str) != str(patient)
    if keep.all():
        raise ValueError(f"No cells of patient {patient!r} in {patient_name!r}.")
    left = data[keep].copy()
    left.var["means"] = np.asarray(cast(Any, left.X).mean(axis=0)).ravel()
    return left


def replicate_seed(random_state: int, replicate: int) -> int:
    """Return the seed of one refit, ``random_state * 1000 + replicate + 1``.

    Use the same seed for the RISE and CPD fits of a refit. The ``+ 1`` keeps
    `random_state` itself for the original fit, so no refit starts from the
    same point as the original.
    """
    return random_state * 1000 + replicate + 1
