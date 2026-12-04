"""The explorer app's copy of the paper results matches the paper's."""

import filecmp

import pytest

from cccrise.app.data import APP_DATA_DIR
from cccrise.app.sync_results import PAPER_DATA_DIR, RESULT_FILES


@pytest.mark.parametrize("relative", RESULT_FILES)
def test_app_results_match_paper(relative):
    if not (PAPER_DATA_DIR / relative).exists():
        pytest.skip("the paper's results are not in this checkout")
    assert filecmp.cmp(
        APP_DATA_DIR / relative, PAPER_DATA_DIR / relative, shallow=False
    ), f"{relative} differs; run `python -m cccrise.app.sync_results`"
