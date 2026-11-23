"""Cálculo de potencia pareada y filtro de elegibilidad S_R2L."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from count_r2l_eligible import integers, probable_year, r2l_changes  # noqa: E402
from power_paired import minimum_detectable, pairs_needed  # noqa: E402


def test_connor_reference_value() -> None:
    assert pairs_needed(0.05, 0.15, 0.05, 0.80) == pytest.approx(468.6, abs=0.1)


def test_mde_shrinks_with_n_and_inverts_pairs_needed() -> None:
    small, large = minimum_detectable(89, 0.15, 0.05, 0.8), minimum_detectable(900, 0.15, 0.05, 0.8)
    assert large < small
    assert pairs_needed(large, 0.15, 0.05, 0.8) == pytest.approx(900, rel=1e-3)
    assert minimum_detectable(10, 0.10, 0.025, 0.8) != minimum_detectable(10, 0.10, 0.025, 0.8)  # nan: indetectable


def test_eligibility_filter() -> None:
    assert integers('Paid $12345 for 3.5 kg and 1,200 units in 2019.') == ['12345', '2019']
    assert [n for n in integers('a 12345 b 123456 c 4000') if r2l_changes(n)] == ['12345', '4000']
    assert probable_year('2019') and not probable_year('4000')
