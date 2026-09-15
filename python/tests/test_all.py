import pytest
import stellars


def test_sum_as_string():
    assert stellars.sum_as_string(1, 1) == "2"
