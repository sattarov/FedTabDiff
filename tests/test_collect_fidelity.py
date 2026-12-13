"""Unit tests for utils.collect_fidelity."""
import numpy as np
import pandas as pd
import pytest
from sdv.metadata import Metadata

from fedtabdiff.utils import collect_fidelity


def _detect_metadata(df):
    return Metadata.detect_from_dataframes({'data': df})


def test_collect_fidelity_mixed_columns():
    rng = np.random.default_rng(0)
    n = 200
    real = pd.DataFrame({
        'dept': rng.choice(['A', 'B', 'C'], n),
        'amount': rng.normal(0.0, 1.0, n),
    })
    synthetic = pd.DataFrame({
        'dept': rng.choice(['A', 'B', 'C'], n),
        'amount': rng.normal(0.0, 1.0, n),
    })

    scores = collect_fidelity(real, synthetic, _detect_metadata(real))

    assert 'fidelity' in scores
    assert 0.0 <= scores['fidelity'] <= 1.0


def test_undefined_column_type_raises_valueerror():
    # SDV 2.x detects datetime columns; collect_fidelity must reject them
    # with a ValueError naming the offending column instead of a bare Exception.
    df = pd.DataFrame({
        'when': pd.to_datetime(['2024-01-01', '2024-06-15', '2025-01-01']),
    })

    with pytest.raises(ValueError, match="'when'"):
        collect_fidelity(df, df, _detect_metadata(df))