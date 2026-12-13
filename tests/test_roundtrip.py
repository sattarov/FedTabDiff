"""Encode -> decode round-trip test for fedtabdiff_modules.decode_samples.

Uses deterministic, well-separated embeddings so that nearest-neighbour
decoding must recover the original categorical codes exactly.
"""
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, QuantileTransformer

from fedtabdiff.fedtabdiff_modules import decode_samples

CAT_ATTRS = ['dept', 'char title']
NUM_ATTRS = ['amount']
N_CAT_EMB = 4
N_CAT_TOKENS = 3


def test_encode_decode_roundtrip():
    rng = np.random.default_rng(0)
    n_samples = 50

    # original categorical codes per attribute
    codes = np.column_stack([
        rng.integers(0, 3, n_samples),   # dept: tokens 0..2
        rng.integers(0, 2, n_samples),   # char title: tokens 0..1
    ])
    amount = rng.normal(100.0, 25.0, n_samples)

    # encode numeric attributes
    num_scaler = QuantileTransformer(output_distribution='normal', random_state=0)
    num_scaler.fit(amount.reshape(-1, 1))
    num_scaled = num_scaler.transform(amount.reshape(-1, 1))

    # deterministic, well-separated embeddings (identity rows)
    embeddings = torch.eye(N_CAT_TOKENS, N_CAT_EMB)
    label_encoder = LabelEncoder().fit(np.arange(N_CAT_TOKENS))

    # encode: per-attribute categorical embeddings concatenated with scaled numerics
    cat_emb = torch.cat((
        embeddings[torch.LongTensor(codes[:, 0])],
        embeddings[torch.LongTensor(codes[:, 1])],
    ), dim=1)
    samples = torch.cat((cat_emb, torch.FloatTensor(num_scaled)), dim=1)

    # decode back to a dataframe
    decoded = decode_samples(
        samples=samples,
        cat_dim=N_CAT_EMB * len(CAT_ATTRS),
        n_cat_emb=N_CAT_EMB,
        num_attrs=NUM_ATTRS,
        cat_attrs=CAT_ATTRS,
        num_scaler=num_scaler,
        vocab_per_attr={'dept': {0, 1, 2}, 'char title': {0, 1}},
        label_encoder=label_encoder,
        embeddings=embeddings,
    )

    assert list(decoded.columns) == [*CAT_ATTRS, *NUM_ATTRS]
    # categorical codes must be recovered exactly
    assert decoded['dept'].values.tolist() == codes[:, 0].tolist()
    assert decoded['char title'].values.tolist() == codes[:, 1].tolist()
    # numeric values must be recovered up to interpolation error
    assert np.allclose(decoded['amount'].values, amount, atol=1e-3)