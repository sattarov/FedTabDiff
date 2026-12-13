"""End-to-end smoke test: 2 federated clients, 1 server round, CPU only.

Runs the full pipeline (preprocessing -> partitioning -> Flower/Ray simulation
-> local training + denoising loss + fidelity evaluation) on a small synthetic
dataset. Should complete in well under a minute.

Run with:  pytest tests/smoke_test.py
"""
import numpy as np
import pandas as pd
import torch
import flwr as fl
from flwr.server.strategy import FedAvg
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

from fedtabdiff.FlowerClient import get_client_fn, get_eval_config
from fedtabdiff.FlowerServer import get_evaluate_server_fn
from fedtabdiff.fedtabdiff_modules import init_model
from fedtabdiff.utils import get_parameters, weighted_average

CAT_ATTRS = ['dept', 'char title']
NUM_ATTRS = ['amount']


def make_synthetic_data(n_rows=240, seed=7):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'dept': rng.choice(['42 COMMERCE', 'PUBLIC HEALTH'], n_rows),
        'char title': rng.choice(['PURCHASE OF SERVICES', 'GRANT'], n_rows),
        'amount': rng.normal(loc=100.0, scale=50.0, size=n_rows),
        # string labels so SDV detects them as categorical (int labels -> 'ordinal')
        'label': rng.integers(0, 2, n_rows).astype(str),
    })
    # add col name prefix to categorical entries (as in the demo pipeline)
    for cat_attr in CAT_ATTRS:
        df[cat_attr] = cat_attr + '_' + df[cat_attr].astype('str')
    return df


def build_exp_params():
    return dict(
        seed=7,
        batch_size=64,
        n_cat_emb=2,
        learning_rate=1e-3,
        mlp_layers=[32, 32],
        activation='lrelu',
        diffusion_steps=100,         # more steps -> fast sampling; NOTE: betas are
                                     # scaled by 1000/total_steps, so too few steps
                                     # would push beta_end > 1 and produce NaN alphas
        diffusion_beta_start=1e-4,
        diffusion_beta_end=0.02,
        scheduler='linear',
        server_rounds=1,
        client_rounds=1,
        n_clients=2,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=1,
        eval_rate_client=1,          # evaluate on every round
        eval_rate_server=1,
        device=torch.device('cpu'),
    )


def test_smoke_two_clients_one_round():
    exp_params = build_exp_params()
    df = make_synthetic_data()

    # preprocess (mirrors the pipeline in fedtabdiff.main)
    label = df['label'].values
    class_encoder = LabelEncoder().fit(label)
    label = class_encoder.transform(label)

    num_scaler = QuantileTransformer(output_distribution='normal', random_state=exp_params['seed'])
    num_scaler.fit(df[NUM_ATTRS])
    num_scaled = num_scaler.transform(df[NUM_ATTRS])

    vocabulary = np.unique(df[CAT_ATTRS])
    label_encoder = LabelEncoder().fit(vocabulary)
    cat_scaled = df[CAT_ATTRS].apply(label_encoder.transform)
    vocab_per_attr = {attr: set(cat_scaled[attr]) for attr in CAT_ATTRS}

    exp_params.update(
        n_cat_tokens=len(vocabulary),
        n_classes=len(np.unique(label)),
        cat_dim=exp_params['n_cat_emb'] * len(CAT_ATTRS),
        encoded_dim=exp_params['n_cat_emb'] * len(CAT_ATTRS) + len(NUM_ATTRS),
        vocab_per_attr=vocab_per_attr,
        num_scaler=num_scaler,
        num_attrs=NUM_ATTRS,
        cat_attrs=CAT_ATTRS,
        label_encoder=label_encoder,
    )

    cat_torch = torch.LongTensor(cat_scaled.values)
    num_torch = torch.FloatTensor(num_scaled)
    label_torch = torch.LongTensor(label)

    # non-IID partitions by label
    split_mapping = {k: np.argwhere(label == k).squeeze() for k in np.unique(label)}
    train_loaders, test_loaders = [], []
    for indices in split_mapping.values():
        train_set = TensorDataset(cat_torch[indices], num_torch[indices], label_torch[indices])
        train_loaders.append(DataLoader(train_set, batch_size=exp_params['batch_size'], shuffle=True))
        test_loaders.append((df.iloc[indices], label_torch[indices]))

    test_loader_server = (df, label_torch)

    synthesizer, _ = init_model(exp_params=exp_params)
    init_params = get_parameters(synthesizer)

    client_fn = get_client_fn(train_loaders=train_loaders, test_loaders=test_loaders, exp_params=exp_params)
    evaluate_server_fn = get_evaluate_server_fn(test_loader=test_loader_server, exp_params=exp_params)

    strategy = FedAvg(
        fraction_fit=exp_params['fraction_fit'],
        fraction_evaluate=exp_params['fraction_evaluate'],
        min_fit_clients=exp_params['min_fit_clients'],
        min_evaluate_clients=exp_params['min_evaluate_clients'],
        min_available_clients=exp_params['n_clients'],
        initial_parameters=fl.common.ndarrays_to_parameters(init_params),
        evaluate_fn=evaluate_server_fn,
        # aggregate per-client metrics so the real loss / fidelity reach the history
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=get_eval_config,
        on_evaluate_config_fn=get_eval_config,
    )

    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=exp_params['n_clients'],
        config=fl.server.ServerConfig(num_rounds=exp_params['server_rounds']),
        strategy=strategy,
        client_resources=None,
    )

    # centralized fidelity must be finite and in [0, 1]
    # NOTE: flwr history entries are (server_round, metric value) tuples
    fidelity_entries = hist.metrics_centralized['fidelity']
    assert len(fidelity_entries) == 1
    score = fidelity_entries[0][1]
    assert np.isfinite(score)
    assert 0.0 <= score <= 1.0

    # client fit metrics must contain the real denoising loss (A2 fix: the loss
    # used to be hard-coded 0.0). flwr aggregates fit metrics per round, so
    # there is one averaged entry per server round.
    fit_losses = hist.metrics_distributed_fit['loss']
    assert len(fit_losses) == exp_params['server_rounds']
    for _, loss in fit_losses:
        assert np.isfinite(loss)

    # server-side evaluation loss is the real denoising loss on the eval set
    # (round 0 returns None because evaluation is skipped there)
    cen_losses = [loss for _, loss in hist.losses_centralized if loss is not None]
    assert len(cen_losses) == 1
    assert all(np.isfinite(loss) for loss in cen_losses)