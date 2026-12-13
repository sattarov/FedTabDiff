"""FedTabDiff simulation entrypoint.

Loads hyperparameters from a YAML config file, preprocesses the demo dataset,
partitions it into non-IID client slices and runs the Flower (Ray) simulation.

Usage:
    python main.py --config configs/default.yaml
    fedtabdiff --config configs/default.yaml --device cpu --server-rounds 5
"""
from typing import Optional

import flwr as fl
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import typer
import yaml
from flwr.server.strategy import FedAvg
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

from .FlowerClient import get_client_fn, get_eval_config
from .FlowerServer import get_evaluate_server_fn
from .fedtabdiff_modules import init_model
from .utils import get_parameters, set_seeds, weighted_average

# Column schema of the bundled Philadelphia City Payments demo dataset.
CAT_ATTRS = [
    'fm', 'check date', 'department title', 'character title',
    'sub obj title', 'vendor name', 'contract description',
]
NUM_ATTRS = ['transaction amount']
LABEL_NAME = 'doc ref no prefix definition'

app = typer.Typer(add_completion=False, help="Run the FedTabDiff federated simulation.")


def load_config(config_path: str) -> dict:
    """Read hyperparameters from a YAML config file.

    Args:
        config_path (str): path to the YAML config file

    Returns:
        dict: configuration mapping
    """
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file '{config_path}' must contain a YAML mapping.")
    return cfg


def resolve_device(device_cfg: Optional[str]) -> torch.device:
    """Resolve 'auto'/'cpu'/'cuda' (or None) to a torch.device.

    Args:
        device_cfg (str, optional): device override from the CLI

    Returns:
        torch.device: resolved device
    """
    if device_cfg is None or device_cfg == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_cfg)


def build_exp_params(cfg: dict, device: torch.device,
                     seed: Optional[int] = None,
                     server_rounds: Optional[int] = None) -> dict:
    """Build the experiment parameter dict from the config, applying CLI overrides.

    Args:
        cfg (dict): raw config mapping
        device (torch.device): resolved device
        seed (int, optional): seed override
        server_rounds (int, optional): server rounds override

    Returns:
        dict: experiment parameters
    """
    exp_params = dict(cfg)
    exp_params.pop('data_path', None)
    exp_params['device'] = device
    if seed is not None:
        exp_params['seed'] = int(seed)
    if server_rounds is not None:
        exp_params['server_rounds'] = int(server_rounds)

    # set global seeds (clients additionally pin seed + partition id in client_fn)
    set_seeds(int(exp_params['seed']))
    return exp_params


def preprocess_data(data_path: str, exp_params: dict):
    """Load and preprocess the Philadelphia City Payments demo dataset.

    Args:
        data_path (str): path to the CSV (plain or zipped)
        exp_params (dict): experiment parameters, updated with derived data params

    Returns:
        tuple: (train dataframe, categorical tensor, numeric tensor, label tensor)
    """
    # read csv file
    train_raw = pd.read_csv(data_path)

    # remove underscore in column names for correct inverse decoding
    train_raw.columns = [col.replace('_', ' ') for col in train_raw.columns]

    # extract label and take subset of top 5 most frequent label values
    label = train_raw[LABEL_NAME]
    top_n = train_raw[LABEL_NAME].value_counts().nlargest(5).index
    train_raw = train_raw[train_raw[LABEL_NAME].isin(top_n)].reset_index(drop=True)

    # add col name to every entry to make them distinguishable for embedding
    for cat_attr in CAT_ATTRS:
        train_raw[cat_attr] = cat_attr + '_' + train_raw[cat_attr].astype('str')

    # extract and transform label
    label = train_raw[LABEL_NAME].fillna('NA')
    class_encoder = LabelEncoder().fit(label)
    label = class_encoder.transform(label)

    # take cat and num subsets
    train = train_raw[[*CAT_ATTRS, *NUM_ATTRS]].copy()
    train[CAT_ATTRS] = train[CAT_ATTRS].astype(str)

    print('Processed data: Train shape: {}'.format(train.shape))

    ### transform numeric attributes
    num_scaler = QuantileTransformer(output_distribution='normal', random_state=exp_params['seed'])
    num_scaler.fit(train[NUM_ATTRS])
    train_num_scaled = num_scaler.transform(train[NUM_ATTRS])

    ### transform categorical attributes
    vocabulary_classes = np.unique(train[CAT_ATTRS])
    label_encoder = LabelEncoder().fit(vocabulary_classes)
    train_cat_scaled = train[CAT_ATTRS].apply(label_encoder.transform)
    vocab_per_attr = {cat_attr: set(train_cat_scaled[cat_attr]) for cat_attr in CAT_ATTRS}

    # add processed data parameters to experiment parameters
    exp_params['n_cat_tokens'] = len(vocabulary_classes)
    exp_params['n_classes'] = len(np.unique(label))
    exp_params['cat_dim'] = exp_params['n_cat_emb'] * len(CAT_ATTRS)
    exp_params['encoded_dim'] = exp_params['cat_dim'] + len(NUM_ATTRS)
    exp_params['vocab_per_attr'] = vocab_per_attr
    exp_params['num_scaler'] = num_scaler
    exp_params['num_attrs'] = NUM_ATTRS
    exp_params['cat_attrs'] = CAT_ATTRS
    exp_params['label_encoder'] = label_encoder

    # init torch tensors
    train_num_torch = torch.FloatTensor(train_num_scaled)
    train_cat_torch = torch.LongTensor(train_cat_scaled.values)
    label_torch = torch.LongTensor(label)

    print('Encoded categorical data: Train shape: {}'.format(train_cat_torch.shape))
    print('Encoded numerical data: Train shape: {}'.format(train_num_torch.shape))

    return train, train_cat_torch, train_num_torch, label_torch


def build_data_loaders(train, train_cat_torch, train_num_torch, label_torch, exp_params):
    """Partition the preprocessed data into non-IID client slices (by label).

    Args:
        train (pd.DataFrame): processed training dataframe
        train_cat_torch (tensor): encoded categorical data
        train_num_torch (tensor): scaled numeric data
        label_torch (tensor): encoded labels
        exp_params (dict): experiment parameters

    Returns:
        tuple: (client train loaders, client evaluation sets)
    """
    # collect list of indices based on label (non-iid splits)
    unique_keys = np.unique(label_torch)
    data_split_mapping = {k: np.argwhere(label_torch == k).squeeze() for k in unique_keys}

    train_loaders_client = []
    test_loaders_client = []

    for indices in data_split_mapping.values():

        # pack train partition into TensorDataset
        train_set = TensorDataset(
            train_cat_torch[indices],
            train_num_torch[indices],
            label_torch[indices]
        )

        # pack evaluation partition
        test_set = (train.iloc[indices], label_torch[indices])

        train_loaders_client.append(DataLoader(train_set, batch_size=exp_params['batch_size'], shuffle=True))
        test_loaders_client.append(test_set)

    return train_loaders_client, test_loaders_client


@app.command()
def run(
    config: str = typer.Option('configs/default.yaml', help='Path to the YAML config file.'),
    device: Optional[str] = typer.Option(None, help="Device override: 'auto', 'cpu' or 'cuda'."),
    seed: Optional[int] = typer.Option(None, help='Override the random seed from the config.'),
    server_rounds: Optional[int] = typer.Option(None, help='Override the number of server rounds.'),
):
    """Run the FedTabDiff federated simulation."""
    cfg = load_config(config)
    exp_params = build_exp_params(cfg, resolve_device(device), seed, server_rounds)

    data_path = cfg.get('data_path', 'data/city_payments_fy2017.csv.zip')

    #################### Load and preprocess dataset ####################
    train, train_cat_torch, train_num_torch, label_torch = preprocess_data(data_path, exp_params)

    ############# Split preprocessed dataset into client partitions #############
    train_loaders_client, test_loaders_client = build_data_loaders(
        train, train_cat_torch, train_num_torch, label_torch, exp_params
    )

    #################### Initialize synthesizer and flower functions ###################
    synthesizer, _ = init_model(exp_params=exp_params)
    init_params = get_parameters(synthesizer)

    client_fn = get_client_fn(
        train_loaders=train_loaders_client,
        test_loaders=test_loaders_client,
        exp_params=exp_params
    )

    # NOTE: the demo evaluates on the full training set (whole-population fidelity).
    # A real setup would hold out a proper test split here.
    test_loader_server = (train, label_torch)
    evaluate_server_fn = get_evaluate_server_fn(
        test_loader=test_loader_server,
        exp_params=exp_params
    )

    # init strategy parameters
    strategy = FedAvg(
        fraction_fit=exp_params['fraction_fit'],
        fraction_evaluate=exp_params['fraction_evaluate'],
        min_fit_clients=exp_params['min_fit_clients'],
        min_evaluate_clients=exp_params['min_evaluate_clients'],
        min_available_clients=exp_params['n_clients'],
        initial_parameters=fl.common.ndarrays_to_parameters(init_params),
        evaluate_fn=evaluate_server_fn,
        # aggregate per-client metrics (real denoising loss / fidelity) into the
        # simulation history; FedAvg drops them otherwise
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=get_eval_config,
        on_evaluate_config_fn=get_eval_config
    )

    # Specify client resources if you need GPU (defaults to 1 CPU and 0 GPU).
    # NOTE: exp_params['device'] is a torch.device object; compare its .type,
    # because torch.device('cuda') == 'cuda' is False.
    client_resources = None
    if exp_params['device'].type == 'cuda':
        client_resources = {"num_gpus": 1, "num_cpus": 4}

    #################### Start simulation ###################
    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=exp_params['n_clients'],
        config=fl.server.ServerConfig(num_rounds=exp_params['server_rounds']),
        strategy=strategy,
        client_resources=client_resources
    )

    # print fidelity scores
    print('Fidelity scores:')
    fidelity_entries = hist.metrics_centralized.get('fidelity', [])
    print(fidelity_entries)

    # plot fidelity scores (skip when no evaluation round ran, e.g. a very
    # short run or eval_rate_server larger than the number of rounds)
    if fidelity_entries:
        sns.set_theme(style="darkgrid")
        plot_df = pd.DataFrame(fidelity_entries, columns=['epoch', 'fidelity'])
        sns.lineplot(data=plot_df, x='epoch', y='fidelity')
    else:
        print('No fidelity scores were recorded; skipping the fidelity plot.')


def cli():
    """Console script entrypoint (fedtabdiff)."""
    app()


if __name__ == '__main__':
    cli()
