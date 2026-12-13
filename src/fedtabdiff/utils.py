import numpy as np
from collections import OrderedDict
from typing import Dict, List, Tuple
import torch
from flwr.common.logger import log
from logging import WARNING, DEBUG
from sdmetrics.single_column import KSComplement, TVComplement

# KSComplement becomes unreliable on very small samples and can return NaN.
MIN_KS_SAMPLES = 30


def get_parameters(net) -> List[np.ndarray]:
    """ Get the parameters of a model.

    Args:
        net (torch model): torch model

    Returns:
        List[np.ndarray]: extracted model parameters
    """
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_parameters(net, parameters: List[np.ndarray]):
    """ Set the parameters of a model.

    Args:
        net (torch model): torch model
        parameters (List[np.ndarray]): model parameters
    """
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def set_seeds(seed: int, offset: int = 0) -> None:
    """Set NumPy/Torch RNG seeds deterministically.

    Args:
        seed (int): base random seed
        offset (int, optional): per-client offset so partitions get distinct RNG streams
    """
    np.random.seed(seed + offset)
    torch.manual_seed(seed + offset)
    torch.cuda.manual_seed_all(seed + offset)


def collect_fidelity(real_data, synthetic_data, metadata):
    """ Collect column fidelity scores.
        TVComplement used for categorical columns (https://docs.sdv.dev/sdmetrics/metrics/metrics-glossary/tvcomplement)
        KSComplement used for numerical columns (https://docs.sdv.dev/sdmetrics/metrics/metrics-glossary/kscomplement)

    Args:
        real_data (pd.DataFrame): original data
        synthetic_data (pd.DataFrame): synthetic data
        metadata (sdv object): sdv metadata

    Raises:
        ValueError: for column sdtypes other than 'categorical' or 'numerical'
            (e.g. SDV 2.x detected 'datetime' or 'text' columns)

    Returns:
        dict: column fidelity scores
    """
    fidelity = {}

    # SDV >= 2.0: metadata is a multi-table object; iterate columns of each detected table
    for table_meta in metadata.tables.values():
        for col_name, col_meta in table_meta.columns.items():
            # skip columns not present in both frames (e.g. the label column, which
            # is not part of the decoded generated dataframe)
            if col_name not in real_data.columns or col_name not in synthetic_data.columns:
                log(DEBUG, f"Column '{col_name}' missing in real or synthetic data; skipping.")
                continue
            sdtype = col_meta['sdtype']
            if sdtype == 'categorical':
                score = TVComplement.compute(real_data=real_data[col_name], synthetic_data=synthetic_data[col_name])
            elif sdtype == 'numerical':
                n_samples = len(real_data[col_name])
                if n_samples < MIN_KS_SAMPLES:
                    log(WARNING, f"Column '{col_name}' has only {n_samples} real samples; "
                                 "KSComplement fidelity may be unreliable on small partitions.")
                score = KSComplement.compute(real_data=real_data[col_name], synthetic_data=synthetic_data[col_name])
            else:
                raise ValueError(
                    f"Undefined column type '{sdtype}' for column '{col_name}'. "
                    "Only 'categorical' and 'numerical' sdtypes are supported."
                )

            # guard against NaN fidelity scores (e.g. KSComplement on tiny partitions)
            if np.isnan(score):
                log(WARNING, f"Fidelity for column '{col_name}' is NaN; excluding it from the mean score.")
                continue

            fidelity[col_name] = score

    if not fidelity:
        log(WARNING, "No valid fidelity scores were collected; returning NaN fidelity.")
        return {'fidelity': float('nan')}

    fidelity_score = {'fidelity': float(np.mean(list(fidelity.values())))}

    return fidelity_score

def weighted_average(metrics: List[Tuple[int, Dict[str, float]]]) -> Dict[str, float]:
    """Sample-weighted aggregation of per-client metric dicts.

    Used as Flower's ``fit_metrics_aggregation_fn`` / ``evaluate_metrics_aggregation_fn``
    so that per-client metrics (e.g. the real denoising loss or fidelity scores) reach
    the simulation history instead of being silently dropped by FedAvg.

    Args:
        metrics (list): list of (num_examples, metrics dict) tuples

    Returns:
        dict: sample-weighted average per metric key
    """
    totals: Dict[str, float] = {}
    weights: Dict[str, int] = {}
    for num_examples, client_metrics in metrics:
        for key, value in client_metrics.items():
            totals[key] = totals.get(key, 0.0) + num_examples * value
            weights[key] = weights.get(key, 0) + num_examples
    if not totals:
        return {}
    return {key: totals[key] / weights[key] for key in totals}