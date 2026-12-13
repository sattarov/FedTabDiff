# FedTabDiff
[![CI](https://github.com/sattarov/FedTabDiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sattarov/FedTabDiff/actions/workflows/ci.yml)

**FedTabDiff** is a reference implementation of *Federated Tabular Diffusion*, a framework for generating
high-fidelity synthetic mixed-type tabular data **without centralized access to the original datasets**.
It extends Denoising Diffusion Probabilistic Models (DDPMs) to a federated setting: multiple data
holders collaboratively train a single generative model via synchronous FedAvg aggregation, while raw
data never leaves the client.

## Paper

> Sattarov, T., Schreyer, M., & Borth, D. (2024).
> **FedTabDiff: Federated Learning of Diffusion Probabilistic Models for Synthetic Mixed-Type Tabular Data Generation.**
> arXiv preprint [arXiv:2401.06263](https://arxiv.org/abs/2401.06263) · [DOI: 10.48550/arXiv.2401.06263](https://doi.org/10.48550/arXiv.2401.06263)

```bibtex
@article{sattarov2024fedtabdiff,
  title  {FedTabDiff: Federated Learning of Diffusion Probabilistic Models
          for Synthetic Mixed-Type Tabular Data Generation},
  author {Sattarov, Timur and Schreyer, Marco and Borth, Damian},
  journal{arXiv preprint arXiv:2401.06263},
  year   {2024},
  doi    {10.48550/arXiv.2401.06263}
}
```

A machine-readable citation file (`CITATION.cff`) is included so GitHub renders the
"Cite this repository" button.

## Method

- **Generative model:** an MLP denoising network with sinusoidal timestep embeddings, learnable
  categorical embeddings, and optional label embeddings for conditional generation.
- **Diffusion process:** linear/quad noise schedule; the model predicts injected Gaussian noise;
  sampling runs the reverse diffusion process over `diffusion_steps`.
- **Federated learning:** clients hold label-partitioned, non-IID data slices and train locally
  (`client_rounds` epochs per round); the server aggregates weights with **FedAvg** over
  `server_rounds` synchronous rounds.
- **Evaluation:** the diffusion denoising loss (MSE between injected and predicted noise) plus
  fidelity of generated samples measured per column with `TVComplement` (categorical) and
  `KSComplement` (numerical) from `sdmetrics`, using SDV metadata for column-type detection.
  Per-client metrics are aggregated into the simulation history with sample-weighted
  averaging (`weighted_average`), so Flower's round history carries the real loss and
  fidelity values rather than placeholders.

## Repository structure

| Path | Description |
|---|---|
| `src/fedtabdiff/main.py` | CLI entrypoint: config loading, preprocessing, non-IID partitioning, simulation, fidelity plotting |
| `src/fedtabdiff/MLPSynthesizer.py` | Denoising network (timestep, categorical, and label embeddings) |
| `src/fedtabdiff/BaseDiffuser.py` | Gaussian diffusion schedule and (forward/reverse) sampling math |
| `src/fedtabdiff/fedtabdiff_modules.py` | Model initialization, training loop, sample generation/decoding, denoising loss |
| `src/fedtabdiff/FlowerClient.py` | Flower `NumPyClient`: local `fit` and per-client evaluation (loss + fidelity) |
| `src/fedtabdiff/FlowerServer.py` | Server-side evaluation (loss + fidelity) over the entire population |
| `src/fedtabdiff/utils.py` | Parameter (de)serialization, seed setting, fidelity collection |
| `configs/default.yaml` | All hyperparameters: seed, network/diffusion, rounds, clients, data path, device |
| `main.py` | Thin wrapper: `python main.py --config configs/default.yaml` |
| `tests/` | Round-trip, fidelity and end-to-end smoke tests (pytest) |
| `data/` | Demo dataset: Philadelphia City Payments FY2017 ([source](https://www.phila.gov/2019-03-29-philadelphias-initial-release-of-city-payments-data)) |

## Installation

Requires Python **3.12**.

```bash
# with uv (recommended; uv.lock pins the tested environment)
uv sync

# or with pip (editable install of the src/fedtabdiff package)
pip install -e .
```

`uv.lock` + `pyproject.toml` are the single source of truth for dependencies; there is no
`requirements.txt`. Key dependencies: `torch`, `flwr` (simulation via Ray), `sdv`/`sdmetrics`
(fidelity metrics), `scikit-learn`, `pandas`, `typer`, `pyyaml`.

## Configuration

All hyperparameters live in `configs/default.yaml` (seed, batch size, network layers, diffusion
schedule, number of rounds/clients, evaluation rates, dataset path, device). Edit the YAML or
point the CLI at another config file — no code changes needed. The dataset path accepts plain
`.csv` or zipped `.csv.zip` files.

## Usage

```bash
python main.py --config configs/default.yaml

# or via the installed console script
fedtabdiff --config configs/default.yaml
```

Optional CLI overrides: `--device auto|cpu|cuda`, `--seed N`, `--server-rounds N`.
The run prints and plots the centralized fidelity score over training rounds.

## Reproducibility

Seeds are set globally (NumPy/Torch) and additionally per client inside `client_fn`
(base seed + partition id), so Ray actors get distinct, deterministic RNG streams.
Note that Ray actor scheduling and DataLoader shuffling still make runs only
*approximately* reproducible across machines.

## Testing

```bash
uv sync            # also installs the dev group (pytest)
pytest tests/      # round-trip, fidelity and 2-client/1-round smoke test
```

## Compatibility

Tested with `sdv==2.2.0`, `sdmetrics==0.33.1`, `flwr==1.46.0`, `torch==2.15.0`
(SDV 2.x `Metadata` API; Flower legacy Ray simulation).

## License

MIT — see `LICENSE`. If you use this code, please cite the paper above.