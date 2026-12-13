# FedTabDiff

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

## Method

- **Generative model:** an MLP denoising network with sinusoidal timestep embeddings, learnable
  categorical embeddings, and optional label embeddings for conditional generation.
- **Diffusion process:** linear/quad noise schedule; the model predicts injected Gaussian noise;
  sampling runs the reverse diffusion process over `diffusion_steps`.
- **Federated learning:** clients hold label-partitioned, non-IID data slices and train locally
  (`client_rounds` epochs per round); the server aggregates weights with **FedAvg** over
  `server_rounds` synchronous rounds.
- **Evaluation:** fidelity of generated samples measured per column with
  `TVComplement` (categorical) and `KSComplement` (numerical) from `sdmetrics`,
  using SDV metadata for column-type detection.

## Repository structure

| Module | Description |
|---|---|
| `main.py` | Data preprocessing, non-IID partitioning, federated simulation, fidelity plotting |
| `MLPSynthesizer.py` | Denoising network (timestep, categorical, and label embeddings) |
| `BaseDiffuser.py` | Gaussian diffusion schedule and (forward/reverse) sampling math |
| `fedtabdiff_modules.py` | Model initialization, training loop, sample generation/decoding |
| `FlowerClient.py` | Flower `NumPyClient`: local `fit` and per-client fidelity `evaluate` |
| `FlowerServer.py` | Server-side evaluation over the entire population |
| `utils.py` | Parameter (de)serialization and fidelity collection |
| `data/` | Demo dataset: Philadelphia City Payments FY2017 ([source](https://www.phila.gov/2019-03-29-philadelphias-initial-release-of-city-payments-data)) |

## Installation

Requires Python **3.12**.

```bash
# with uv (recommended; uv.lock pins the tested environment)
uv sync

# or with pip
pip install -r requirements.txt
```

Key dependencies: `torch`, `flwr` (simulation via Ray), `sdv`/`sdmetrics` (fidelity metrics),
`scikit-learn`, `pandas`.

## Usage

```bash
python main.py
```

All hyperparameters (seed, diffusion steps and beta schedule, network layers, number of rounds,
clients, evaluation rates) are defined in the `exp_params` dictionary in `main.py`.
The run prints and plots the centralized fidelity score over training rounds.

## Compatibility

Tested with `sdv==2.2.0`, `sdmetrics==0.33.1`, `flwr==1.46.0`, `torch==2.15.0`
(SDV 2.x `Metadata` API; Flower legacy Ray simulation).

## License

MIT — see `LICENSE`. If you use this code, please cite the paper above.


