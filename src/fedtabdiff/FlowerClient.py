import flwr as fl
from .utils import get_parameters, set_parameters, collect_fidelity, set_seeds
from .fedtabdiff_modules import (
    init_model, train_model, generate_samples, decode_samples, compute_denoising_loss
)
from sdv.metadata import Metadata
from logging import INFO, DEBUG
from flwr.common.logger import log


class FlowerClient(fl.client.NumPyClient):

    def __init__(self, cid, train_loader, test_loader, exp_params) -> None:
        super().__init__()

        """Initializes the client.

        Args:
            cid (int): Client ID.
            train_loader (torch.utils.data.DataLoader): train data loader
            test_loader (tuple): (raw dataframe, label tensor) evaluation set
            exp_params (dict): experiment parameters
        """
        self.cid = cid
        self.device = exp_params['device']
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.exp_params = exp_params
        self.train_epochs_fn = train_model
        self.synthesizer, self.diffuser = init_model(exp_params=exp_params)

    def get_parameters(self, config):
        """ Get the current model parameters from the server.

        Args:
            config (dict): Configuration dictionary.

        Returns:
            List[np.ndarray]: Model parameters.
        """
        # print(f"[Client {self.cid}] get_parameters")
        log(DEBUG, f"[Client {self.cid}] get_parameters")
        return get_parameters(self.synthesizer)

    def fit(self, parameters, config):
        """Train the model on the locally held training set.

        Args:
            parameters (dict): Client model parameters.
            config (dict): Configuration dictionary.

        Returns:
            List[np.ndarray]: Updated model parameters.
            int: Number of samples used for training.
            dict: Dictionary containing training loss.
        """
        server_round = config['server_round']
        n_samples = len(self.train_loader.dataset)
        log(INFO, f"[Client {self.cid}] fit, server round: {server_round}, n_samples: {n_samples}")
        set_parameters(self.synthesizer, parameters)
        loss = self.train_epochs_fn(
            synthesizer=self.synthesizer,
            diffuser=self.diffuser,
            train_loader=self.train_loader,
            exp_params=self.exp_params
        )

        return get_parameters(self.synthesizer), n_samples, {'loss': loss}

    def evaluate(self, parameters, config):
        """Evaluate the model on the locally held test set.

        Args:
            parameters (List[np.ndarray]): Client model parameters.
            config (dict): Configuration dictionary.

        Returns:
            float: Diffusion denoising loss on the evaluation set.
            int: Number of samples in the evaluation set.
            dict: Dictionary containing the fidelity evaluation result.
        """
        # get server round
        server_round = config['server_round']
        # get evaluation set and label
        test_set, test_label = self.test_loader
        # get number of samples
        n_samples = len(test_set)
        # initialize fidelity score
        fidelity_score = {}

        # initialize model with the latest parameters
        set_parameters(self.synthesizer, parameters)

        # compute the actual diffusion denoising loss (MSE between the injected
        # noise and the model's noise prediction) instead of a hard-coded 0.0
        loss = compute_denoising_loss(
            synthesizer=self.synthesizer,
            diffuser=self.diffuser,
            raw_data=test_set,
            labels=test_label,
            exp_params=self.exp_params
        )

        # evaluate fidelity every eval_rate_client rounds
        if (server_round % self.exp_params['eval_rate_client'] == 0) and (server_round > 0):
            log(INFO, f"[Client {self.cid}] evaluate, server round: {server_round}, n_samples: {n_samples}")

            # generate new samples
            generated_samples = generate_samples(
                synthesizer=self.synthesizer,
                diffuser=self.diffuser,
                encoded_dim=self.exp_params['encoded_dim'],
                last_diff_step=self.exp_params['diffusion_steps'],
                label=test_label
            )
            # decode generated samples, i.e. numeric upscaling + categorical inverse encoding
            generated_samples_df = decode_samples(
                samples=generated_samples,
                cat_dim=self.exp_params['cat_dim'],
                n_cat_emb=self.exp_params['n_cat_emb'],
                num_attrs=self.exp_params['num_attrs'],
                cat_attrs=self.exp_params['cat_attrs'],
                num_scaler=self.exp_params['num_scaler'],
                vocab_per_attr=self.exp_params['vocab_per_attr'],
                label_encoder=self.exp_params['label_encoder'],
                embeddings=self.synthesizer.get_embeddings()
            )

            # initialize sdv metadata (SDV >= 2.0 API)
            metadata = Metadata.detect_from_dataframes({'data': test_set})

            # evaluate metrics, fidelity
            fidelity_score = collect_fidelity(
                real_data=test_set,
                synthetic_data=generated_samples_df,
                metadata=metadata)

        log(INFO, f"[Client {self.cid}] loss: {loss}, fidelity {fidelity_score.get('fidelity')}")
        return loss, n_samples, fidelity_score


def get_client_fn(train_loaders, test_loaders, exp_params):
    """Return a function to construct a client.
    The VirtualClientEngine will execute this function whenever a client is sampled by
    the strategy to participate.

    Args:
        train_loaders (torch.utils.data.DataLoader): train data loaders
        test_loaders (list): evaluation sets
        exp_params (dict): experiment parameters
    Returns:
        function to construct a client
    """
    def client_fn(context: fl.common.Context) -> fl.client.Client:
        cid = context.node_config["partition-id"]
        log(INFO, f"Client {cid} is created.")
        # pin RNG seeds per client (base seed + partition id) so Ray actors are reproducible
        set_seeds(int(exp_params['seed']), offset=int(cid))
        train_loader = train_loaders[int(cid)]
        test_loader = test_loaders[int(cid)]
        return FlowerClient(cid, train_loader, test_loader, exp_params).to_client()

    return client_fn


def get_eval_config(server_round: int):
    """Return training configuration dict for each round."""
    return {"server_round": server_round}