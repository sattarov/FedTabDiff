from typing import Dict, Optional, Tuple
from .utils import set_parameters, collect_fidelity
from .fedtabdiff_modules import init_model, generate_samples, decode_samples, compute_denoising_loss
import flwr as fl
from sdv.metadata import Metadata
from logging import INFO
from flwr.common.logger import log


def get_evaluate_server_fn(test_loader, exp_params):
    """The evaluate function for the server. It will be executed by Flower after every round.

    Args:
        test_loader (tuple): (raw dataframe, label tensor) evaluation set
        exp_params (dict): experiment parameters

    Returns:
        function: evaluate function returning (loss, metrics) or (None, {}) on skipped rounds
    """
    def evaluate_server(
            server_round: int,
            parameters: fl.common.NDArrays,
            config: Dict[str, fl.common.Scalar],
    ) -> Tuple[Optional[float], Dict[str, float]]:
        """Evaluate the centralized model (server) on the evaluation set.

        Args:
            server_round (int): server iteration round
            parameters (fl.common.NDArrays): model parameters
            config (Dict[str, fl.common.Scalar]): configuration dictionary

        Returns:
            tuple: (diffusion denoising loss, dict with the server-side fidelity score).
                On rounds without evaluation, (None, {}) is returned.
        """
        fidelity_score = {}
        loss = None
        # evaluate server every eval_rate_server rounds
        if (server_round % exp_params['eval_rate_server'] == 0) and (server_round > 0):

            # initialize model
            synthesizer, diffuser = init_model(exp_params=exp_params)
            synthesizer = synthesizer.to(exp_params['device'])

            # Update model with the latest parameters
            log(INFO, f"[Server evaluation, server round: {server_round}]")
            set_parameters(synthesizer, parameters)

            # get test set and label
            test_set, test_label = test_loader

            # compute the actual diffusion denoising loss on the evaluation set
            loss = compute_denoising_loss(
                synthesizer=synthesizer,
                diffuser=diffuser,
                raw_data=test_set,
                labels=test_label,
                exp_params=exp_params
            )

            # generate new samples
            generated_samples = generate_samples(
                synthesizer=synthesizer,
                diffuser=diffuser,
                encoded_dim=exp_params['encoded_dim'],
                last_diff_step=exp_params['diffusion_steps'],
                label=test_label
            )
            # decode generated samples, i.e. numeric upscaling + categorical inverse encoding
            generated_samples_df = decode_samples(
                samples=generated_samples,
                cat_dim=exp_params['cat_dim'],
                n_cat_emb=exp_params['n_cat_emb'],
                num_attrs=exp_params['num_attrs'],
                cat_attrs=exp_params['cat_attrs'],
                num_scaler=exp_params['num_scaler'],
                vocab_per_attr=exp_params['vocab_per_attr'],
                label_encoder=exp_params['label_encoder'],
                embeddings=synthesizer.get_embeddings()
            )

            # initialize sdv metadata (SDV >= 2.0 API)
            metadata = Metadata.detect_from_dataframes({'data': test_set})

            # collect fidelity score
            fidelity_score = collect_fidelity(
                real_data=test_set,
                synthetic_data=generated_samples_df,
                metadata=metadata)

            log(INFO, f"Server-side loss {loss}, fidelity {fidelity_score.get('fidelity')}")

        return loss, fidelity_score

    return evaluate_server