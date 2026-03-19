import os
import numpy as np
import torch as th
from torch import optim
from torch import nn
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal
import pickle as pkl
import tqdm
from ArgumentParser import parse_arguments
from models.LSTM_AAE import Encoder as LSTM_Encoder, Decoder as LSTM_Decoder, SimpleDiscriminator, LSTMDiscriminator, ConvDiscriminator
from models.TCN_AAE import Encoder_TCN, Decoder_TCN, SimpleDiscriminator_TCN, LSTMDiscriminator_TCN, ConvDiscriminator_TCN


####################
# Adversarial training over preprocessed cycles (reads same data/paths as train_cycles_adversarial)
# Training/eval flows mirror train_chunks for WAE models; model IO matches train_cycles_adversarial.
####################


def free_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True


def frozen_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def train_discriminator(optimizer_discriminator, multivariate_normal, epoch, args):
    frozen_params(args.encoder)
    frozen_params(args.decoder)
    free_params(args.discriminator)

    bce = nn.BCELoss(reduction="mean")

    losses = []
    with tqdm.tqdm(args.train_tensors, unit="cycles") as tqdm_epoch:
        for train_tensor in tqdm_epoch:
            tqdm_epoch.set_description(f"Discriminator Epoch {epoch + 1}")
            optimizer_discriminator.zero_grad()
            train_tensor = train_tensor.to(args.device)

            real_latent_space = args.encoder(train_tensor).detach()
            # ensure 3D latent for discriminators expecting sequence
            if len(real_latent_space.shape) == 2:
                real_latent_space = real_latent_space.unsqueeze(1)

            rand_shape = real_latent_space.shape[:2] + (args.EMBEDDING,)
            random_latent_space = multivariate_normal.sample(rand_shape[:-1]).to(args.device)

            d_real = args.discriminator(real_latent_space)
            d_fake = args.discriminator(random_latent_space)

            # Reduce sequence dimension if present and clamp to [eps,1-eps]
            def _prep(out: th.Tensor) -> th.Tensor:
                if out.dim() == 3:
                    out = out.mean(dim=1)
                if out.dim() == 2 and out.size(-1) == 1:
                    out = out.squeeze(-1)
                return th.clamp(out, 1e-7, 1 - 1e-7)

            d_real = _prep(d_real)
            d_fake = _prep(d_fake)

            target_real = th.ones_like(d_real)
            target_fake = th.zeros_like(d_fake)

            loss_real = bce(d_real, target_real)
            loss_fake = bce(d_fake, target_fake)
            loss = (loss_real + loss_fake) * 0.5
            loss.backward()

            nn.utils.clip_grad_norm_(args.discriminator.parameters(), 1)
            optimizer_discriminator.step()
            losses.append(loss.item())

    return losses


def train_reconstruction(optimizer_encoder, optimizer_decoder, epoch, args):
    free_params(args.encoder)
    free_params(args.decoder)
    frozen_params(args.discriminator)

    bce = nn.BCELoss(reduction="mean")

    losses = []
    with tqdm.tqdm(args.train_tensors, unit="cycles") as tqdm_epoch:
        for i, train_tensor in enumerate(tqdm_epoch):
            tqdm_epoch.set_description(f"Encoder/Decoder Epoch {epoch + 1}")
            optimizer_encoder.zero_grad()
            optimizer_decoder.zero_grad()
            train_tensor = train_tensor.to(args.device)

            real_latent_space = args.encoder(train_tensor)
            # If encoder returns a single latent vector (2D), repeat across time to match input sequence length.
            # If it already returns a sequence (3D), keep as-is.
            if real_latent_space.dim() == 2:
                real_latent_space = real_latent_space.unsqueeze(1)
                real_latent_space = real_latent_space.repeat(1, train_tensor.shape[1], 1).to(args.device)

            reconstructed_input = args.decoder(real_latent_space)
            d_fake = args.discriminator(real_latent_space)
            if d_fake.dim() == 3:
                d_fake = d_fake.mean(dim=1)
            if d_fake.dim() == 2 and d_fake.size(-1) == 1:
                d_fake = d_fake.squeeze(-1)
            d_fake = th.clamp(d_fake, 1e-7, 1 - 1e-7)

            # MSE over full tensor (reconstruction)
            reconstruction_loss = F.mse_loss(reconstructed_input, train_tensor, reduction="mean")
            # Adversarial term: make encoder latents look like prior (label=1)
            adv_loss = bce(d_fake, th.ones_like(d_fake))

            loss = reconstruction_loss + args.WAE_regularization_term * adv_loss
            loss.backward()

            nn.utils.clip_grad_norm_(args.encoder.parameters(), 1)
            nn.utils.clip_grad_norm_(args.decoder.parameters(), 1)

            optimizer_encoder.step()
            optimizer_decoder.step()
            losses.append(loss.item())

    return losses


def train_model(epochs, args):
    optimizer_discriminator = optim.Adam(args.discriminator.parameters(), lr=args.disc_lr)
    optimizer_encoder = optim.Adam(args.encoder.parameters(), lr=args.LR)
    optimizer_decoder = optim.Adam(args.decoder.parameters(), lr=args.LR)

    loss_over_time = {"discriminator": [], "encoder/decoder": []}
    multivariate_normal = MultivariateNormal(th.zeros(args.EMBEDDING), th.eye(args.EMBEDDING))

    for epoch in range(epochs):
        discriminator_losses = train_discriminator(optimizer_discriminator, multivariate_normal, epoch, args)
        encoder_decoder_losses = train_reconstruction(optimizer_encoder, optimizer_decoder, epoch, args)

        loss_over_time['discriminator'].append(np.mean(discriminator_losses))
        loss_over_time['encoder/decoder'].append(np.mean(encoder_decoder_losses))
        print(f"Epoch {epoch + 1}: discriminator loss {np.mean(discriminator_losses)} encoder/decoder loss {np.mean(encoder_decoder_losses)}")

    return loss_over_time


def predict(args, tensors, tqdm_desc):
    reconstruction_errors = []
    critic_scores = []
    with th.no_grad():
        args.encoder.eval()
        args.decoder.eval()
        args.discriminator.eval()
        with tqdm.tqdm(tensors, unit="cycles") as tqdm_epoch:
            for tensor in tqdm_epoch:
                tqdm_epoch.set_description(tqdm_desc)
                tensor = tensor.to(args.device)
                latent_space = args.encoder(tensor)

                # If encoder returns a single latent vector (2D), repeat across time for the decoder.
                if latent_space.dim() == 2:
                    latent_for_dec = latent_space.unsqueeze(1).repeat(1, tensor.shape[1], 1).to(args.device)
                else:
                    latent_for_dec = latent_space

                reconstruction = args.decoder(latent_for_dec)
                reconstruction_errors.append(F.mse_loss(reconstruction, tensor).item())

                # Ensure discriminator sees sequence (make time dim if needed)
                if latent_space.dim() == 2:
                    latent_space = latent_space.unsqueeze(1)
                critic_score = th.mean(args.discriminator(latent_space))
                critic_scores.append(critic_score.item())

    return reconstruction_errors, critic_scores


def offline_train(args):
    print("Starting offline training")
    print(f"Offline training: loading data from {args.train_data_path} Fold {args.fold}")
    with open(args.train_data_path, "rb") as tensor_pkl:
        train_tensors_np = pkl.load(tensor_pkl)
        args.train_tensors = [th.tensor(tnp, dtype=th.float32).to(args.device) for tnp in train_tensors_np]

    loss_over_time = train_model(args.EPOCHS, args)

    with open(args.results_string("offline"), "wb") as loss_file:
        pkl.dump(loss_over_time, loss_file)

    th.save(args.decoder.state_dict(), args.model_saving_string("WAE_decoder"))
    th.save(args.encoder.state_dict(), args.model_saving_string("WAE_encoder"))
    th.save(args.discriminator.state_dict(), args.model_saving_string("WAE_discriminator"))

    return


def calculate_train_losses(args):
    with open(args.train_data_path, "rb") as tensor_pkl:
        train_tensors_np = pkl.load(tensor_pkl)
        tensors = [th.tensor(tnp, dtype=th.float32).to(args.device) for tnp in train_tensors_np]
    reconstruction_error, critic_scores = predict(args, tensors, "Calculating training error distribution")
    args.train_reconstruction_errors = reconstruction_error
    args.train_critic_scores = critic_scores
    return


def calculate_test_losses(args):
    with open(args.test_data_path, "rb") as tensor_pkl:
        test_tensors_np = pkl.load(tensor_pkl)
        tensors = [th.tensor(tnp, dtype=th.float32).to(args.device) for tnp in test_tensors_np]

    reconstruction_errors, critic_scores = predict(args, tensors, "Testing on new data")
    results = {"test": {"reconstruction": reconstruction_errors, "critic": critic_scores},
               "train": {"reconstruction": args.train_reconstruction_errors, "critic": args.train_critic_scores}}

    with open(args.results_string("complete"), "wb") as loss_file:
        pkl.dump(results, loss_file)

    return


def _infer_window_size(train_path: str) -> int:
    try:
        with open(train_path, "rb") as f:
            data = pkl.load(f)
        if isinstance(data, list) and len(data) > 0:
            return int(data[0].shape[1])
    except Exception:
        pass
    return 1800  # fallback like train_chunks


def load_parameters(arguments):
    FEATS_TO_NUMBER = {"analog_feats": 8, "digital_feats": 8, "all_feats": 313}

    arguments.device = th.device('cuda' if th.cuda.is_available() else 'cpu')

    arguments.FEATS = f"{arguments.FEATS}_feats"
    arguments.NUMBER_FEATURES = FEATS_TO_NUMBER[arguments.FEATS]

    arguments.results_folder = "results/"
    arguments.data_folder = "Data/preprocessed_mimii/"

    arguments.train_data_path = os.path.join(arguments.data_folder, f"{arguments.machine_type}_{arguments.machine_id}_train_cycles.pkl")
    arguments.test_data_path = os.path.join(arguments.data_folder, f"{arguments.machine_type}_{arguments.machine_id}_test_cycles.pkl")

    if not os.path.exists(arguments.train_data_path):
        print(f"Warning: {arguments.train_data_path} not found")
    if not os.path.exists(arguments.test_data_path):
        print(f"Warning: {arguments.test_data_path} not found")

    arguments.model_string = lambda model: f"{model}_{arguments.MODEL_NAME}_{arguments.FEATS}_{arguments.EMBEDDING}_{arguments.LSTM_LAYERS}_{arguments.WAE_regularization_term}"
    print(f"Starting execution of model: {arguments.model_string('WAE')}")

    # K-FOLD naming compatibility
    arguments.results_string = lambda loop_no: f"{arguments.results_folder}{arguments.machine_type}_{arguments.machine_id}_Fold{arguments.fold}.pkl"
    arguments.model_saving_string = lambda model: f"{arguments.results_folder}final_offline_{arguments.model_string(model)}_{arguments.machine_type}_{arguments.machine_id}_Fold{arguments.fold}_{arguments.EPOCHS}_{arguments.LR}_{arguments.disc_lr}.pt"

    # Build encoder/decoder according to requested backbone
    encoders = dict(LSTM=LSTM_Encoder, TCN=Encoder_TCN)
    decoders = dict(LSTM=LSTM_Decoder, TCN=Decoder_TCN)

    arguments.encoder = encoders[arguments.ENCODER_NAME](arguments.NUMBER_FEATURES,
                                                         arguments.EMBEDDING,
                                                         arguments.DROPOUT,
                                                         arguments.LSTM_LAYERS,
                                                         hidden_dim=arguments.tcn_hidden,
                                                         kernel_size=arguments.tcn_kernel).to(arguments.device)

    arguments.decoder = decoders[arguments.DECODER_NAME](arguments.EMBEDDING,
                                                         arguments.NUMBER_FEATURES,
                                                         arguments.DROPOUT,
                                                         arguments.LSTM_LAYERS,
                                                         hidden_dim=arguments.tcn_hidden,
                                                         kernel_size=arguments.tcn_kernel).to(arguments.device)

    # Discriminators mapping across LSTM/TCN variants
    disc_models = dict(
        SimpleDiscriminator=SimpleDiscriminator,
        LSTMDiscriminator=LSTMDiscriminator,
        ConvDiscriminator=ConvDiscriminator,
        SimpleDiscriminator_TCN=SimpleDiscriminator_TCN,
        LSTMDiscriminator_TCN=LSTMDiscriminator_TCN,
        ConvDiscriminator_TCN=ConvDiscriminator_TCN,
    )
    window_size = _infer_window_size(arguments.train_data_path)
    arguments.discriminator = disc_models[arguments.MODEL_NAME](
        arguments.EMBEDDING,
        arguments.DROPOUT,
        n_layers=arguments.disc_layers,
        disc_hidden=arguments.disc_hidden,
        kernel_size=arguments.tcn_kernel,
        window_size=window_size,
    ).to(arguments.device)

    return arguments


def main(arguments):
    if all([os.path.exists(arguments.model_saving_string(model)) for model in ["WAE_encoder", "WAE_decoder", "WAE_discriminator"]]) and not arguments.force_training:
        arguments.decoder.load_state_dict(th.load(arguments.model_saving_string("WAE_decoder")))
        arguments.encoder.load_state_dict(th.load(arguments.model_saving_string("WAE_encoder")))
        arguments.discriminator.load_state_dict(th.load(arguments.model_saving_string("WAE_discriminator")))
    else:
        offline_train(arguments)

    calculate_train_losses(arguments)
    calculate_test_losses(arguments)


if __name__ == "__main__":
    argument_dict = parse_arguments()
    argument_dict = load_parameters(argument_dict)
    main(argument_dict)
