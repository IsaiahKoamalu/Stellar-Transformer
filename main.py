import torch
import torch.nn as nn
from transformer import StellarTransformer


def main():
    BATCH_SIZE = 16
    SEQ_LEN = 4000
    NUM_BINS = 256

    model = StellarTransformer(num_bins=NUM_BINS, d_model=128, n_heads=4, num_layers=3)

    # dummy data
    dummy_flux = torch.rand(BATCH_SIZE, SEQ_LEN)

    # wavelengths linearly spaced
    dummy_wavelengths = torch.linspace(4000, 8000, SEQ_LEN).unsqueeze(0).expand(BATCH_SIZE, -1)

    # forward pass
    predictions = model(dummy_flux, dummy_wavelengths)

    print(f"Input Flux Shape: {dummy_flux.shape}")
    print(f"Prediction Shape: {predictions.shape}")


if __name__ == "__main__":
    main()
