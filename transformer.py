import torch
import torch.nn as nn
from embedding import StellarEmbedding

class StellarTransformer(nn.Module):
    def __init__(self, num_bins=256, d_model=128, n_heads=8, num_layers=4, num_outputs=3):
        super().__init__()
        
        # The embedding module defined above
        self.embedding = StellarEmbedding(num_bins=num_bins, d_model=d_model)
        
        # Standard Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_model * 4,
            batch_first=True # Crucial: tells PyTorch our shape is (B, L, d_model)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Regression Head (Predicting Teff, log g, [Fe/H])
        self.regression_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_outputs) # Output size = 3
        )

    def forward(self, flux, wavelength):
        # 1. Embed the continuous signals into discrete tokens + wave encodings
        x = self.embedding(flux, wavelength)
        
        # 2. Pass through Transformer blocks
        x = self.transformer(x)
        
        # 3. Extract the [CLS] token (it is the 0th token in the sequence)
        cls_output = x[:, 0, :] 
        
        # 4. Predict stellar parameters
        predictions = self.regression_head(cls_output)
        
        return predictions