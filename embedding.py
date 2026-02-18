import torch 
import torch.nn as nn

class StellarEmbedding(nn.Module):
    def __init__(self, num_bins=256, d_model=128):
        super().__init__()
        self.num_bins = num_bins
        self.d_model = d_model

        # flux embedding 
        self.flux_embed = nn.Embedding(num_embeddings=num_bins, embedding_dim=d_model)

        # wavelength encoding
        # linear layer projects continuous wavelength
        self.wave_embed = nn.Linear(in_features=1, out_features=d_model)

        # tokens
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))


    def quantize_flux(self, flux):
        """
        Conversion of continuous flux into discreet bins.
        
        :param self:
        :param flux: 
        """

        # convert to integer
        quantized = (flux * self.num_bins).long()

        # clamping to prevent out of bounds index errors
        quantized = torch.clamp(quantized, min=0, max=self.num_bins -1)
        return quantized


    def forward(self, flux, wavelength):
        """
        Inputs:
            flux: Tensor of shape (Batch, Seq_Len)
            wavelength: Tensor of shape (Batch, Seq_Len)
        Returns:
            Tensor of shape (Batch, Seq_Len + 1, d_model)
        """
        batch_size = flux.size(0)

        # quantize and embedding flux
        flux_indices = self.quantize_flux(flux)
        embedded_flux = self.flux_embed(flux_indices)

        # encoding the wavelengths
        wave_features = wavelength.unsqueeze(-1)
        embedded_wave = self.wave_embed(wave_features)

        # final token representation
        sequence_embeddings = embedded_flux + embedded_wave

        # prepending CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        # concatenating CLS token to beginning of sequence
        final_embeddings = torch.cat((cls_tokens, sequence_embeddings), dim=1)
        
        return final_embeddings