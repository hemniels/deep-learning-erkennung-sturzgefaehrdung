import torch
import torch.nn as nn
import math


class LSTMAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout=0.2):
        super().__init__()
        self.num_layers = num_layers
        
        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        self.decoder = nn.LSTM(
            hidden_dim, hidden_dim, num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        _, (hidden, cell) = self.encoder(x)
        seq_len = x.shape[1]
        decoder_input = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1)
        decoder_out, _ = self.decoder(decoder_input, (hidden, cell))
        out = self.layer_norm(decoder_out)
        out = self.dropout(out)
        out = self.fc(out)
        return out


class DecoderOnlyTransformer(nn.Module):
    def __init__(self, input_dim, d_model, n_heads, num_layers, patch_len, dropout=0.1, max_patches=1000):
        super().__init__()
        self.patch_len = patch_len
        
        self.patch_embed = nn.Linear(patch_len * input_dim, d_model) # "Tokenisierung"
        
        self.embed_dropout = nn.Dropout(dropout)
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, 
            batch_first=True, dropout=dropout, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, patch_len * input_dim)

    def forward(self, x):
        B, T, C = x.shape
        num_patches = T // self.patch_len
        x = x[:, :num_patches * self.patch_len, :]
        x = x.reshape(B, num_patches, self.patch_len, C)
        x = x.reshape(B, num_patches, -1)
        
        tokens = self.patch_embed(x)
        
        tokens = self.embed_dropout(tokens)
        
        causal_mask = nn.Transformer.generate_square_subsequent_mask(num_patches).to(x.device)
        
        out = self.transformer(tokens, mask=causal_mask, is_causal=True)
        out = self.norm(out)
        out = self.output_head(out)
        out = out.reshape(B, num_patches, self.patch_len, C)
        out = out.reshape(B, -1, C)
        
        return out