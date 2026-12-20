import unittest
import torch
from src.models import LSTMAutoEncoder, DecoderOnlyTransformer

class TestLTMMModels(unittest.TestCase):
    def setUp(self):
        self.batch_size = 4
        self.seq_len = 128
        self.input_dim = 6
        # Dummy Input Tensor
        self.x = torch.randn(self.batch_size, self.seq_len, self.input_dim)

    def test_lstm_output_shape(self):
        """Testet, ob das LSTM die korrekte Output-Shape zurückgibt."""
        model = LSTMAutoEncoder(input_dim=self.input_dim, hidden_dim=64, num_layers=2)
        out = model(self.x)
        # Erwartet: (Batch, Seq_Len, Input_Dim)
        self.assertEqual(out.shape, (self.batch_size, self.seq_len, self.input_dim))

    def test_transformer_output_shape_perfect_division(self):
        """Testet Transformer Output bei perfekter Teilbarkeit (128 / 16 = 8 Patches)."""
        model = DecoderOnlyTransformer(input_dim=self.input_dim, d_model=64, n_heads=4, num_layers=2, patch_len=16)
        out = model(self.x)
        # Erwartet: (Batch, 128, Input_Dim)
        self.assertEqual(out.shape, (self.batch_size, self.seq_len, self.input_dim))

    def test_transformer_output_shape_imperfect_division(self):
        """Testet Transformer Output bei unperfekter Teilbarkeit (Forecasting: Seq Len 127)."""
        x_forecast = self.x[:, :-1, :] # Shape: (4, 127, 6)
        model = DecoderOnlyTransformer(input_dim=self.input_dim, d_model=64, n_heads=4, num_layers=2, patch_len=16)
        out = model(x_forecast)
        # 127 // 16 = 7 Patches -> 7 * 16 = 112 Zeitschritte Output
        self.assertEqual(out.shape, (self.batch_size, 112, self.input_dim))

if __name__ == '__main__':
    unittest.main()