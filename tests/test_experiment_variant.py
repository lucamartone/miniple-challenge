import unittest
import torch
from model import MiniPLE, MiniPLEConfig


class ExperimentTest(unittest.TestCase):
    def test_exact_parameter_count(self):
        cfg = MiniPLEConfig()
        cfg.d_ff, cfg.d_ff_per_layer = 3584, [3072] * 6 + [3584] * 6 + [4096] * 6
        with torch.device("meta"):
            model = MiniPLE(cfg)
        self.assertEqual(model.num_parameters(), 158292496)

    def test_default_checkpoint_compatible(self):
        from dataclasses import asdict
        cfg = MiniPLEConfig.from_checkpoint(asdict(MiniPLEConfig()))
        self.assertEqual(cfg.d_ff, 3072)
        with torch.device("meta"):
            model = MiniPLE(cfg)
        self.assertEqual(model.num_parameters(), 146496016)

    def test_layer_shapes_and_gradients(self):
        cfg = MiniPLEConfig(n_layers=3, attention_pattern="GLG", vocab_size=32,
                            max_seq_len=8, d_model=32, d_ff=48, n_heads=2,
                            n_kv_heads=1, head_dim=8, ple_dim=4,
                            d_ff_per_layer=[32, 48, 64], attn_backend="sdpa", loss_backend="chunked")
        model = MiniPLE(cfg)
        self.assertEqual([b.mlp.fc1.out_features for b in model.blocks], [32, 48, 64])
        x = torch.randint(0, 32, (2, 8))
        loss = model(x, targets=x)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(b.mlp.fc2.weight.grad is not None for b in model.blocks))

