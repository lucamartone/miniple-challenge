import unittest
import torch
from model import MiniPLE, MiniPLEConfig


class ExperimentTest(unittest.TestCase):
    def test_exact_parameter_count(self):
        cfg = MiniPLEConfig()
        cfg.n_layers, cfg.d_ff, cfg.attention_pattern = 19, 3264, "GGLLLGLLLGLLLGLLLLG"
        with torch.device("meta"):
            model = MiniPLE(cfg)
        self.assertEqual(model.num_parameters(), 158138968)

    def test_default_checkpoint_compatible(self):
        from dataclasses import asdict
        cfg = MiniPLEConfig.from_checkpoint(asdict(MiniPLEConfig()))
        self.assertEqual(cfg.d_ff, 3072)
        with torch.device("meta"):
            model = MiniPLE(cfg)
        self.assertEqual(model.num_parameters(), 146496016)

    def test_depth_and_width(self):
        cfg = MiniPLEConfig(n_layers=3, attention_pattern="GLG", vocab_size=32,
                            max_seq_len=8, d_model=32, d_ff=48, n_heads=2,
                            n_kv_heads=1, head_dim=8, ple_dim=4,
                            attn_backend="sdpa", loss_backend="chunked")
        model = MiniPLE(cfg)
        x = torch.randint(0, 32, (2, 8))
        loss = model(x, targets=x)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(model.blocks), 3)

