import unittest
import torch
from model import MiniPLE, MiniPLEConfig


class BigramTest(unittest.TestCase):
    def test_exact_parameter_count(self):
        with torch.device("meta"):
            model = MiniPLE(MiniPLEConfig(d_ff=3584, bigram_buckets=16384))
            control = MiniPLE(MiniPLEConfig(d_ff=3584))
        self.assertEqual(model.num_parameters(), 160472209)
        self.assertEqual(control.num_parameters(), 158292496)

    def test_causality_chunk_boundary_and_gradients(self):
        cfg = MiniPLEConfig(n_layers=2, attention_pattern="GL", vocab_size=32,
                            max_seq_len=8, d_model=32, d_ff=48, n_heads=2,
                            n_kv_heads=1, head_dim=8, ple_dim=4,
                            bigram_buckets=64, bigram_dim=8, attn_backend="sdpa", loss_backend="chunked")
        model = MiniPLE(cfg)
        x = torch.randint(0, 32, (2, 8))
        emb = model.token_embedding(x)
        full = model._bigram_update(x, emb)
        self.assertEqual(full[:, :1].count_nonzero().item(), 0)
        tail = model._bigram_update(x[:, 4:], emb[:, 4:], x[:, 3:4], torch.full((2,), 4))
        torch.testing.assert_close(full[:, 4:], tail)
        y = x.clone()
        y[:, 4:] = (y[:, 4:] + 1) % 32
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x)["logits"][:, :4], model(y)["logits"][:, :4])
        model.train()
        loss = model(x[:, :-1], targets=x[:, 1:])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.bigram_embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.bigram_proj.weight.grad.abs().sum().item(), 0)
