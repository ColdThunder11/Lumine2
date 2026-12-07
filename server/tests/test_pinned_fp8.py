"""Small GPU parity and replay checks for compressed FP8 embedding gathers."""
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PinnedFP8Tests(unittest.TestCase):
    def setUp(self):
        from sash.kernels.pinned_fp8 import embed_lookup_fp8
        self.lookup = embed_lookup_fp8
        self.q = torch.linspace(-4, 4, 32 * 144).reshape(32, 144).to(torch.float8_e4m3fn).view(torch.uint8)
        self.scale = torch.linspace(.01, .1, 32)
        self.ids = torch.tensor([[0, 3, 31, 3]], device="cuda", dtype=torch.long)

    def expected(self):
        ids = self.ids.cpu()
        return (self.q.view(torch.float8_e4m3fn).float()[ids] * self.scale[ids, None]).bfloat16().cuda()

    def test_cuda_row_lookup(self):
        out = self.lookup(self.ids, self.q.cuda(), self.scale.cuda())
        torch.testing.assert_close(out, self.expected(), rtol=0, atol=0)

    def test_pinned_lookup_graph_replays_changed_ids(self):
        from sash.kernels.pinned_fp8 import PinnedFP8Embedding
        embed = PinnedFP8Embedding(self.q, self.scale)
        for _ in range(3):
            self.lookup(self.ids, embed)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.lookup(self.ids, embed)
        self.ids.copy_(torch.tensor([[9, 4, 0, 23]], device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, self.expected(), rtol=0, atol=0)
        self.assertFalse(embed.q_host.is_cuda)
        self.assertTrue(embed.q_host.is_pinned())


if __name__ == "__main__":
    unittest.main()
