import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from seg_awmamba import DFCNOutput, ObjectiveWeights, SegAwMamba, training_step
from seg_awmamba import losses


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Conv3d(1, 1, 1)
        self.centers = nn.Conv3d(1, 2, 1)

    def forward(self, mask):
        return DFCNOutput(self.output(mask), self.centers(mask).softmax(dim=1))


class ObjectiveTests(unittest.TestCase):
    def test_tml_uses_peer_cutoff_and_full_patch(self):
        logits = torch.tensor([0., 2., -2.], requires_grad=True)
        target = torch.tensor([0.3, 0.8, 0.9], requires_grad=True)
        response = torch.tensor([0.1, 0.2, 0.9], requires_grad=True)
        value = losses.l_m(logits, target, response)
        expected = F.binary_cross_entropy_with_logits(logits[-1], target[-1]) / 3
        torch.testing.assert_close(value, expected)
        value.backward()
        self.assertTrue(torch.equal(logits.grad[:2], torch.zeros(2)))
        self.assertIsNone(target.grad)
        self.assertIsNone(response.grad)
        self.assertEqual(losses.l_m(logits, target, response, t_m=1).item(), 0.)

    def test_critic_terms(self):
        logits = torch.zeros(2, 1, 2, 2, 2)
        one_term = 8 * math.log(2)
        self.assertAlmostEqual(losses.l_adv_g(logits).item(), one_term, places=5)
        self.assertAlmostEqual(losses.l_adv_sup(logits, logits).item(), 2 * one_term, places=5)
        self.assertAlmostEqual(losses.l_adv_unsup(logits).item(), one_term, places=5)
        memberships = torch.full((2, 2, 2, 2, 2), 0.5)
        self.assertAlmostEqual(losses.l_fuzzy_c(memberships).item(), math.log(2), places=5)

    def test_training_updates_and_inference(self):
        torch.manual_seed(9)
        model = SegAwMamba(nn.Conv3d(1, 1, 1), nn.Conv3d(1, 1, 1))
        critics = nn.ModuleList([Critic(), Critic()])
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        copt = torch.optim.SGD(critics.parameters(), lr=.001)
        parameters = [model.mambaseg.weight, model.vnet.weight]
        for c in critics:
            parameters.extend([c.output.weight, c.centers.weight])
        old = [p.detach().clone() for p in parameters]
        a, b = torch.randn(2, 1, 3, 3, 3), torch.randn(1, 1, 3, 3, 3)
        result = training_step(model, critics, opt, copt, a, a > 0, b, ObjectiveWeights(lambda_f=.1))
        self.assertTrue(all(not torch.equal(before, after) for before, after in zip(old, parameters)))
        self.assertTrue(all(math.isfinite(r["l_seg"]) and math.isfinite(r["l_c"]) for r in result))
        model.eval()
        with torch.no_grad():
            expected = (model.mambaseg(b).sigmoid() + model.vnet(b).sigmoid()) / 2
            torch.testing.assert_close(model(b), expected)


if __name__ == "__main__":
    unittest.main()
