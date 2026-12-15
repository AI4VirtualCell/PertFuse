"""Numerical regression tests for Methods 4.3 and Supplementary Note S14."""
import unittest

import torch

from gears.scmodel import MemoryEfficientMultiheadAttention
from gears.scutils import direction_loss, loss_fct, loss_fct_with_tracking


class AttentionTest(unittest.TestCase):
    def test_dense_reference_including_gradients_and_padding(self):
        torch.manual_seed(3)
        module = MemoryEfficientMultiheadAttention(8, 2, chunk_size=3).double()
        q, k, v = inputs = tuple(torch.randn(n, 2, 8, dtype=torch.float64, requires_grad=True)
                                 for n in (7, 9, 9))
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[0, -1] = True
        actual, _ = module(q, k, v, key_padding_mask=mask)

        def heads(x):
            return x.transpose(0, 1).reshape(2, -1, 2, 4).transpose(1, 2)

        logits = heads(module.q_proj(q)) @ heads(module.k_proj(k)).transpose(-2, -1) / 2
        weights = logits.masked_fill(mask[:, None, None, :], -torch.inf).softmax(-1)
        dense = (weights @ heads(module.v_proj(v))).permute(2, 0, 1, 3)
        expected = module.out_proj(dense.reshape(7, 2, 8))
        torch.testing.assert_close(actual, expected)
        params = inputs + tuple(module.parameters())
        upstream = torch.randn_like(actual)
        for grad, reference in zip(torch.autograd.grad(actual, params, upstream),
                                   torch.autograd.grad(expected, params, upstream)):
            torch.testing.assert_close(grad, reference)

    def test_last_value_affects_first_query_across_5000_genes(self):
        module = MemoryEfficientMultiheadAttention(2, 1)
        with torch.no_grad():
            for layer in (module.q_proj, module.k_proj, module.v_proj, module.out_proj):
                layer.weight.copy_(torch.eye(2))
                layer.bias.zero_()
            zeros = torch.zeros(5000, 1, 2)
            values = zeros.clone()
            values[-1, 0, 0] = 1.
            actual, _ = module(zeros, zeros, values)
            torch.testing.assert_close(actual[:, 0, 0], torch.full((5000,), 1 / 5000),
                                       atol=1e-8, rtol=1e-5)


class ObjectiveTest(unittest.TestCase):
    def test_direction_gradients(self):
        ctrl = torch.tensor([1., 3., 5., 7.])
        pred = torch.tensor([[0., 5., 4., 9.]], requires_grad=True)
        y = torch.tensor([[2., 1., 3., 7.]])
        loss = direction_loss(pred, y, ctrl)
        torch.testing.assert_close(loss, torch.tensor(0.75))
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[-.25, .25, 0., 0.]]))
        self.assertTrue(torch.isfinite(direction_loss(pred.half(), y.half(), ctrl.half())))

    def test_direction_ablation_mask_condition_average_and_l1(self):
        pred = torch.tensor([[2., 3.], [2., 3.], [2., 4.]], requires_grad=True)
        y = torch.tensor([[0., 1.], [0., 1.], [1., 1.]])
        param = torch.tensor([-2., 1.], requires_grad=True)
        args = dict(ctrl=torch.tensor([1., 2.]), dict_filter={'A': [0], 'B': [1]},
                    model_params=[param], l1_lambda=.01)
        inputs = pred, y, ['A', 'A', 'B']
        full, parts = loss_fct_with_tracking(*inputs, **args, return_components=True)
        self.assertTrue(torch.allclose(full, loss_fct(*inputs, **args)))
        torch.testing.assert_close(parts['direction_loss'], torch.tensor(.15))
        torch.testing.assert_close(parts['cosine_loss'], torch.tensor(.2))
        torch.testing.assert_close(parts['l1_reg'], torch.tensor(.03))
        without = loss_fct(*inputs, **args, direction_lambda=0.)
        torch.testing.assert_close(full - without, parts['direction_loss'])
        grad, = torch.autograd.grad(full - without, pred)
        torch.testing.assert_close(grad, torch.tensor([[.025, 0.], [.025, 0.], [0., .05]]))
