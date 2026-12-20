"""TEST_ONLY. The simulation environment need not have torch installed."""
import copy
import math
import unittest
from importlib.util import find_spec

if find_spec("torch") and find_spec("torchvision"):
    import torch
    from sim.g4_model import Decision, classify, masked_max


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "ML environment only")
class DecisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(410041)

    def test_cpu_eval_order(self):
        model = Decision(dict(mean=[.25]*3, processor_std=[.2]*3)).eval()
        calls = []
        model.head.register_forward_pre_hook(
            lambda net, args: calls.append((args[0].shape, args[0].dtype, args[0].is_contiguous())))
        for n in (1, 2, 8):
            x = torch.rand(n, 2, 3, 256, 256)*255
            mask = torch.tensor([[True, False], [False, True], [True, True], [False, False]]*2)[:n]
            x[~mask] = float("nan")
            calls.clear()
            rows = model.predict(x, mask)
            self.assertEqual(calls, [((1, 512), torch.float32, True)] * int(mask.any(dim=1).sum()))
            self.assertEqual(rows, model.predict(x.flip(0), mask.flip(0))[::-1])
            self.assertEqual(rows, model.predict(x.flip(1), mask.flip(1)))
            calls.clear()
            self.assertTrue(all(r["score"] is None for r in model.predict(x, mask & False)))
            self.assertEqual(calls, [])

    def test_threshold(self):
        self.assertFalse(classify(math.nextafter(0., -1.)))
        self.assertTrue(classify(0.))
        self.assertTrue(classify(math.nextafter(0., 1.)))
        for invalid in (True, float("nan"), float("inf"), "0"):
            with self.assertRaises(ValueError):
                classify(invalid)

    def test_max(self):
        x = torch.tensor([[[-2., -8.], [-3., -8.]], [[-4., -5.], [99., 88.]]])
        mask = torch.tensor([[True, True], [True, False]])
        self.assertEqual(masked_max(x, mask).tolist(), [[-2., -8.], [-4., -5.]])

    def test_observation(self):
        model = Decision(dict(mean=[.25]*3, processor_std=[.2]*3)).eval()
        pixels = torch.rand(4, 2, 3, 256, 256)*255
        mask = torch.tensor([[True, True], [False, True], [False, False], [True, False]])
        seen = []
        model.encoder.register_forward_pre_hook(lambda net, args: seen.append(len(args[0])))
        self.assertTrue(all(x["logit"] is None for x in model.predict(pixels, mask & False)))
        self.assertEqual(seen, [])
        pred = model.predict(pixels, mask)
        self.assertEqual(seen, [4])
        self.assertEqual(pred, model.predict(pixels.flip(1), mask.flip(1)))
        self.assertEqual([x["status"] for x in pred],
                         ["PUBLISHED", "INCOMPLETE", "UNOBSERVED", "INCOMPLETE"])
        for x, m in [(pixels, mask.int()), (pixels, mask[:, :1]), (pixels.byte(), mask),
                     (pixels[:, :1], mask), (pixels[:, :, :, :, :-1], mask),
                     (pixels*float("nan"), mask), (pixels*float("inf"), mask)]:
            with self.assertRaises(ValueError):
                model.predict(x, m)
        with self.assertRaises(ValueError):
            model(pixels, mask)

    def test_invalid_slots_never_reach_bn(self):
        model = Decision(dict(mean=[.25]*3, processor_std=[.2]*3))
        pixels = torch.rand(2, 2, 3, 256, 256)*255
        mask = torch.tensor([[True, False], [False, True]])
        for training in (True, False):
            baseline = None
            for value in (0., float("nan"), 1e30):
                net = copy.deepcopy(model).train(training)
                x = pixels.clone()
                x[~mask] = value
                x.requires_grad_()
                y = net(x, mask)
                y.sum().backward()
                self.assertEqual(torch.count_nonzero(x.grad[~mask]).item(), 0)
                self.assertGreater(torch.count_nonzero(x.grad[mask]).item(), 0)
                actual = [y.detach(), x.grad, *net.buffers(), *(p.grad for p in net.parameters())]
                if baseline is not None:
                    for a, b in zip(actual, baseline, strict=True):
                        self.assertTrue(torch.equal(a, b))
                else:
                    baseline = actual
