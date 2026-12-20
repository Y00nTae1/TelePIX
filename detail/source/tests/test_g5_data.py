"""TEST_ONLY input contract. No synthetic rows enter training or rollout."""
import importlib.util
import unittest
import numpy as np

ml = importlib.util.find_spec("lerobot") is not None


@unittest.skipUnless(ml, "ML environment required")
class Data(unittest.TestCase):
    def test_chunks(self):
        from sim.g3_dataset import chunk_targets
        from sim.g5_data import linked
        for n in (1, 4, 19, 20, 21):
            data = np.arange((n+1)*7, dtype=np.float32).reshape(-1, 7)
            rows = [dict(index=i, episode=0, phase="settle", remaining=n-i) for i in range(n)]
            rows.append(dict(index=n, episode=1, phase="settle", remaining=1))
            linked(rows)
            for i in (0, n-1):
                y, pad = chunk_targets(data, i, n-i)
                np.testing.assert_array_equal(y, data[np.minimum(i + np.arange(20), n-1)])
                np.testing.assert_array_equal(pad, i + np.arange(20) >= n)
            rows[n-1]["remaining"] = 2
            with self.assertRaises(ValueError):
                linked(rows)

    def test_inference_boundary(self):
        import torch
        from sim.g5_policy import VIEWS, STATE, validate
        obs = {k: torch.zeros(1, 3, 256, 256) for k in VIEWS}
        obs[STATE] = torch.zeros(1, 7)
        validate(obs)
        for k in ("phase", "id", "seed", "GT", "goal", "action", "contact", "label", "qvel", "path"):
            with self.assertRaises(ValueError):
                validate(dict(obs, **{k: None}))
        obs[STATE][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            validate(obs)

    def test_config(self):
        from sim.g5_policy import config, VIEWS
        c = config("cpu")
        self.assertEqual(tuple(c.image_features), VIEWS)
        self.assertEqual((c.chunk_size, c.n_action_steps, c.kl_weight), (20, 4, 10))

