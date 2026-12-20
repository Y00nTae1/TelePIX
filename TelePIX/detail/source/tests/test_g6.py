"""TEST_ONLY boundary checks. Real files are checked separately by tools.check_g6."""
import importlib.util
import unittest
import numpy as np
from sim.g3_dataset import state_vector
from sim.g6_rollout import condition, advance, encode

class Contract(unittest.TestCase):
    def test_state(self):
        obs=dict(q=[.1]*6,gap=.04)
        a,b=(state_vector(obs,"C",k) for k in (0,1))
        np.testing.assert_array_equal(a[:7],b[:7])
        np.testing.assert_array_equal(a[7:],b[7:][::-1])
        np.testing.assert_array_equal(a,state_vector(dict(obs,label=1,phase="test",path="x"),"C",0))
        for k in (True,False,None,-1,2,"0"):
            with self.assertRaises(ValueError):
                condition(a[:7],k)
            with self.assertRaises(ValueError):
                state_vector(obs,"C",k)
        for state in (a[:7],np.zeros(9),np.ones(9),a*np.nan):
            with self.assertRaises(ValueError):
                encode(np.ones((2,256,256,3),np.uint8),state)

    def test_timeout(self):
        self.assertEqual(advance(9,.03,.02,.046,360),(10,"SORT_ENDED"))
        self.assertEqual(advance(9,.03,.02,.045,360),(0,"TIMEOUT"))
        self.assertEqual(advance(8,.03,.02,.046,360),(9,"TIMEOUT"))

    @unittest.skipUnless(importlib.util.find_spec("lerobot"),"ML only")
    def test_input(self):
        from sim.g6_data import linked, Sources
        from sim.g6_policy import validate,STATE,VIEWS
        import torch
        from pathlib import Path
        with self.assertRaises(ValueError):
            Sources(Path(".")).reference("test")
        with self.assertRaises(ValueError):
            linked([dict(phase="sort",frame_index=0,episode_index=0,remaining=1)])
        x={v:torch.ones(1,3,256,256) for v in VIEWS}
        x[STATE]=torch.tensor([[0.]*7+[1.,0.]])
        validate(x)
        for value in (torch.zeros(1,9), torch.ones(1,9), x[STATE].bool(), x[STATE]*float("inf"),torch.ones(1,7)):
            with self.assertRaises(ValueError):
                validate({**x,STATE:value})
        with self.assertRaises(ValueError):
            validate(dict(x,gt=0))

    def test_placement_count(self):
        from sim.g6_eval import placement
        ident=np.eye(3).ravel().tolist()
        tick=dict(flange=ident,part=ident,pads=[0.,0.,0.],
                  qpos=[0.]*14+[.5,.32,.028,1.,0.,0.,0.],qvel=[0.]*20,
                  ctrl=[0.]*7,contacts=[[67,1,5.]],tick=1)
        for n in (249,250):
            measured=placement([tick]*n,tick,0,0)
            self.assertEqual(measured['stable'],n)
            self.assertEqual(measured['shortfall'],250-n)
        opposite=placement([tick],tick,1,0)
        self.assertTrue(opposite['wrong'] and opposite['collision'])
        self.assertEqual(opposite['stable'],0)

    def test_sample_contract(self):
        from sim.g6_eval import exact
        for value in ([True],[1.],[],[None]):
            with self.assertRaises(ValueError):
                exact([1],value,'typed')

    def test_camera_order(self):
        from sim.g6_eval import frame
        from sim.g5_rollout import save_frames
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rgb=[np.full((256,256,3),v,np.uint8) for v in (1,2)]
            record=save_frames(root,rgb,"initial")
            reversed_keys={k:record[k] for k in ('inspect','work')}
            np.testing.assert_array_equal(frame(root,reversed_keys,'initial'),rgb)
            with self.assertRaises(ValueError):
                frame(root,{'inspect':record['work'],'work':record['inspect']},'initial')
