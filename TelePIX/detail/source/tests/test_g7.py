"""TEST_ONLY contract boundaries. No rollout."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sim.g7_inputs import decision,inspect_pair,pin
from sim.g7_store import Journal,owner
import importlib.util
from sim import g5_rollout as scan, g6_rollout as sort


class Contract(unittest.TestCase):
    def test_views(self):
        a=np.full((256,256,3),23,np.uint8)
        b=a+1
        one,two=(1,25,[b,a]),(2,50,[a,b])
        self.assertEqual(inspect_pair([one,two],50).shape,(2,256,256,3))
        for pair in ([],[one],[two],[two,one],[one,one],[one,(2,25,[a,b])],
                     [one,(2,50,[b,a])],[one,(2,50,[a,b*0])]):
            self.assertRaises(ValueError,inspect_pair,pair,50)
        self.assertRaises(ValueError,inspect_pair,[one,two],25)

    def test_thresholds(self):
        self.assertEqual([decision(x) for x in (-1e-35,0.,1e-35)],[0,1,1])
        for x in (True,math.nan,math.inf):
            self.assertRaises(ValueError,decision,x)
        if importlib.util.find_spec("mujoco") is None:
            self.skipTest("G7 timing/termination boundaries require sim")
        from sim.g7_run import valid_delay
        valid_delay(10.)
        self.assertRaises(ValueError,valid_delay,10.001)
        self.assertRaises(ValueError,sort.condition,[0.]*7,True)
        f=scan.Transition()
        for _ in range(39):
            f.advance(.031,0.,.04)
        self.assertEqual(f.phase,"settle")
        self.assertEqual(f.advance(.031,0.,.04)["next_phase"],"TIMEOUT")
        self.assertEqual(sort.advance(0,.031,0.,.04,359)[1],"RUNNING")
        self.assertEqual(sort.advance(0,.031,0.,.04,360)[1],"TIMEOUT")
        self.assertEqual(sort.advance(9,.03,.02,.046,360)[1],"SORT_ENDED")

    def test_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"TEST_ONLY"
            j=Journal(p,True)
            j.append(None,"plan",{})
            j.db.execute("DELETE FROM events")
            j.close()
            j=Journal(p)
            self.assertEqual(len(list(j.records())),1)
            j.db.execute("UPDATE events SET raw='{}'")
            j.db.commit()
            j.close()
            j=Journal(p)
            self.assertRaises(ValueError,list,j.records())
            j.close()

