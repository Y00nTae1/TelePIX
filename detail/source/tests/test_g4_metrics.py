"""TEST_ONLY metric failure contracts. No synthetic sample enters the experiment."""
from importlib.util import find_spec
import unittest

if find_spec("torch") and find_spec("torchvision"):
    from sim.g4_eval import metrics, ratio, summary, validate_predictions


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "ML environment only")
class MetricsTests(unittest.TestCase):
    def test_invalid(self):
        expected = [("fixture","11")]
        row = dict(assignment="fixture", condition="11", mask=[True,True],
                   status="PUBLISHED", logit=0., score=.5, defect=True)
        validate_predictions([row],expected)
        for bad in ([],[row,row],[dict(row,status="ERROR")],[dict(row,score=.4)],
                    [dict(row,defect=False)],[dict(row,mask=[1,1])]):
            with self.assertRaises(ValueError):
                validate_predictions(bad,expected)
        with self.assertRaises(ValueError):
            metrics([],{},[])
        with self.assertRaises(ValueError):
            ratio(26,25)

    def test_empty_and_unobserved(self):
        self.assertIsNone(summary([])["accuracy"]["value"])
        unobserved = summary([dict(y=1, defect=None)])
        self.assertEqual(unobserved["detected_planned"]["value"],0)
        self.assertEqual(unobserved["coverage"]["n"],0)
        self.assertIsNone(unobserved["recall"]["value"])
