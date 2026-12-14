import unittest
from detection_examples import iou, match


class DetectionExamples(unittest.TestCase):
    def test_same_class_one_to_one(self):
        label = dict(bbox=[0, 0, 10, 10], category_id=1)
        proposals = [dict(label, score=.3), dict(label, score=.9),
                     dict(label, score=.95, category_id=2), dict(label, score=.249)]
        hits = match([label], proposals)
        self.assertEqual([p["target"] for p in hits["predictions"]], [None, 0, None])
        self.assertEqual(hits["missed"], [])

    def test_boundaries(self):
        gt = dict(bbox=[0, 0, 20, 10], category_id=1)
        pred = dict(gt, bbox=[0, 0, 10, 10], score=.25)
        self.assertEqual(iou(gt["bbox"], pred["bbox"]), .5)
        self.assertEqual(match([gt], [pred])["missed"], [])
        self.assertEqual(match([gt], [dict(pred, bbox=[0,0,9,10])])["missed"], [0])
