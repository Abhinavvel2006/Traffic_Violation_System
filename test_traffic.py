import unittest
from unittest.mock import patch

import numpy as np

import traffic


class FakeCustomModel:
    def __init__(self):
        self.call_count = 0

    def predict(self, **_kwargs):
        local_boxes = [
            [700, 700, 750, 750],
            [568, 700, 618, 750],
            [700, 568, 750, 618],
            [568, 568, 618, 618],
        ]
        result = {"bbox": local_boxes[self.call_count]}
        self.call_count += 1
        return [result]


class TrafficDetectionTests(unittest.TestCase):
    def test_custom_tiled_detection_maps_coordinates_and_applies_nms(self):
        model = FakeCustomModel()
        image = np.zeros((900, 900, 3), dtype=np.uint8)

        def extract(result, model_label, min_confidence):
            self.assertEqual(model_label, "custom")
            self.assertEqual(min_confidence, 0.25)
            return [{
                "class": "helmet",
                "class_normalized": "helmet",
                "confidence": 0.9,
                "bbox": result["bbox"],
                "source_model": "custom",
            }]

        with patch.object(traffic, "extract_detections", side_effect=extract):
            detections = traffic.detect_custom_tiled(model, image)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["bbox"], [700, 700, 750, 750])
        self.assertEqual(detections[0]["tile_number"], 1)

    def test_helmet_detections_are_associated_with_one_rider_each(self):
        riders = [
            {"bbox": [0, 0, 100, 200], "confidence": 0.9},
            {"bbox": [120, 0, 220, 200], "confidence": 0.9},
        ]
        specialized = [
            {
                "class_normalized": "helmet",
                "confidence": 0.85,
                "bbox": [30, 20, 70, 60],
            },
            {
                "class_normalized": "no_helmet",
                "confidence": 0.80,
                "bbox": [150, 20, 190, 60],
            },
        ]

        evidence = traffic.associate_helmet_detections(riders, specialized)

        self.assertEqual(evidence[id(riders[0])], [specialized[0]])
        self.assertEqual(evidence[id(riders[1])], [specialized[1]])


if __name__ == "__main__":
    unittest.main()
