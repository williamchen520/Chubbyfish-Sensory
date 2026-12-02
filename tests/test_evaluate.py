import unittest

from sensory.evaluate import evaluate_text, identity_metrics


class EvaluateTest(unittest.TestCase):
    def test_identity_metrics(self):
        rows = [
            {"expected": "Alice", "predicted": "Alice", "correct": True},
            {"expected": "Alice", "predicted": "unknown", "correct": False},
            {"expected": "unknown", "predicted": "unknown", "correct": True},
            {"expected": "unknown", "predicted": "Alice", "correct": False},
        ]
        result = identity_metrics(rows)
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["false_reject"], 1)
        self.assertEqual(result["false_accept"], 1)
        self.assertEqual(result["frr"], 0.5)
        self.assertEqual(result["far"], 0.5)

    def test_text_eval(self):
        result = evaluate_text([
            {"text": "我很开心，谢谢你", "label": "positive"},
            {"text": "我不开心", "label": "negative"},
            {"text": "今天天气不错", "label": "neutral"},
        ])
        self.assertIn("accuracy", result)
        self.assertEqual(len(result["rows"]), 3)


if __name__ == "__main__":
    unittest.main()
