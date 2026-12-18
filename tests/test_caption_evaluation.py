import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.evaluation.captioning import score_predictions, select_examples


class CaptionEvaluationTests(unittest.TestCase):
    def test_selection_uses_both_methods_without_overlap(self):
        rows = [dict(index=i, greedy_cider=i, beam_cider=0) for i in range(10)]
        rows[1]["beam_cider"] = 12
        groups = select_examples(rows, count=2)
        self.assertEqual(groups["best"], [rows[1], rows[9]])
        self.assertEqual(groups["worst"], [rows[0], rows[2]])
        self.assertEqual(groups, select_examples(rows, count=2))
        self.assertEqual(len({r["index"] for group in groups.values() for r in group}), 6)

    @unittest.skipUnless(shutil.which("java"), "METEOR requires Java")
    def test_matching_captions_beat_swapped_captions(self):
        sentences = ["yellow feathers pointed beak", "long tail dark wings"]
        rows = [dict(file_name=str(i), references=[text] * 10, greedy=text,
                     beam=sentences[1-i]) for i, text in enumerate(sentences)]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            match, swapped = score_predictions(rows, out)
            for metric in ("bleu_1", "bleu_4", "meteor", "rouge_l", "cider"):
                self.assertGreater(match[metric], swapped[metric])
            saved = json.loads((out / "predictions.json").read_text())
            self.assertEqual(len(saved), 2)
            self.assertGreater(saved[0]["greedy_cider"], saved[0]["beam_cider"])
            self.assertTrue((out / "comparison.csv").exists())
