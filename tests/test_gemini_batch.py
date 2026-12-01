import json
import unittest

from c2c.export import outcomes_by_outfit, requests_needed
from c2c.gemini import BatchPayload, ValidationFailure, split_batch, validate_batch
from c2c.gemini_queue import Job, Outcome


def entry(label, visible=True, text="Emerald green silk saree"):
    return {"outfit": label, "target_visible": visible,
            "garments": [{"type": "saree", "colors": ["emerald green"]}] if visible else [],
            "catalog_description": text if visible else "", "uncertain_aspects": []}


class PackingTests(unittest.TestCase):
    def test_one_per_request_while_under_rpm(self):
        self.assertEqual(requests_needed(1, 12), 1)
        self.assertEqual(requests_needed(12, 12), 12)

    def test_pairs_only_the_surplus(self):
        self.assertEqual(requests_needed(13, 12), 12)          # 1 pair + 11 singles
        self.assertEqual(requests_needed(19, 12), 12)          # 7 pairs + 5 singles
        self.assertEqual(requests_needed(36, 12), 12)          # 12 triples
        self.assertEqual(requests_needed(80, 12), 27)          # capped at 3; the window cap does the rest


class BatchValidationTests(unittest.TestCase):
    def test_reorders_by_label_and_strips_prefix(self):
        text = json.dumps({"outfits": [entry("OUTFIT B", text="Blue kurta"), entry("a")]})
        out = json.loads(validate_batch(text, ["A", "B"]))
        self.assertEqual([o["outfit"] for o in out["outfits"]], ["A", "B"])
        self.assertEqual(out["outfits"][1]["catalog_description"], "Blue kurta")

    def test_missing_or_duplicate_label_is_retried(self):
        with self.assertRaises(ValidationFailure):
            validate_batch(json.dumps({"outfits": [entry("A")]}), ["A", "B"])
        with self.assertRaises(ValidationFailure):
            validate_batch(json.dumps({"outfits": [entry("A"), entry("A")]}), ["A", "B"])

    def test_visible_without_garments_is_retried(self):
        bad = entry("B"); bad["garments"] = []
        with self.assertRaises(ValidationFailure):
            validate_batch(json.dumps({"outfits": [entry("A"), bad]}), ["A", "B"])

    def test_split_gives_single_outfit_answers(self):
        text = validate_batch(json.dumps({"outfits": [entry("A"), entry("B", visible=False)]}), ["A", "B"])
        parts = split_batch(text)
        self.assertNotIn("outfit", json.loads(parts["A"]))
        self.assertFalse(json.loads(parts["B"])["target_visible"])

    def test_outcomes_unpack_per_outfit(self):
        text = validate_batch(json.dumps({"outfits": [entry("A"), entry("B", text="Red tee")]}), ["A", "B"])
        ok = Job("k1", "g1+g2", 1.0, BatchPayload(["A", "B"], ["g1", "g2"], []))
        failed = Job("k2", "g3+g4", 1.0, BatchPayload(["A", "B"], ["g3", "g4"], []))
        single = Job("k3", "g5", 1.0, [])
        got = outcomes_by_outfit([Outcome(ok, "ok", text), Outcome(failed, "deferred", error="quota"),
                                  Outcome(single, "ok", "{}")])
        self.assertEqual(json.loads(got["g2"][1])["catalog_description"], "Red tee")
        self.assertEqual(got["g3"], ("deferred", None, "quota"))
        self.assertEqual(got["g5"], ("ok", "{}", None))


if __name__ == "__main__":
    unittest.main()
