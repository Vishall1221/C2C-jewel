"""Jewellery-only runs: variants, keep rules, second look, piece merge, request cap, evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from c2c.accessories import NOT_JEWELLERY, keep_items, merge_pieces, request_images
from c2c.config import UserError
from c2c.gemini import ValidationFailure, validate_recheck
from c2c.gemini_queue import Job
from c2c.jewellery_eval import score, type_group
from c2c.jewellery_only import apply_keep, gated_crops, resolve_variant, send


def it(slot="ear_l", seen=(2, 3), kind="jhumka", desc="gold jhumkas", conf=0.9, colour="gold", style="temple"):
    return {"type": kind, "slot": slot, "metal_colour": colour, "style_look": style, "stones_or_colours": [],
            "description": desc, "seen_in": list(seen), "confidence": conf}


CROPS = [{"slot": "ear_l", "frame": 10, "verifier_score": 0.05, "verifier_decoy": 0.0},
         {"slot": "ear_l", "frame": 50, "verifier_score": 0.0, "verifier_decoy": 0.0},
         {"slot": "nose", "frame": 10, "verifier_score": 0.45, "verifier_decoy": 0.1},
         {"slot": "neck", "frame": 50, "verifier_score": 0.0, "verifier_decoy": 0.0},
         {"slot": "neck", "frame": 70, "verifier_score": 0.0, "verifier_decoy": 0.0}]


def images():
    return request_images(CROPS, context_frame=10)      # 1 = context, 2.. = crops


class VariantTests(unittest.TestCase):
    def test_overrides_build_the_label(self):
        label, s = resolve_variant("prompt-v2", "views=4,keep=frames2")
        self.assertEqual(label, "prompt-v2+views-4+keep-frames2")
        self.assertEqual((s["prompt"], s["views"], s["keep"]), ("v2", 4, "frames2"))

    def test_bad_values_are_refused(self):
        for args in (("nope", None), ("baseline", "views=99"), ("baseline", "prompt=v9"), ("baseline", "colour=red")):
            with self.assertRaises(UserError):
                resolve_variant(*args)


class KeepRuleVariantTests(unittest.TestCase):
    def kept(self, items, **kw):
        return [k["description"] for k in keep_items({"items": items}, images(), 2, **kw)]

    def test_rules(self):
        items = [it(seen=(2, 3)), it(slot="nose", kind="nath", desc="nath", seen=(4,)),
                 it(slot="neck", kind="chain", desc="chain", seen=(5,))]
        self.assertEqual(self.kept(items, rule="gemini"), ["gold jhumkas", "nath", "chain"])
        self.assertEqual(self.kept(items, rule="frames2"), ["gold jhumkas"])
        self.assertEqual(self.kept(items), ["gold jhumkas", "nath"])                 # default: or verifier
        self.assertEqual(self.kept(items, rule="frames2_and_verifier"), [])

    def test_majority_needs_half_of_the_frames_showing_the_part(self):
        chain = it(slot="neck", kind="chain", desc="chain", seen=(1, 5))   # context + 1 of 2 neck frames
        self.assertEqual(self.kept([chain], rule="majority"), ["chain"])

    def test_watch_and_low_confidence_are_dropped(self):
        items = [it(slot="hand_l", kind="watch", desc="steel watch", seen=(1, 2)), it(conf=0.4)]
        self.assertEqual(self.kept(items, exclude=NOT_JEWELLERY), ["gold jhumkas"])
        self.assertEqual(self.kept(items, exclude=NOT_JEWELLERY, min_conf=0.5), [])

    def test_crops_only_numbering(self):
        ims = request_images(CROPS, context_frames=[])
        self.assertEqual(ims[0]["n"], 1)
        self.assertEqual(ims[0]["slot"], "ear_l")

    def test_gated_crops_keep_parts_the_verifier_fired_on(self):
        self.assertEqual({c["slot"] for c in gated_crops(CROPS, 0.2)}, {"nose"})


class SecondLookTests(unittest.TestCase):
    def look(self, recheck=None):
        items = [{**it(slot="neck", kind="chain", desc="thin chain", seen=(5,)), "idx": 0}]
        return {"status": "ok", "items": items, "images": images(), "recheck": recheck or {}}

    def test_yes_on_another_frame_rescues_the_piece(self):
        s = resolve_variant()[1]
        self.assertEqual(apply_keep(self.look(), s), [])
        rc = {"0": {"status": "yes", "frames": [90], "first_frames": [50]}}
        kept = apply_keep(self.look(rc), s)
        self.assertEqual(kept[0]["views"], 2)
        self.assertTrue(kept[0]["rechecked"])
        self.assertEqual(apply_keep(self.look({"0": {"status": "no", "frames": [], "first_frames": [50]}}), s), [])

    def test_recheck_validation(self):
        qs = [(1, "neck", "thin chain", "chain", [1, 2]), (2, "ears", "jhumka", "jhumka", [3])]
        ok = json.dumps({"answers": [{"question": 1, "status": "yes", "seen_in": [2]},
                                     {"question": 2, "status": "unsure"}]})
        self.assertEqual(len(json.loads(validate_recheck(ok, qs, 3))["answers"]), 2)
        for bad in ({"answers": [{"question": 1, "status": "yes", "seen_in": [3]}, {"question": 2, "status": "no"}]},
                    {"answers": [{"question": 1, "status": "no"}]}):
            with self.assertRaises(ValidationFailure):
                validate_recheck(json.dumps(bad), qs, 3)


class MergeTests(unittest.TestCase):
    def test_same_piece_across_looks_is_one_piece(self):
        looks = [{"id": "a", "start_ms": 0, "end_ms": 9000, "items": [{**it(slot="neck", kind="mangalsutra",
                                                                         desc="black bead mangalsutra"), "frames": [3]}]},
                 {"id": "b", "start_ms": 60000, "end_ms": 70000,
                  "items": [{**it(slot="neck", kind="mangalsutra", desc="black bead mangalsutra"), "frames": [70]},
                            {**it(desc="gold jhumkas"), "frames": [71, 72]}]}]
        pieces = merge_pieces(looks)
        self.assertEqual(len(pieces), 2)
        self.assertEqual([a["look"] for a in pieces[0]["appearances"]], ["a", "b"])

    def test_different_colour_stays_apart(self):
        looks = [{"id": "a", "start_ms": 0, "end_ms": 1, "items": [it()]},
                 {"id": "b", "start_ms": 5, "end_ms": 6, "items": [it(colour="silver")]}]
        self.assertEqual(len(merge_pieces(looks)), 2)


class FakeStore:
    def __init__(self, cached=()):
        self.cached = set(cached)

    def get_response(self, key):
        return '{"ok": 1}' if key in self.cached else None


class SendTests(unittest.TestCase):
    def run_obj(self, cached=()):
        g = SimpleNamespace(rpm=10, concurrency=2, rpd=450)
        return SimpleNamespace(store=FakeStore(cached), config=SimpleNamespace(gemini=g))

    def test_cap_counts_only_new_requests(self):
        jobs = [Job(key=f"k{i}", outfit_id=f"o{i}", priority=0) for i in range(5)]
        rec = mock.MagicMock()
        with self.assertRaises(UserError):
            send(jobs, self.run_obj(), rec, cap=4)
        calls = {}

        async def fake_run_jobs(jobs, caller, store, limiter, **kw):
            calls.update(kw)
            return []
        with mock.patch("c2c.jewellery_only.GeminiCaller"), mock.patch("c2c.jewellery_only.run_jobs", fake_run_jobs):
            send(jobs, self.run_obj(cached={"k0", "k1"}), rec, cap=3)
        self.assertIsNone(calls["hedge_after"])                  # never a duplicate request
        self.assertEqual(calls["repair_retries"], 1)


class EvalTests(unittest.TestCase):
    def test_metrics(self):
        s = resolve_variant()[1]
        look = {"id": "g1", "anchor": "v1", "cast_id": "cast-001", "start_ms": 0, "status": "ok", "images": images(),
                "items": [{**it(seen=(2, 3)), "idx": 0},                                           # correct
                          {**it(slot="neck", kind="chain", desc="zari collar", seen=(5, 6)), "idx": 1},   # wrong: nothing there
                          {**it(slot="nose", kind="nath", desc="nath", seen=(4,)), "idx": 2}]}          # unlabelled
        labels = {("v1", "ears"): {"status": "yes", "types": "jhumka", "clear": "1"},
                  ("v1", "neck"): {"status": "no", "types": "", "lookalike": "zari collar"},
                  ("v1", "hands"): {"status": "yes", "types": "bangle, ring", "clear": ""}}
        with tempfile.TemporaryDirectory():
            c = score([look], s, labels, {})
        self.assertEqual((c["kept"], c["correct"], c["nj_fp"], c["unlabelled"]), (3, 1, 1, 1))
        self.assertAlmostEqual(c["precision"], 0.5)
        self.assertEqual((c["gt"], c["gt_found"], c["gt_clear"], c["gt_clear_found"]), (3, 1, 1, 1))
        self.assertEqual(c["type_acc"], 1.0)
        self.assertEqual(c["errors"][0]["lookalike"], "zari collar")
        self.assertEqual(score([look], s, labels, {"v1": "wrong_person"})["wrong_person"], 2)

    def test_type_groups(self):
        self.assertEqual(type_group("jhumka"), type_group("drop_earring"))
        self.assertNotEqual(type_group("ring"), type_group("bangle"))


if __name__ == "__main__":
    unittest.main()


class PieceImageTests(unittest.TestCase):
    def test_candidates_only_crops_of_the_same_body_part(self):
        from c2c.piece_embed import candidates
        look = {"id": "g1", "images": images()}
        piece = {"item": {"type": "jhumka"}, "appearances": [{"look": "g1", "slot": "ear_l", "seen_in": [1, 2, 3, 4]}]}
        CROPS[0]["path"], CROPS[1]["path"], CROPS[2]["path"] = "a.png", "b.png", "c.png"
        got = [c["crop"]["path"] for c in candidates(piece, {"g1": look})]
        self.assertEqual(got, ["a.png", "b.png"])          # 1 = whole frame, 4 = nose crop

    def test_quality_prefers_big_sharp_uncut_pieces(self):
        import numpy as np
        from c2c.piece_embed import quality, tight_crop
        rng = np.random.default_rng(0)
        png = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
        crop = {"box": [0, 0, 200, 200]}                    # upscaled 2x for Gemini
        big = quality(png, crop, [100, 100, 300, 300], 0.4)
        small = quality(png, crop, [180, 180, 220, 220], 0.4)
        cut = quality(png, crop, [0, 100, 200, 300], 0.4)
        flat = quality(np.full((400, 400, 3), 128, np.uint8), crop, [100, 100, 300, 300], 0.4)
        self.assertGreater(big, small)
        self.assertGreater(big, cut)
        self.assertGreater(big, flat)
        self.assertEqual(tight_crop(png, [180, 180, 220, 220]).shape[:2], (60, 60))


class ScreenTimeTests(unittest.TestCase):
    def test_short_videos_lower_the_floor(self):
        from c2c.jewellery_only import min_screen_ms
        self.assertEqual(min_screen_ms(5, 600_000), 5000)
        self.assertAlmostEqual(min_screen_ms(5, 58_640), 2932)


class CloseupLookTests(unittest.TestCase):
    def test_rejected_closeups_join_or_form_looks(self):
        from c2c.jewellery_only import closeup_looks
        from c2c.records import Attachment, OutfitGroup
        att = Attachment(id="t", frame_index=1, timestamp_ms=1000, path="x.jpg", score=1.0, sha256="0")
        g = OutfitGroup(id="g1", cast_id="cast-001", member_ids=["a", "b"], images=[att])
        rej = [{"id": "c", "cast": "cast-001", "ms": 9_000, "reason": "Mostly face"},          # inside g1's span
               {"id": "d", "cast": "cast-001", "ms": 60_000, "reason": "Mostly face"},         # new look
               {"id": "e", "cast": "cast-001", "ms": 64_000, "reason": "Insufficient clothing detail to assign an outfit"},
               {"id": "f", "cast": "cast-001", "ms": 90_000, "reason": "No face visible (person not certain)"},
               {"id": "h", "cast": "cast-009", "ms": 5_000, "reason": "Mostly face"}]           # not a character
        looks, extra = closeup_looks([g], {"g1": (1000, 8000)}, rej, {"cast-001"},
                                     render=lambda row: att)
        self.assertEqual(sorted(r["id"] for r in extra), ["c", "d", "e"])
        self.assertEqual(looks[0].member_ids, ["a", "b", "c"])
        self.assertNotEqual(looks[0].id, "g1")
        self.assertEqual(looks[1].member_ids, ["d", "e"])
        self.assertIn("closeup", looks[1].flags)


class KeepRuleV2Tests(unittest.TestCase):
    ring_crop = {"slot": "hand_l", "frame": 30, "shot": "s1", "verifier_label": "finger ring",
                 "verifier_score": 0.4, "verifier_decoy": 0.0, "verifier_box": [100, 100, 140, 140],
                 "anchors": {"finger": [[120, 150]], "wrist": [[60, 20]]}, "clothes_share": 0.1}

    def test_anchor_and_garment_checks(self):
        from c2c.verify import anchored, confirmed_v2, on_garment
        self.assertTrue(anchored(self.ring_crop))
        sleeve = {**self.ring_crop, "verifier_box": [0, 0, 30, 30], "anchors": {"finger": [[300, 300]]}}
        self.assertFalse(anchored(sleeve))
        self.assertFalse(confirmed_v2(sleeve))
        self.assertIsNone(anchored({**self.ring_crop, "anchors": {}}))            # cannot judge: no veto
        self.assertTrue(confirmed_v2({**self.ring_crop, "anchors": {}}))
        cloth = {**self.ring_crop, "clothes_share": 0.8}
        self.assertTrue(on_garment(cloth))
        self.assertFalse(confirmed_v2(cloth))
        self.assertFalse(on_garment({**cloth, "slot": "neck"}))                   # necklaces lie on fabric

    def test_shots_not_frames(self):
        crops = [{"slot": "neck", "frame": 10, "shot": "s1", "verifier_score": 0.0, "verifier_decoy": 0.0},
                 {"slot": "neck", "frame": 14, "shot": "s1", "verifier_score": 0.0, "verifier_decoy": 0.0},
                 {"slot": "neck", "frame": 90, "shot": "s2", "verifier_score": 0.0, "verifier_decoy": 0.0},
                 self.ring_crop]
        ims = request_images(crops, context_frames=[])
        chain = it(slot="neck", kind="chain", desc="chain", seen=(1, 2), conf=0.1)
        self.assertEqual(keep_items({"items": [chain]}, ims, 2, rule="v2"), [])              # one shot
        self.assertEqual(len(keep_items({"items": [{**chain, "seen_in": [1, 3]}]}, ims, 2, rule="v2")), 1)
        ring = it(slot="hand_l", kind="ring", desc="ring", seen=(4,))
        self.assertEqual(len(keep_items({"items": [ring]}, ims, 2, rule="v2")), 1)          # anchored verifier

    def test_crop_anchor_and_clothes_mapping(self):
        import numpy as np
        from c2c.accessories import clothes_share, crop_anchors
        k = np.zeros((133, 2), np.float32)
        s = np.zeros(133, np.float32)
        k[95], s[95] = (210, 320), 6.0                    # a left-hand finger joint
        a = crop_anchors(k, s, "hand_l", [200, 300, 300, 400], 2.0, (200, 200))
        self.assertEqual(a["finger"], [[20.0, 40.0]])
        mask = np.zeros((256, 256), bool)
        mask[:, 128:] = True                              # right half of the person is clothing
        info = ((0, 0, 512, 512), mask)
        self.assertEqual(clothes_share(info, [256, 0, 512, 256], 1.0, [0, 0, 100, 100]), 1.0)
        self.assertEqual(clothes_share(info, [0, 0, 256, 256], 1.0, [0, 0, 100, 100]), 0.0)


class DietTests(unittest.TestCase):
    def test_budget_merges_sides_and_prefers_another_shot(self):
        from c2c.jewellery_only import diet_crops
        c = lambda slot, f, shot, q: {"slot": slot, "frame": f, "shot": shot, "quality": q}
        crops = [c("ear_l", 1, "s1", 0.9), c("ear_r", 2, "s1", 0.8), c("ear_l", 50, "s2", 0.5),
                 c("nose", 1, "s1", 0.9), c("nose", 50, "s2", 0.8), c("neck", 1, "s1", 0.2)]
        got = [(x["slot"], x["frame"]) for x in diet_crops(crops)]
        self.assertEqual(got, [("ear_l", 1), ("ear_l", 50), ("nose", 1)])      # neck below the quality floor

    def test_shot_lookup_and_thinking_key(self):
        from c2c.gemini import JewelleryPayload, media_request_key
        from c2c.jewellery_only import shot_lookup
        shot_of = shot_lookup({"shots": [["a", 0, 10], ["b", 10, 30]]})
        self.assertEqual((shot_of(0), shot_of(10), shot_of(29), shot_of(30)), ("a", "b", "b", ""))
        p = JewelleryPayload("g", ["ear_l"], [("cap", b"x", "image/png", "MEDIA_RESOLUTION_HIGH")])
        q = JewelleryPayload("g", ["ear_l"], p.images, thinking="LOW")
        self.assertNotEqual(media_request_key("m", p), media_request_key("m", q))


class ClearPictureFloorTests(unittest.TestCase):
    def test_blurry_pieces_are_dropped(self):
        s = resolve_variant()[1]
        look = {"status": "ok", "images": images(),
                "items": [{**it(seen=(2, 3)), "idx": 0}, {**it(slot="neck", kind="chain", desc="chain", seen=(5, 6)), "idx": 1}]}
        self.assertEqual(len(apply_keep(look, s)), 2)                              # not measured yet: no floor
        look["item_quality"] = {"0": 0.8, "1": 0.2}
        self.assertEqual([k["idx"] for k in apply_keep(look, s)], [0])
        self.assertEqual(len(apply_keep(look, {**s, "min_piece_quality": 0.0})), 2)
