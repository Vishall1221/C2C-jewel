"""Jewellery + objects: pose geometry, person-object rules, Gemini validation, keep rules."""
import json
import unittest

import numpy as np

from c2c.accessories import choose_views, jewellery_text, keep_items, persistent_pieces, request_images
from c2c.gemini import ValidationFailure, validate_jewellery, validate_vehicle
from c2c.objects import best_link, interaction
from c2c.pose import region_boxes


def body(scale=1.0, x0=900.0, y0=100.0, legs=True):
    """Synthetic upright person, 133 whole-body keypoints, all confident."""
    k = np.zeros((133, 2), np.float32)
    s = np.zeros(133, np.float32)
    pts = {0: (0, 60), 1: (12, 50), 2: (-12, 50), 3: (28, 58), 4: (-28, 58),
           5: (60, 140), 6: (-60, 140), 7: (75, 240), 8: (-75, 240), 9: (80, 330), 10: (-80, 330),
           11: (40, 340), 12: (-40, 340)}
    if legs:
        pts.update({13: (42, 480), 14: (-42, 480), 15: (44, 610), 16: (-44, 610),
                    17: (55, 630), 18: (40, 632), 19: (44, 625), 20: (-55, 630), 21: (-40, 632), 22: (-44, 625)})
    for i, (dx, dy) in pts.items():
        k[i] = (x0 + dx * scale, y0 + dy * scale)
        s[i] = 6.0
    for base, sign in ((91, 1), (112, -1)):            # hands below the wrists
        for j in range(21):
            k[base + j] = (x0 + sign * (80 + (j % 5) * 3) * scale, y0 + (335 + j * 2) * scale)
            s[base + j] = 5.0
    return k, s


FACE = [870, 120, 930, 190]
LMS = [[888, 150], [912, 150], [900, 165], [890, 175], [910, 175]]


class PoseGeometryTests(unittest.TestCase):
    def test_full_body_gets_every_slot(self):
        k, s = body()
        regs = region_boxes(k, s, FACE, LMS, 1920, 1080, [780, 80, 1020, 760])
        self.assertEqual(set(regs), {"ear_l", "ear_r", "nose", "forehead", "neck", "hand_l", "hand_r",
                                     "waist", "ankle_l", "ankle_r"})
        nx1, ny1, nx2, ny2 = regs["neck"].box
        self.assertLess(ny1, 240)                       # starts near the chin
        self.assertGreater(ny2, 240)                    # reaches the chest
        # the person's left ear is on the image right
        self.assertGreater(regs["ear_l"].box[0], regs["ear_r"].box[0])

    def test_close_up_has_no_legs(self):
        k, s = body(legs=False)
        regs = region_boxes(k, s, FACE, LMS, 1920, 1080)
        self.assertNotIn("ankle_l", regs)
        self.assertNotIn("ankle_r", regs)

    def test_low_scores_drop_the_slot(self):
        k, s = body()
        s[15] = s[16] = 1.0                               # ankles not seen
        s[9] = 1.0                                        # left wrist not seen
        regs = region_boxes(k, s, FACE, LMS, 1920, 1080)
        self.assertNotIn("ankle_l", regs)
        self.assertNotIn("hand_l", regs)
        self.assertIn("hand_r", regs)

    def test_keypoints_clamped_to_the_border_are_ignored(self):
        k, s = body()
        k[15] = (944, 1079)                               # predicted on the bottom edge
        regs = region_boxes(k, s, FACE, LMS, 1920, 1080)
        self.assertNotIn("ankle_l", regs)

    def test_face_only_fallback(self):
        regs = region_boxes(None, None, FACE, LMS, 1920, 1080)
        self.assertTrue({"ear_l", "ear_r", "nose", "forehead", "neck"} <= set(regs))
        self.assertNotIn("hand_l", regs)

    def test_tiny_person_gives_no_crops(self):
        regs = region_boxes(None, None, [10, 10, 20, 22], None, 1920, 1080)
        self.assertNotIn("nose", regs)


class ViewChoiceTests(unittest.TestCase):
    def test_prefers_big_faces_and_spreads_over_time(self):
        rows = {f"v{i}": {"id": f"v{i}", "track": "t", "frame": i, "ms": i * 500, "quality": 0.8,
                          "frontal_hint": 1.0, "box": [0, 0, 10, 10]} for i in range(6)}
        faces = {(i, "t"): {"face_box": [0, 0, 50, 20 + 20 * i]} for i in range(6)}   # below the size cap
        picked = choose_views(list(rows), rows, faces, 800, k=3)
        self.assertEqual(picked[0]["frame"], 5)
        gaps = [abs(a["ms"] - b["ms"]) for a in picked for b in picked if a is not b]
        self.assertTrue(all(g >= 1500 for g in gaps))


class ObjectRuleTests(unittest.TestCase):
    def test_rider_and_bystander(self):
        bike = [800, 500, 1300, 900]
        self.assertEqual(interaction("motorcycle", bike, [900, 200, 1150, 850]), "riding")
        self.assertEqual(interaction("motorcycle", bike, [1320, 300, 1500, 900]), "with")
        self.assertIsNone(interaction("motorcycle", bike, [100, 100, 300, 500]))

    def test_phone_in_hand(self):
        person = [500, 100, 800, 900]
        self.assertEqual(interaction("cell phone", [600, 400, 640, 470], person), "holding")
        self.assertIsNone(interaction("cell phone", [900, 400, 940, 470], person))

    def test_car_occupant(self):
        car = [400, 300, 1400, 800]
        self.assertEqual(interaction("car", car, [700, 380, 900, 700]), "in car")

    def test_tie_between_two_cast_members_is_ambiguous(self):
        phone = [600, 400, 640, 470]
        self.assertIsNone(best_link("cell phone", phone, [("cast-001", [500, 100, 800, 900]),
                                                           ("cast-002", [500, 100, 800, 900])]))


def answer(slots, items, visible=True):
    return json.dumps({"target_visible": visible, "slots": slots, "items": items})


def item(slot="ear_l", seen=(2, 3), kind="jhumka", desc="gold temple jhumkas with red stones", **kw):
    return {"type": kind, "slot": slot, "metal_colour": "gold", "style_look": "temple",
            "stones_or_colours": ["red"], "description": desc, "seen_in": list(seen), "confidence": 0.9, **kw}


class JewelleryValidationTests(unittest.TestCase):
    def test_valid_answer(self):
        text = answer([{"slot": "ear_l", "status": "yes"}, {"slot": "neck", "status": "no"}], [item()])
        out = json.loads(validate_jewellery(text, ["ear_l", "neck"], 4))
        self.assertEqual(len(out["items"]), 1)

    def test_missing_slot_is_retried(self):
        with self.assertRaises(ValidationFailure):
            validate_jewellery(answer([{"slot": "ear_l", "status": "yes"}], [item()]), ["ear_l", "neck"], 4)

    def test_item_on_a_not_visible_slot_is_retried(self):
        text = answer([{"slot": "ear_l", "status": "not_visible"}], [item()])
        with self.assertRaises(ValidationFailure):
            validate_jewellery(text, ["ear_l"], 4)

    def test_seen_in_outside_the_request_is_retried(self):
        text = answer([{"slot": "ear_l", "status": "yes"}], [item(seen=(9,))])
        with self.assertRaises(ValidationFailure):
            validate_jewellery(text, ["ear_l"], 4)

    def test_yes_without_item_is_retried(self):
        with self.assertRaises(ValidationFailure):
            validate_jewellery(answer([{"slot": "ear_l", "status": "yes"}], []), ["ear_l"], 4)

    def test_vehicle_unknown_make_becomes_null(self):
        text = json.dumps({"object_visible": True, "object_type": "motorcycle", "make": "unknown",
                           "model": None, "colour": "black", "evidence": "none", "description": "black motorcycle"})
        self.assertIsNone(json.loads(validate_vehicle(text))["make"])
        with self.assertRaises(ValidationFailure):
            validate_vehicle(text.replace('"model": null', '"model": "Classic 350"'))


class KeepRuleTests(unittest.TestCase):
    crops = [{"slot": "ear_l", "frame": 10, "verifier_score": 0.05, "verifier_decoy": 0.0},
             {"slot": "ear_l", "frame": 50, "verifier_score": 0.0, "verifier_decoy": 0.0},
             {"slot": "nose", "frame": 10, "verifier_score": 0.45, "verifier_decoy": 0.1},
             {"slot": "neck", "frame": 50, "verifier_score": 0.0, "verifier_decoy": 0.0}]

    def images(self):
        return request_images(self.crops, context_frame=10)

    def test_two_frames_keep_one_frame_drops(self):
        resp = {"items": [item(seen=(2, 3)), item(slot="neck", kind="chain", desc="thin gold chain", seen=(5,))]}
        kept = keep_items(resp, self.images(), 2)
        self.assertEqual([k["type"] for k in kept], ["jhumka"])

    def test_verifier_rescues_a_single_view(self):
        resp = {"items": [item(slot="nose", kind="nath", desc="gold nath", seen=(4,))]}
        kept = keep_items(resp, self.images(), 2)
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0]["verified"])

    def test_crop_of_another_body_part_does_not_count(self):
        resp = {"items": [item(slot="neck", kind="chain", desc="gold chain", seen=(2, 5))]}   # 2 = ear crop
        self.assertEqual(keep_items(resp, self.images(), 2), [])

    def test_text_and_persistent_pieces(self):
        mangal = item(slot="neck", kind="mangalsutra", desc="black bead mangalsutra with gold pendant")
        jhumka = item()
        self.assertEqual(jewellery_text([mangal, jhumka]),
                         "gold temple jhumkas with red stones; black bead mangalsutra with gold pendant")
        per = persistent_pieces({"o1": [mangal, jhumka], "o2": [mangal], "o3": [mangal]})
        self.assertEqual([p["type"] for p in per], ["mangalsutra"])
        self.assertEqual(per[0]["outfits"], ["o1", "o2", "o3"])


class ExclusiveLinkTests(unittest.TestCase):
    def test_rider_is_not_also_with_the_parked_bikes(self):
        from c2c.objects import exclusive_links
        person = {"cast-001": [900, 200, 1150, 850]}
        links = [("a", "motorcycle", [800, 500, 1300, 900], ("cast-001", "riding")),
                 ("b", "motorcycle", [1100, 500, 1500, 900], ("cast-001", "riding")),
                 ("c", "motorcycle", [1300, 450, 1700, 900], ("cast-001", "with")),
                 ("d", "cell phone", [1000, 400, 1040, 470], ("cast-001", "holding"))]
        kept = [k for k, *_ in exclusive_links(links, person)]
        self.assertEqual(kept, ["a", "d"])


if __name__ == "__main__":
    unittest.main()


class PairedSlotTests(unittest.TestCase):
    def test_pair_listed_once_on_the_clearer_ear(self):
        text = answer([{"slot": "ear_l", "status": "yes"}, {"slot": "ear_r", "status": "yes"}], [item()])
        out = json.loads(validate_jewellery(text, ["ear_l", "ear_r"], 4))
        self.assertEqual(len(out["items"]), 1)
