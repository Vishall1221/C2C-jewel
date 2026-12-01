"""
records.py — pydantic models: scan results, cast, outfit groups, Gemini response, export row.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── Scan / cast ───────────────────────────────────────────────────────────────

class Track(Record):
    id: str
    shot_id: str
    start_ms: int
    end_ms: int
    visible_ms: int
    prominence: float
    flags: list[str] = Field(default_factory=list)


class Candidate(Record):
    id: str                      # e.g. "cast-001"
    track_ids: list[str]
    shots: int
    visible_ms: int
    portraits: list[str]         # paths relative to the run folder
    flags: list[str] = Field(default_factory=list)   # V2: e.g. "double role suspected"


class Prepared(Record):
    duration_ms: int
    shot_count: int
    sampled_frames: int
    tracks: list[Track]
    candidates: list[Candidate]


class CastSelection(Record):
    candidate_ids: list[str] = Field(default_factory=list)
    overrides: dict[str, str] = Field(default_factory=dict)


# ── Outfit groups (local) ─────────────────────────────────────────────────────

class Attachment(Record):
    id: str
    frame_index: int
    timestamp_ms: int
    path: str                    # relative to the run folder
    score: float
    sha256: str


class OutfitGroup(Record):
    id: str
    cast_id: str
    member_ids: list[str]
    images: list[Attachment]     # 1-2 TARGET-marked frames
    flags: list[str] = []        # V2: "brief" = seen only a few seconds (maybe a fragment)


# ── Gemini response (schema sent to the model) ────────────────────────────────

GarmentType = Literal[
    "saree", "blouse", "kurti", "kurta", "anarkali", "lehenga", "choli", "salwar", "churidar",
    "palazzo", "dupatta", "shawl", "jacket", "shirt", "t-shirt", "dress", "skirt", "trousers",
    "jeans", "top", "other",
]


class GarmentInfo(Record):
    type: GarmentType
    colors: list[str]                        # primary first
    fabric: str | None = None
    pattern: str | None = None
    work: str | None = None                  # zari, zardozi, embroidery, sequins ...
    sleeve: str | None = None
    neckline: str | None = None
    drape_or_fit: str | None = None
    visible_confidence: float = 0.5          # 0-1, checked after parsing


class OutfitResponse(Record):
    target_visible: bool
    garments: list[GarmentInfo]
    catalog_description: str                 # one catalogue-style description
    uncertain_aspects: list[str] = Field(default_factory=list)

    @field_validator("catalog_description")
    @classmethod
    def _text(cls, v: str) -> str:
        return " ".join(v.split())


class LabelledOutfit(OutfitResponse):
    outfit: str                              # "A", "B", ... as captioned in the request


class BatchResponse(Record):
    """Several outfits described in one request (only when outfits > requests/minute)."""
    outfits: list[LabelledOutfit]


# ── Jewellery (one Gemini request per outfit, on body-part crops) ──────────────

SlotName = Literal["ear_l", "ear_r", "nose", "forehead", "neck", "hand_l", "hand_r", "waist", "ankle_l", "ankle_r"]
SlotStatus = Literal["yes", "no", "not_visible"]
JewelleryType = Literal[
    "jhumka", "chandbali", "stud_earring", "hoop_earring", "drop_earring", "ear_cuff",
    "nath", "nose_stud", "maang_tikka", "matha_patti", "choker", "haram", "kasu_mala",
    "mangalsutra", "chain", "pendant_necklace", "beaded_necklace", "necklace_other",
    "bangle", "kada", "bracelet", "watch", "ring", "hand_harness",
    "oddiyanam", "waist_chain", "anklet", "toe_ring", "rudraksha_mala", "other",
]
StyleLook = Literal["temple", "kundan_look", "polki_look", "antique", "oxidised_look", "pearl",
                    "beaded", "diamond_look", "plain_metal", "enamel", "stone_studded", "other"]
MetalColour = Literal["gold", "silver", "rose_gold", "oxidised", "black", "multicolour", "unclear"]


class SlotAnswer(Record):
    slot: SlotName
    status: SlotStatus                       # yes = jewellery visible, no = slot visible and bare


class JewelleryItem(Record):
    type: JewelleryType
    slot: SlotName
    metal_colour: MetalColour
    style_look: StyleLook
    stones_or_colours: list[str] = Field(default_factory=list)   # e.g. ["red", "green", "pearl drops"]
    description: str                         # one short shopper phrase, e.g. "gold temple jhumka with ruby-red stones"
    seen_in: list[int]                       # image numbers (1-based) where this piece is visible
    confidence: float = 0.5

    @field_validator("description")
    @classmethod
    def _text(cls, v: str) -> str:
        return " ".join(v.split())


class JewelleryResponse(Record):
    target_visible: bool
    slots: list[SlotAnswer]
    items: list[JewelleryItem]


# Jewellery-only runs, prompt v2 (strict): watches are not jewellery; every item names the visible
# feature that makes it jewellery (shape, links, beads, stones), which the model must look for.
StrictJewelleryType = Literal[
    "jhumka", "chandbali", "stud_earring", "hoop_earring", "drop_earring", "ear_cuff",
    "nath", "nose_stud", "maang_tikka", "matha_patti", "choker", "haram", "kasu_mala",
    "mangalsutra", "chain", "pendant_necklace", "beaded_necklace", "necklace_other",
    "bangle", "kada", "bracelet", "ring", "hand_harness",
    "oddiyanam", "waist_chain", "anklet", "toe_ring", "rudraksha_mala", "other",
]


class StrictJewelleryItem(JewelleryItem):
    type: StrictJewelleryType
    evidence: str                            # what is visible: "metal loop through the earlobe", "chain links"


class StrictJewelleryResponse(Record):
    target_visible: bool
    slots: list[SlotAnswer]
    items: list[StrictJewelleryItem]


# Second look: one request per character re-asks unconfirmed pieces on crops from other frames.
class RecheckAnswer(Record):
    question: int
    status: Literal["yes", "no", "unsure"]
    seen_in: list[int] = Field(default_factory=list)   # image numbers that show the piece
    reason: str = ""


class RecheckResponse(Record):
    answers: list[RecheckAnswer]


# ── Vehicles / props (one Gemini request per de-duplicated object) ────────────

class VehicleResponse(Record):
    object_visible: bool
    object_type: Literal["car", "suv", "jeep", "motorcycle", "scooter", "bicycle", "handbag", "phone", "other"]
    make: str | None = None                  # brand; null when not readable / not sure
    model: str | None = None                 # null unless sure
    colour: str
    evidence: str                            # badge / logo / headlamp shape ... what the answer rests on
    description: str                         # one shopper phrase
    confidence: float = 0.5


# ── Export row ────────────────────────────────────────────────────────────────

class OutfitExportRow(Record):
    character_id: int = Field(strict=True, ge=1, le=3)
    timestamp: str = Field(pattern=r"^\d{2,}:[0-5]\d:[0-5]\d\.\d{3}$")
    outfit: str = Field(min_length=1)
    jewellery: str = ""                      # kept jewellery pieces, "" = none visible / not run


class ObjectExportRow(Record):
    character_id: int = Field(strict=True, ge=1, le=3)
    timestamp: str = Field(pattern=r"^\d{2,}:[0-5]\d:[0-5]\d\.\d{3}$")
    object: str
    make: str = ""
    model: str = ""
    colour: str = ""
    interaction: str = ""
    prominence: float = 0.0
    description: str = ""
