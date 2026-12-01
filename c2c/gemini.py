"""
gemini.py — the Gemini outfit call (async), used by gemini_queue.run_jobs.

Normally one request per outfit. When a video has more outfits than the requests/minute
cap, export.py packs 2-3 outfits into one request (BatchPayload) so every request fits
in the first minute instead of waiting ~60 s for the window to reopen.

Rate limiting, retries, quota handling and caching live in gemini_queue.py; this
file only builds the request and validates the structured answer.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from .config import GeminiConfig, UserError, check_model
from .gemini_queue import ValidationFailure
from .records import (BatchResponse, JewelleryResponse, OutfitResponse, RecheckResponse,
                      StrictJewelleryResponse, VehicleResponse)

PROMPT_VERSION = 3
# One outfit answer normally takes 2-10 s. A hung request used to hold a worker for the
# full 120 s SDK timeout (cold-1: first answer only after 174 s); retry sooner instead.
ATTEMPT_TIMEOUT_MS = 45_000

SYSTEM_PROMPT = """\
You are a fashion cataloguer for Indian ethnic wear and western wear.
Describe ONLY the clothing worn by the person inside the thin green box labelled TARGET.
Ignore every other person, footwear, jewellery, bags, watches, lanyards and other accessories.

Rules:
- Name garments with the right Indian terms when they apply (saree, pallu, blouse, dupatta,
  anarkali, kurti, kurta, churidar, salwar, palazzo, lehenga, choli).
- Report colours the way a shopper would say them (e.g. "emerald green", "mustard yellow").
- If two images are given they show the SAME outfit; merge their details into one description.
- Never guess hidden parts. Put anything you cannot see clearly in uncertain_aspects.
- If the TARGET person is not clearly visible, set target_visible to false and return no garments.
- catalog_description: one concise catalogue-style description (at most 60 words),
  garment by garment, most visible first, mentioning colour, fabric/pattern, work/embroidery,
  sleeves and neckline when visible.
Return only the JSON that matches the schema.
"""

USER_PROMPT = "Describe the TARGET person's outfit using the schema."

BATCH_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "If two images are given they show the SAME outfit; merge their details into one description.",
    "This request holds several SEPARATE outfits, labelled OUTFIT A, OUTFIT B, ... in the captions.\n"
    "  Each outfit has one or two images of one person; in each image that person is inside the thin\n"
    "  green box labelled TARGET. Images of the same outfit show the SAME outfit: merge their details.\n"
    "  Describe every outfit on its own; never carry a garment, colour or detail from one outfit\n"
    "  to another, even when the person looks the same. Give every outfit the same full detail\n"
    "  (each layer, print, collar, tie, fabric, border) you would give it if it were alone.",
).replace("Return only the JSON that matches the schema.",
          "Return one entry per outfit (field outfit = its letter) and only the JSON that matches the schema.")


JEWELLERY_PROMPT_VERSION = 1
JEWELLERY_PROMPT = """\
You are a jewellery cataloguer for Indian and western jewellery seen in films.
The person to describe is the TARGET person. Image 1 is the whole frame with the TARGET person
inside a thin green box. Every other image is a close-up crop of ONE body part of the TARGET person;
its caption names the body part ("slot"). Crops of the same slot come from different moments of
the SAME outfit.

Answer every slot listed in the request:
- status "yes": jewellery is clearly visible on that body part in at least one of its images.
- status "no": the body part is clearly visible and has no jewellery.
- status "not_visible": the body part is hidden (hair, dupatta, pallu, hand behind the back), blurred,
  turned away, too dark or too small to tell. When in doubt, answer not_visible. Never guess.
Then list each visible piece once in items (one item per piece; a pair of earrings = one item on
the ear slot where it is clearest; a stack of bangles = one item):
- use Indian terms when they fit: jhumka (bell-shaped hanging earring), chandbali (crescent earring),
  nath (nose ring), maang_tikka (pendant on the hair parting), matha_patti (head chain along the
  hairline), haram (long necklace), kasu_mala (coin necklace), mangalsutra (black-bead chain),
  kada (thick rigid bangle), oddiyanam (waist belt);
- describe the LOOK, not the material: metal_colour is the colour you see (gold-coloured =
  gold); style_look e.g. temple, kundan_look, polki_look; never claim real gold, diamond or silver;
- seen_in: the image numbers where this piece is visible (never an image of another slot);
- description: one short shopper phrase (at most 15 words), e.g. "gold temple jhumkas with
  red stones and pearl drops";
- ignore fabric work (zari, sequins, embroidery, mirror work), hair clips, flowers, bindis,
  lanyards, ID cards, bag straps and anything worn by other people.
If the TARGET person is not visible in image 1, set target_visible to false and list no items.
Return only the JSON that matches the schema.
"""

# v2 (jewellery-only runs): precision first. Lists what is NOT jewellery and makes every item
# name the visible feature that makes it jewellery.
JEWELLERY_PROMPT_V2 = """\
You check film frames for JEWELLERY worn by one person (the TARGET person) for a shopping
catalogue. A wrong "yes" is a serious error; missing a tiny piece is acceptable.
Image 1 (and image 2 when present) is a whole frame with the TARGET person inside a thin green box.
Every other image is a close-up crop of ONE body part of the TARGET person; its caption names the
body part ("slot"). Crops of the same slot come from different moments of the same scene.

Jewellery means ONLY: earrings of any kind (jhumka, chandbali, studs, hoops, drops, ear cuffs),
nose rings and nose studs, maang tikka and matha patti, necklaces, chains, pendants, haram,
choker, mangalsutra, bead necklaces, bangles, kada, bracelets, finger rings, hand harness,
waist belts and waist chains (oddiyanam), anklets and toe rings.
NOT jewellery (never list these, and treat the body part as if they were not there): wrist
watches, sacred or black threads, rubber or fabric bands, hair clips, hair pins, hair bands,
flowers (gajra), bindi, tilak, kumkum, mehndi, tattoos, spectacles, sunglasses, earphones,
microphones, lanyards, ID cards, bag or dress straps, buttons, hooks, zips, collars, fabric
borders, zari, sequins, embroidery, mirror work, printed patterns, light reflections, skin folds,
hair strands, and anything worn by other people.

Answer every slot listed in the request:
- "yes": a jewellery piece is clearly visible on that body part in at least one of its images.
  Before saying yes, check that (1) it has the shape of a jewellery piece (ring, loop, hanging
  drop, chain links, beads, stones in a setting, a rigid band around the wrist), (2) it sits on
  the skin, ear, nose or neck, not printed or stitched on the clothing, and (3) it belongs to the
  TARGET person. If it could be fabric work, a thread, hair, a strap or a watch, the answer is no.
- "no": the body part is clearly visible and has no jewellery.
- "not_visible": the body part is hidden, blurred, turned away, too dark or too small to tell.
Then list each visible piece once in items (a pair of earrings = one item on the ear slot where it
is clearest; a stack of bangles = one item):
- type: use Indian terms when they fit (jhumka = bell-shaped hanging earring, chandbali =
  crescent earring, nath = nose ring, maang_tikka = pendant on the hair parting, haram = long
  necklace, kasu_mala = coin necklace, mangalsutra = black-bead chain, kada = thick rigid bangle,
  oddiyanam = waist belt);
- evidence: the visible feature that makes it jewellery (e.g. "metal loop through the earlobe",
  "fine chain links around the neck", "rigid metal band on the wrist");
- metal_colour is the colour you see; style_look e.g. temple, kundan_look; never claim real gold,
  diamond or silver;
- seen_in: the image numbers where this piece is visible (never an image of another slot);
- description: one short shopper phrase (at most 15 words).
If the TARGET person is not visible in the whole-frame image, set target_visible to false and list
no items. Return only the JSON that matches the schema.
"""

RECHECK_PROMPT_VERSION = 1
RECHECK_PROMPT = """\
You double-check jewellery that another model reported for one film character (the TARGET person).
Each QUESTION names one jewellery piece on one body part and the images to check: close-up crops of
that body part from OTHER moments of the same scene than the one where it was first seen.
For each question answer:
- "yes": the described piece (or clearly the same piece) is visible in at least one listed image;
  give those image numbers in seen_in.
- "no": the body part is clearly visible and the piece is not there, or what is there is not
  jewellery (fabric work, zari, sequins, thread, hair, strap, button, watch, reflection).
- "unsure": the images are too blurred, hidden or small to tell.
Answer yes only when you can actually see the piece. reason: a few words.
Return one answer per question and only the JSON that matches the schema.
"""

VEHICLE_PROMPT_VERSION = 1
VEHICLE_CANDIDATES = (
    "Motorcycles/scooters: Royal Enfield (Bullet 350, Classic 350, Hunter 350, Meteor 350, Himalayan, "
    "Interceptor 650, Continental GT), Bajaj (Pulsar, Avenger, Dominar, Platina, Chetak), KTM (Duke 200/390, "
    "RC 200/390, Adventure), Yamaha (RX100, R15, FZ, MT-15, Fascino, Ray ZR), Jawa (42, Perak), Yezdi, Hero "
    "(Splendor, Passion, HF Deluxe, Glamour, Xpulse, Pleasure, Maestro), TVS (Apache, Jupiter, Ntorq, XL100, "
    "Ronin), Honda (Activa, Dio, Shine, Unicorn, CB350, Hornet), Suzuki (Access, Gixxer, Hayabusa), Kawasaki "
    "(Ninja), Harley-Davidson, BMW Motorrad, Ducati, Triumph. "
    "Cars/SUVs: Mahindra (Thar, Scorpio, Scorpio-N, Bolero, XUV700, XUV300), Toyota (Fortuner, Innova, "
    "Innova Crysta, Land Cruiser, Hilux, Camry), Maruti Suzuki (Swift, Alto, WagonR, Dzire, Ertiga, Brezza, "
    "Gypsy, Omni, Baleno, Ciaz, Jimny), Hyundai (Creta, i20, Verna, Venue, Santro), Tata (Nexon, Harrier, "
    "Safari, Sumo, Indica, Nano), Kia (Seltos, Sonet), Honda (City), Hindustan Ambassador, Premier Padmini, "
    "Willys Jeep, Force Gurkha, Mercedes-Benz (G-Class, S-Class, E-Class), BMW, Audi, Range Rover, Land "
    "Rover Defender, Jaguar, Porsche, Lamborghini, Ford (Mustang, Endeavour), Jeep (Compass, Wrangler)."
)
VEHICLE_PROMPT = """\
You identify vehicles and carried items in film frames for a shopping catalogue.
The images show ONE object (described in the request) next to or used by a character; image 1 is
the clearest close crop, later images are other moments of the same object.
- object_type: what it is. For two-wheelers tell motorcycle from scooter from bicycle.
- make / model: only when the badge, logo, name plate or unmistakable design shows it. A list of
  vehicles common in Indian films is given below to help you recognise them; it is NOT a list you
  must choose from. If you are not sure of the model, give the make only and set model to null.
  If you are not sure of the make, set both to null. Never give a model year.
- evidence: what you saw that supports make/model (e.g. "Royal Enfield tank badge, round headlamp").
- colour: as a shopper would say it.
- description: one short shopper phrase (at most 15 words).
- If the object is not visible or is something else, set object_visible to false.
Ignore number plates (do not read or repeat them).
Return only the JSON that matches the schema.

Vehicles common in Indian films: """ + VEHICLE_CANDIDATES + "\n"


@dataclass
class JewelleryPayload:
    """One outfit's jewellery request: images = (caption, bytes, mime, resolution)."""
    outfit_id: str
    slots: list[str]
    images: list[tuple[str, bytes, str, str]]
    kind: str = "jewellery"
    prompt: str = "v1"                       # v1 = JEWELLERY_PROMPT, v2 = JEWELLERY_PROMPT_V2 (strict)
    thinking: str = "HIGH"                   # HIGH (default) | LOW


@dataclass
class RecheckPayload:
    """Second look for one character: questions = (number, body part, description, type, image numbers)."""
    character: str
    questions: list[tuple[int, str, str, str, list[int]]]
    images: list[tuple[str, bytes, str, str]]
    kind: str = "recheck"


@dataclass
class VehiclePayload:
    object_id: str
    hint: str                                   # e.g. "motorcycle ridden by the TARGET person"
    images: list[tuple[str, bytes, str, str]]
    kind: str = "vehicle"


@dataclass
class BatchPayload:
    """Several outfits in one request: labels[i] belongs to outfit_ids[i]."""
    labels: list[str]
    outfit_ids: list[str]
    images: list[tuple[str, bytes]]          # (caption naming the OUTFIT letter, jpeg)

    @property
    def batch_prompt(self) -> str:
        return f"Describe each TARGET person's outfit ({', '.join('OUTFIT ' + x for x in self.labels)}) using the schema."


def media_request_key(model: str, payload) -> str:
    """Cache key for jewellery / vehicle requests (outfit keys are unchanged: request_key)."""
    h = hashlib.sha1()
    if payload.kind == "jewellery" and payload.prompt == "v2":
        h.update(f"{model}|jewellery|v2|{JEWELLERY_PROMPT_V2}".encode())
        h.update(str(StrictJewelleryResponse.model_json_schema()).encode())
        h.update(",".join(payload.slots).encode())
        if payload.thinking != "HIGH":
            h.update(f"|thinking={payload.thinking}".encode())
    elif payload.kind == "jewellery":                 # unchanged: v1 answers stay cached
        h.update(f"{model}|jewellery|v{JEWELLERY_PROMPT_VERSION}|{JEWELLERY_PROMPT}".encode())
        h.update(str(JewelleryResponse.model_json_schema()).encode())
        h.update(",".join(payload.slots).encode())
        if payload.thinking != "HIGH":
            h.update(f"|thinking={payload.thinking}".encode())
    elif payload.kind == "recheck":
        h.update(f"{model}|recheck|v{RECHECK_PROMPT_VERSION}|{RECHECK_PROMPT}".encode())
        h.update(str(RecheckResponse.model_json_schema()).encode())
        h.update(repr(payload.questions).encode())
    else:
        h.update(f"{model}|vehicle|v{VEHICLE_PROMPT_VERSION}|{VEHICLE_PROMPT}|{payload.hint}".encode())
        h.update(str(VehicleResponse.model_json_schema()).encode())
    for caption, data, mime, res in payload.images:
        h.update(f"{caption}|{mime}|{res}".encode())
        h.update(hashlib.sha1(data).digest())
    return h.hexdigest()


def request_key(model: str, images: list[tuple[str, bytes]], *, batch: bool = False) -> str:
    h = hashlib.sha1()
    prompt, schema = (BATCH_SYSTEM_PROMPT, BatchResponse) if batch else (SYSTEM_PROMPT, OutfitResponse)
    h.update(f"{model}|v{PROMPT_VERSION}|{prompt}".encode())
    h.update(str(schema.model_json_schema()).encode())
    for caption, data in images:
        h.update(caption.encode())
        h.update(hashlib.sha1(data).digest())
    return h.hexdigest()


class GeminiCaller:
    """Callable `await caller(job, repair_hint) -> validated JSON text`."""

    def __init__(self, config: GeminiConfig):
        check_model(config.model)
        vertex = getattr(config, "backend", "api_key") == "vertex"
        if vertex and not config.project:
            raise UserError('GEMINI_BACKEND = "vertex" needs GCP_PROJECT (your Google Cloud project id) in config.toml.')
        if not vertex and not config.api_key:
            raise UserError("Set GEMINI_API_KEY in the environment / .env, or use Vertex AI: "
                            'GEMINI_BACKEND = "vertex" and GCP_PROJECT in config.toml.')
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise UserError("Install google-genai (pip install -r requirements.txt).") from exc
        self._types = types
        self.model = config.model
        retry = types.HttpRetryOptions(attempts=1)        # retries are ours (honour retryDelay)
        if vertex:
            # Vertex AI: no API key. Credentials = Application Default Credentials
            # (`gcloud auth application-default login`, or a service account on a server).
            self.client = genai.Client(
                vertexai=True, project=config.project, location=config.location or "global",
                http_options=types.HttpOptions(timeout=ATTEMPT_TIMEOUT_MS, retry_options=retry))
        else:
            self.client = genai.Client(
                api_key=config.api_key,
                http_options=types.HttpOptions(api_version="v1beta", timeout=ATTEMPT_TIMEOUT_MS,
                                               retry_options=retry))
        self.schema = OutfitResponse.model_json_schema()
        self.batch_schema = BatchResponse.model_json_schema()
        self.input_tokens = 0
        self.output_tokens = 0
        self.gemini_call_s = 0.0        # summed latency of answered calls
        self.gemini_call_max_s = 0.0

    async def _media_call(self, job, repair: str | None) -> str:
        """Jewellery / vehicle request: per-image media resolution, thinking on (accuracy first)."""
        types = self._types
        p = job.payload
        jewellery = p.kind == "jewellery"
        strict = jewellery and p.prompt == "v2"
        if jewellery:
            names = ", ".join(p.slots)
            intro = f"Answer these slots: {names}. Describe the TARGET person's jewellery using the schema."
            system, schema = ((JEWELLERY_PROMPT_V2, StrictJewelleryResponse) if strict
                              else (JEWELLERY_PROMPT, JewelleryResponse))
        elif p.kind == "recheck":
            lines = [f"QUESTION {q}: is this piece on the TARGET person's {part}: \"{desc}\" ({kind})? "
                     f"Check images {', '.join(map(str, nums))}." for q, part, desc, kind, nums in p.questions]
            intro = "Answer every question using the schema.\n" + "\n".join(lines)
            system, schema = RECHECK_PROMPT, RecheckResponse
        else:
            intro = f"The object is: {p.hint}. Identify it using the schema."
            system, schema = VEHICLE_PROMPT, VehicleResponse
        parts = [types.Part.from_text(text=intro)]
        if repair:
            parts.append(types.Part.from_text(
                text=f"Your previous answer failed validation: {repair[:400]}. Answer again, fixing that."))
        for caption, data, mime, res in p.images:
            parts.append(types.Part.from_text(text=caption))
            parts.append(types.Part(inline_data=types.Blob(data=data, mime_type=mime),
                                    media_resolution=types.PartMediaResolution(level=res)))
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=getattr(p, "thinking", "HIGH")),
            max_output_tokens=32768,          # thinking tokens count here: 8192 cut answers off
        )
        started = time.perf_counter()
        response = await self.client.aio.models.generate_content(
            model=self.model, contents=[types.Content(role="user", parts=parts)], config=config)
        took = time.perf_counter() - started
        self.gemini_call_s += took
        self.gemini_call_max_s = max(self.gemini_call_max_s, took)
        usage = getattr(response, "usage_metadata", None)
        if usage:
            self.input_tokens += usage.prompt_token_count or 0
            self.output_tokens += (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        text = getattr(response, "text", None)
        if not text:
            raise ValidationFailure("empty response")
        if jewellery:
            return validate_jewellery(text, p.slots, len(p.images), schema)
        if p.kind == "recheck":
            return validate_recheck(text, p.questions, len(p.images))
        return validate_vehicle(text)

    async def __call__(self, job, repair: str | None = None) -> str:
        if getattr(job.payload, "kind", None) in ("jewellery", "vehicle", "recheck"):
            return await self._media_call(job, repair)
        types = self._types
        batch = job.payload if isinstance(job.payload, BatchPayload) else None
        images = batch.images if batch else job.payload
        parts = [types.Part.from_text(text=batch.batch_prompt if batch else USER_PROMPT)]
        if repair:
            parts.append(types.Part.from_text(
                text=f"Your previous answer failed validation: {repair[:400]}. Answer again, fixing that."))
        for caption, data in images:
            parts.append(types.Part.from_text(text=caption))
            parts.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))
        config = types.GenerateContentConfig(
            system_instruction=BATCH_SYSTEM_PROMPT if batch else SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=self.batch_schema if batch else self.schema,
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            media_resolution="MEDIA_RESOLUTION_HIGH",
            max_output_tokens=2048 * (len(batch.labels) if batch else 1),
        )
        started = time.perf_counter()
        response = await self.client.aio.models.generate_content(
            model=self.model, contents=[types.Content(role="user", parts=parts)], config=config)
        took = time.perf_counter() - started
        self.gemini_call_s += took
        self.gemini_call_max_s = max(self.gemini_call_max_s, took)
        usage = getattr(response, "usage_metadata", None)
        if usage:
            self.input_tokens += usage.prompt_token_count or 0
            self.output_tokens += (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        text = getattr(response, "text", None)
        if not text:
            raise ValidationFailure("empty response")
        return validate_batch(text, batch.labels) if batch else validate_response(text)


def _check(parsed, where: str = "") -> None:
    if parsed.target_visible and not parsed.garments:
        raise ValidationFailure(f"{where}target_visible is true but garments is empty")
    if parsed.target_visible and not parsed.catalog_description:
        raise ValidationFailure(f"{where}catalog_description is empty")
    for g in parsed.garments:
        g.visible_confidence = min(1.0, max(0.0, g.visible_confidence))


def validate_batch(text: str, labels: list[str]) -> str:
    """Batch answer: exactly one valid entry per OUTFIT letter, returned in label order."""
    from pydantic import ValidationError
    try:
        parsed = BatchResponse.model_validate_json(text)
    except ValidationError as exc:
        raise ValidationFailure(str(exc)[:600]) from exc
    got = {}
    for item in parsed.outfits:
        label = item.outfit.strip().upper().removeprefix("OUTFIT").strip()
        if label in got:
            raise ValidationFailure(f"OUTFIT {label} appears twice")
        item.outfit = label
        got[label] = item
    if sorted(got) != sorted(labels):
        raise ValidationFailure(f"expected exactly one entry for each of {labels}, got {sorted(got)}")
    for label in labels:
        _check(got[label], f"OUTFIT {label}: ")
    return BatchResponse(outfits=[got[x] for x in labels]).model_dump_json()


def split_batch(response_json: str) -> dict[str, str]:
    """label -> OutfitResponse JSON (what a single-outfit request would have returned)."""
    parsed = BatchResponse.model_validate_json(response_json)
    return {o.outfit: OutfitResponse(**o.model_dump(exclude={"outfit"})).model_dump_json()
            for o in parsed.outfits}


def validate_response(text: str) -> str:
    """Parse + sanity-check; returns normalised JSON. Raises ValidationFailure for the retry loop."""
    from pydantic import ValidationError
    try:
        parsed = OutfitResponse.model_validate_json(text)
    except ValidationError as exc:
        raise ValidationFailure(str(exc)[:600]) from exc
    _check(parsed)
    return parsed.model_dump_json()


_TWIN = {"ear_l": "ear_r", "ear_r": "ear_l", "hand_l": "hand_r", "hand_r": "hand_l",
         "ankle_l": "ankle_r", "ankle_r": "ankle_l"}


def validate_jewellery(text: str, slots: list[str], n_images: int, schema=JewelleryResponse) -> str:
    """Every requested slot answered once; items only on "yes" slots; seen_in inside the request."""
    from pydantic import ValidationError
    try:
        parsed = schema.model_validate_json(text)
    except ValidationError as exc:
        raise ValidationFailure(str(exc)[:600]) from exc
    status = {}
    for a in parsed.slots:
        if a.slot in status:
            raise ValidationFailure(f"slot {a.slot} answered twice")
        status[a.slot] = a.status
    missing = [x for x in slots if x not in status]
    if parsed.target_visible and missing:
        raise ValidationFailure(f"slots not answered: {missing}")
    parsed.slots = [a for a in parsed.slots if a.slot in slots]
    for it in parsed.items:
        if it.slot not in slots:
            raise ValidationFailure(f"item {it.type} is on slot {it.slot}, which was not asked")
        if status.get(it.slot) != "yes":
            raise ValidationFailure(f"item {it.type} on slot {it.slot} but that slot's status is "
                                    f"{status.get(it.slot)}; set the status to yes or drop the item")
        bad = [i for i in it.seen_in if not 1 <= i <= n_images]
        if bad or not it.seen_in:
            raise ValidationFailure(f"item {it.type}: seen_in must list image numbers 1-{n_images}")
        it.confidence = min(1.0, max(0.0, it.confidence))
    for x, st in status.items():
        # a pair (earrings, anklets) is listed once, on the side where it is clearest
        twin = _TWIN.get(x)
        if st == "yes" and not any(it.slot in (x, twin) for it in parsed.items):
            raise ValidationFailure(f"slot {x} is yes but no item is listed on it (or on {twin})" if twin
                                    else f"slot {x} is yes but no item is listed on it")
    if not parsed.target_visible:
        parsed.items = []
    return parsed.model_dump_json()


def validate_vehicle(text: str) -> str:
    from pydantic import ValidationError
    try:
        parsed = VehicleResponse.model_validate_json(text)
    except ValidationError as exc:
        raise ValidationFailure(str(exc)[:600]) from exc
    for name in ("make", "model"):
        v = getattr(parsed, name)
        if v is not None and (not v.strip() or v.strip().lower() in ("unknown", "null", "none", "n/a")):
            setattr(parsed, name, None)
    if parsed.model and not parsed.make:
        raise ValidationFailure("model given without make; give the make or set model to null")
    parsed.confidence = min(1.0, max(0.0, parsed.confidence))
    return parsed.model_dump_json()


def validate_recheck(text: str, questions: list, n_images: int) -> str:
    """One answer per question; a "yes" must name an image that belongs to that question."""
    from pydantic import ValidationError
    try:
        parsed = RecheckResponse.model_validate_json(text)
    except ValidationError as exc:
        raise ValidationFailure(str(exc)[:600]) from exc
    allowed = {q: set(nums) for q, _part, _desc, _kind, nums in questions}
    got = {}
    for a in parsed.answers:
        if a.question not in allowed:
            raise ValidationFailure(f"answer for unknown question {a.question}")
        if a.question in got:
            raise ValidationFailure(f"question {a.question} answered twice")
        if a.status == "yes":
            a.seen_in = [i for i in a.seen_in if i in allowed[a.question]]
            if not a.seen_in:
                raise ValidationFailure(f"question {a.question} is yes: seen_in must list its images "
                                        f"{sorted(allowed[a.question])}")
        got[a.question] = a
    missing = sorted(set(allowed) - set(got))
    if missing:
        raise ValidationFailure(f"questions not answered: {missing}")
    return parsed.model_dump_json()
