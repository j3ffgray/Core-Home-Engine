"""Animate character: a character in, an animated GLB out.

Two branches run side by side and meet at the retarget step::

    character:  [mesh] ─▶ [rig] ─▶ bonemap ─┐
    motion:     [kimodo] ─▶ [motionbricks] ─┴─▶ retarget ─▶ animated.glb

* **mesh** only when there is no GLB: a prompt (with the T-pose hint added) and/or a picture go to TRELLIS.2.
* **rig** unless the GLB already has a skin (checked in an uploaded GLB; ``character.rigged`` says so for a URI).
* **bonemap** always: it labels the skeleton's bones; a character it can't read as a humanoid fails with
  ``not_humanoid``, which cancels the motion branch.
* **kimodo** for text; it extracts key poses when MotionBricks follows. **motionbricks** when the generator
  uses it, from Kimodo's keys or from the request's own keys, timeline or primitives.
* **retarget** always, last: the motion onto the rigged character, as ``animated.glb`` (+ ``report.json``).
"""

from __future__ import annotations

import base64
import binascii
import json
import struct
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..base import UPLOAD_SCHEME, Flow, PlanError, RunContext, Step
from ..client import parse_core_uri
from .settings import AnimateSettings

GENERATORS = ("kimodo", "motionbricks", "kimodo+motionbricks")


class Character(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str | None = Field(None, description="Describe the character; the mesh service makes it (a T-pose hint "
                                                 "is added)", json_schema_extra={"x-ui": "textarea"})
    image: str | None = Field(None, description="A picture of the character (base64 or a data: URL)",
                              json_schema_extra={"x-ui": "file", "accept": "image/*"})
    glb: str | None = Field(None, description="Your own GLB (base64 or a data: URL), rigged or not",
                            json_schema_extra={"x-ui": "file", "accept": ".glb,model/gltf-binary"})
    uri: str | None = Field(None, description="A GLB by reference: core://<service>/jobs/<id>/<file>, http(s) or data:")
    rigged: bool | None = Field(None, description="Whether the GLB has a skin already (found out for an upload)")
    tpose: bool = Field(True, description="Add the T-pose hint to the prompt")
    mesh: dict[str, Any] = Field(default_factory=dict, description="More mesh options (resolution, seed, steps…)",
                                 json_schema_extra={"x-ui": "json"})
    rig: dict[str, Any] = Field(default_factory=dict, description="More rig options (seed, skinning)",
                                json_schema_extra={"x-ui": "json"})

    @model_validator(mode="after")
    def _one_source(self) -> "Character":
        sources = [bool(self.prompt or self.image), bool(self.glb), bool(self.uri)]
        if sum(sources) == 0:
            raise ValueError("give the character as a prompt, an image, a glb or a uri")
        if sum(sources) > 1:
            raise ValueError("give the character one way: prompt and/or image, or a glb, or a uri")
        return self


class Motion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | list[str] | None = Field(None, description="What the character does (Kimodo); a list makes a sequence",
                                         json_schema_extra={"x-ui": "textarea"})
    keys: str | dict[str, Any] | list[Any] | None = Field(
        "auto", description='"auto": Kimodo picks the key poses for MotionBricks. Or your own keys: a keys.json URI '
                            "or the keys themselves")
    timeline: Any = Field(None, description="A MotionBricks timeline (instead of text)", json_schema_extra={"x-ui": "json"})
    primitives: Any = Field(None, description="MotionBricks primitives (instead of text)", json_schema_extra={"x-ui": "json"})
    generator: Literal["kimodo", "motionbricks", "kimodo+motionbricks"] | None = Field(
        None, description="Default: kimodo for text, motionbricks for keys, a timeline or primitives")
    num_samples: int = Field(1, ge=1, le=8, description="Kimodo samples (the first is used)")
    seed: int | None = None
    kimodo: dict[str, Any] = Field(default_factory=dict, description="More Kimodo options",
                                   json_schema_extra={"x-ui": "json"})
    motionbricks: dict[str, Any] = Field(default_factory=dict, description="More MotionBricks options",
                                         json_schema_extra={"x-ui": "json"})

    @property
    def own_keys(self) -> bool:
        return self.keys not in (None, "", "auto")

    def resolved_generator(self) -> str:
        if self.generator:
            return self.generator
        if self.text:
            return "kimodo"
        return "motionbricks"


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_name: str = Field("animation", min_length=1, max_length=120, description="The animation's name in the GLB")
    fps: int = Field(30, ge=1, le=240)
    root_motion: bool = Field(True, description="Keep the root's travel (false: animate in place)")


class AnimateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character: Character
    motion: Motion
    output: Output = Field(default_factory=Output)
    auto_start: bool = Field(False, description="Switch on the services this needs instead of refusing")


# ---------------------------------------------------------------------------- GLB helpers


def _b64_payload(value: str) -> str:
    return value.split(",", 1)[1] if value.startswith("data:") else value


def as_data_url(value: str, mime: str = "model/gltf-binary") -> str:
    """A GLB given inline as a data: URL; references (run://, core://, http) stay as they are."""
    if value.startswith(("data:", UPLOAD_SCHEME, "core://", "http://", "https://")):
        return value
    return f"data:{mime};base64,{value}"


def glb_bytes_have_skin(data: bytes) -> bool:
    return glb_has_skin(base64.b64encode(data[:1 << 20]).decode("ascii"))


def glb_has_skin(value: str) -> bool:
    """Whether a base64 GLB (or data: URL) has a skin. Unreadable data counts as not rigged."""
    try:
        payload = _b64_payload(value)
        head = base64.b64decode(payload[:28], validate=False)  # 12-byte header + the JSON chunk header (8)
        magic, _version, _length, json_len, json_type = struct.unpack("<IIIII", head[:20])
        if magic != 0x46546C67 or json_type != 0x4E4F534A:
            return False
        need = 20 + json_len
        raw = base64.b64decode(payload[: ((need + 2) // 3) * 4], validate=False)
        doc = json.loads(raw[20:need].decode("utf-8"))
    except (binascii.Error, ValueError, struct.error, UnicodeDecodeError):
        return False
    return bool(doc.get("skins"))


def uri_is_rigged(uri: str) -> bool:
    if uri.startswith("data:"):
        return glb_has_skin(uri)
    parsed = parse_core_uri(uri)
    if parsed is None:
        return False
    service, _job, file = parsed
    return (service, file) in {("rig", "rigged.glb"), ("retarget", "animated.glb")}


def _json_ref(value: Any) -> str:
    if isinstance(value, str):
        return value
    return "data:application/json;base64," + base64.b64encode(json.dumps(value).encode("utf-8")).decode("ascii")


# ---------------------------------------------------------------------------- the flow


class AnimateCharacter(Flow):
    id = "animate-character"
    name = "Animate character"
    description = ("A character from a prompt, a picture or a GLB, animated from text, key poses, a timeline or "
                   "primitives: mesh → rig → bone labels, and Kimodo → MotionBricks, meeting at the retarget step.")
    requires = {"bonemap", "retarget"}
    optional = {"mesh", "rig", "kimodo", "motionbricks"}
    Request = AnimateRequest
    Settings = AnimateSettings
    ui = "app.html"
    fail_fast = False  # a motion failure lets the character branch finish (resume reuses it), and vice versa
    form_files = {"glb": "character.glb", "image": "character.image", "keys": "motion.keys"}

    @property
    def tpose_hint(self) -> str:
        return getattr(self.settings, "tpose_hint", None) or AnimateSettings.model_fields["tpose_hint"].default

    def intake(self, request: AnimateRequest, files: dict[str, bytes]) -> AnimateRequest:
        """Uploaded files, before they're put away in the run's folder: note whether an uploaded GLB is rigged,
        so ``plan`` (which only sees ``run://`` references) doesn't have to read it."""
        glb = files.get("character.glb")
        if glb is not None and request.character.rigged is None:
            request = request.model_copy(deep=True)
            request.character.rigged = glb_bytes_have_skin(glb)
        return request

    def cancels_siblings(self, step: Step, error: dict[str, Any]) -> bool:
        # A character that can't be read as a humanoid can never be animated: stop making motion for it.
        return error.get("code") == "not_humanoid" or super().cancels_siblings(step, error)

    def prompt_with_hint(self, prompt: str, tpose: bool = True) -> str:
        hint = self.tpose_hint
        if not tpose or not hint or "t-pose" in prompt.lower() or "t pose" in prompt.lower():
            return prompt
        return prompt.rstrip().rstrip(".") + hint

    def plan(self, request: AnimateRequest) -> list[Step]:
        request = self.parse(request)
        c, m, o = request.character, request.motion, request.output
        steps: list[Step] = []

        # -- character branch --------------------------------------------------
        if c.glb or c.uri:
            src = as_data_url(c.glb) if c.glb else c.uri
            rigged = c.rigged if c.rigged is not None else (glb_has_skin(c.glb) if c.glb else uri_is_rigged(c.uri))
            made = False
        else:
            mesh_request: dict[str, Any] = {**c.mesh}
            if c.prompt:
                mesh_request["prompt"] = self.prompt_with_hint(c.prompt, c.tpose)
            image = c.image

            def build_mesh(ctx: RunContext, req=mesh_request) -> dict[str, Any]:
                out = dict(req)
                if image:  # the mesh service takes pictures inline only
                    out["image"] = ctx.data_url(image) if image.startswith(UPLOAD_SCHEME) else image
                return out

            steps.append(Step("mesh", "mesh", build=build_mesh, outputs=["model.glb"],
                              label="Make the mesh", branch="character"))
            src, rigged, made = None, False, True

        if rigged:
            def character_glb(ctx: RunContext) -> str:
                return ctx.ref(src)  # an upload: the first service's copy once it has one
            last_character: list[str] = []
        else:
            rig_options = dict(c.rig)

            async def build_rig(ctx: RunContext) -> dict[str, Any]:
                if made:
                    return {"mesh_job": ctx.job_id("mesh"), **rig_options}
                parsed = parse_core_uri(src)
                if parsed and parsed[0] == "mesh" and parsed[2] == "model.glb":
                    return {"mesh_job": parsed[1], **rig_options}  # the rig service reads mesh jobs itself
                if src.startswith(UPLOAD_SCHEME):  # the rig service takes the GLB inline only
                    return {"glb": base64.b64encode(ctx.upload(src)).decode("ascii"),
                            "name": "character.glb", **rig_options}
                if src.startswith("data:"):
                    return {"glb": src, **rig_options}
                data = await ctx.client.fetch_uri(src)  # core:// of another service, or http(s)
                return {"glb": base64.b64encode(data).decode("ascii"), "name": src.rsplit("/", 1)[-1] or "character.glb",
                        **rig_options}

            steps.append(Step("rig", "rig", build=build_rig, after=["mesh"] if made else [],
                              outputs=["rigged.glb", "rig.json"], label="Rig", branch="character"))

            def character_glb(ctx: RunContext) -> str:
                return ctx.uri("rig", "rigged.glb")
            last_character = ["rig"]

        def build_bonemap(ctx: RunContext) -> dict[str, Any]:
            out = {"glb": character_glb(ctx)}
            if not rigged:  # the rig service's joint labels help
                out["rig_json"] = ctx.uri("rig", "rig.json")
            return out

        steps.append(Step("bonemap", "bonemap", build=build_bonemap, after=last_character,
                          outputs=["bonemap.json"], label="Label the bones", branch="character"))

        # -- motion branch -----------------------------------------------------
        generator = m.resolved_generator()
        own = [name for name, given in (("keys", m.own_keys), ("timeline", m.timeline is not None),
                                         ("primitives", m.primitives is not None)) if given]
        if len(own) > 1:
            raise PlanError(f"give MotionBricks one of keys, timeline or primitives, not {' and '.join(own)}")
        if "kimodo" in generator and not m.text:
            raise PlanError(f"the {generator} generator needs motion.text")
        if generator == "motionbricks" and not own:
            raise PlanError("MotionBricks alone needs keys, a timeline or primitives"
                            + ("; for text use kimodo or kimodo+motionbricks" if m.text else ""))
        if generator == "kimodo" and own:
            raise PlanError(f"motion.{own[0]} is for MotionBricks; use the motionbricks generator")
        if generator == "kimodo+motionbricks" and own:
            raise PlanError(f"with kimodo+motionbricks the keys come from Kimodo; drop motion.{own[0]}")
        if generator == "motionbricks" and m.text:
            raise PlanError("MotionBricks can't read text; use kimodo+motionbricks, or drop motion.text")

        motion_last = None
        if "kimodo" in generator:
            kimodo_request: dict[str, Any] = {**m.kimodo, "prompts": m.text, "num_samples": m.num_samples}
            if m.seed is not None:
                kimodo_request["seed"] = m.seed
            kimodo_request["extract_keys"] = "auto" if "motionbricks" in generator else None  # keys only for MotionBricks
            steps.append(Step("kimodo", "kimodo", build=lambda ctx, req=kimodo_request: dict(req),
                              outputs=["motion.npz", "keys.json"] if "motionbricks" in generator else ["motion.npz"],
                              label="Generate motion (Kimodo)", branch="motion"))
            motion_last = "kimodo"
        if "motionbricks" in generator:
            extra = dict(m.motionbricks)
            if m.seed is not None:
                extra.setdefault("seed", m.seed)
            if motion_last == "kimodo":
                def build_mb(ctx: RunContext) -> dict[str, Any]:
                    return {**extra, "mode": "keys", "keys": ctx.uri("kimodo", "keys.json")}
            elif own == ["keys"]:
                keys_ref = _json_ref(m.keys)

                def build_mb(ctx: RunContext) -> dict[str, Any]:
                    return {**extra, "mode": "keys", "keys": ctx.ref(keys_ref)}
            elif own == ["timeline"]:
                def build_mb(ctx: RunContext) -> dict[str, Any]:
                    return {**extra, "mode": "timeline", "timeline": m.timeline}
            else:
                def build_mb(ctx: RunContext) -> dict[str, Any]:
                    return {**extra, "mode": "primitives", "primitives": m.primitives}
            steps.append(Step("motionbricks", "motionbricks", build=build_mb,
                              after=[motion_last] if motion_last else [], outputs=["motion.npz"],
                              label="Refine motion (MotionBricks)" if motion_last else "Make motion (MotionBricks)",
                              branch="motion"))
            motion_last = "motionbricks"

        # -- where they meet -----------------------------------------------------
        def build_retarget(ctx: RunContext) -> dict[str, Any]:
            return {"glb": character_glb(ctx), "bonemap": ctx.uri("bonemap", "bonemap.json"),
                    "motion": ctx.uri(motion_last, "motion.npz"), "clip_name": o.clip_name, "fps": o.fps,
                    "root_motion": o.root_motion}

        steps.append(Step("retarget", "retarget", build=build_retarget, after=["bonemap", motion_last],
                          outputs=["animated.glb", "report.json"], label="Retarget",
                          final={"animated.glb": "animated.glb", "report.json": "report.json?"}))
        return steps


FLOW = AnimateCharacter
