"""Bone labelling jobs: a rigged GLB in, ``bonemap.json`` (core-bonemap v1) and ``report.json`` out.

Stages: ``read`` (the GLB's skeleton: bone names, tree, world rest positions, the rig service's
``core_rig`` extras, a VRM humanoid list), ``label`` (``label.analyze_skeleton``), ``export``.

Inputs: ``glb`` (required: upload, ``core://``, http(s) or data: URL), ``rig_json`` (optional: the rig
service's rig.json, when the GLB doesn't carry it), and params ``bone_map`` (an override for this job),
``use_overrides`` (default true: apply the override saved for this skeleton under
``<dir>/overrides/<skeleton_hash>.json``) and ``min_confidence``.

The GLB, rig_json and bone_map are checked when the job is submitted: a file that isn't a GLB
(``bad_glb``), has no skin (``no_skeleton``) or a bone_map that doesn't fit it (``bad_bone_map``) is
refused with 400 straight away. A skeleton that isn't a humanoid fails the job with ``not_humanoid`` (422); ``report.json`` is still
written (its ``bones`` list is what a person needs to build an override by hand). A humanoid map
under ``min_confidence`` is written and the job succeeds, with ``needs_review`` set in report.json and
the job's stats.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..errors import ChsError, InputError
from ..jobs import Job, JobContext, JobEngine
from ..motion.formats import FormatError, load_bonemap, save_bonemap, skeleton_hash
from ..rig.glb import GlbError
from . import glbskel
from .label import Tree, analyze_skeleton, normalize_override
from .settings import BonemapSettings

HASH = re.compile(r"^[0-9a-f]{8,64}$")


class NotHumanoid(ChsError):
    status_code = 422
    code = "not_humanoid"


class BadGlb(InputError):
    code = "bad_glb"


class NoSkeleton(InputError):
    code = "no_skeleton"


class BadBoneMap(InputError):
    code = "bad_bone_map"


class OverrideNotFound(ChsError):
    status_code = 404
    code = "override_not_found"


class BonemapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    glb: str | None = Field(None, description="The rigged GLB: core://<service>/jobs/<id>/<file>, an http(s) URL or a "
                                              "data: URL (or upload it as the 'glb' file of /jobs/form)")
    rig_json: str | None = Field(None, description="Optional rig.json from the rig service, when the GLB doesn't carry "
                                                   "it (the rig service embeds it as the Rig node's extras.core_rig)")
    bone_map: dict[str, Any] | None = Field(None, description="Override for this job: a core-bonemap, or "
                                            "{soma_joint: [bone names]} for just the joints to fix")
    use_overrides: bool = Field(True, description="Apply the override saved for this skeleton (PUT /v1/bonemap/overrides/{hash})")
    min_confidence: float | None = Field(None, ge=0, le=1, description="Below this the map is flagged for review "
                                                                         "(default CHS_BONEMAP_MIN_CONFIDENCE)")
    name: str | None = Field(None, max_length=200, description="A label for the job (shown in the console)")


class BonemapEngine(JobEngine):
    service_id = "bonemap"
    files = {"bonemap.json": "application/json", "report.json": "application/json"}
    main_file = "bonemap.json"
    file_inputs = {"glb": "the rigged character (binary glTF with a skin)",
                   "rig_json": "the rig service's rig.json (optional: joint labels)"}
    optional_inputs = frozenset({"rig_json"})
    outputs = {"bonemap.json": "core-bonemap", "report.json": "core-bonemap-report"}
    request_model = BonemapRequest
    stages = ("read", "label", "export")

    def __init__(self, settings: Any, app: Any, bm: BonemapSettings) -> None:
        super().__init__(settings, app, root=bm.path(settings.data_dir), keep_jobs=bm.keep_jobs, max_queue=bm.max_queue,
                         job_timeout_s=bm.job_timeout_s, concurrency=2)
        self.bm = bm
        self.max_input_bytes = int(bm.max_upload_mb * 1024 * 1024)
        self.overrides_dir = self.root / "overrides"

    # -- overrides ------------------------------------------------------------------

    def _override_path(self, skel_hash: str) -> Path:
        if not isinstance(skel_hash, str) or not HASH.match(skel_hash):
            raise InputError(f"{skel_hash!r} isn't a skeleton hash (hex, as in a bonemap's skeleton_hash)")
        return self.overrides_dir / f"{skel_hash}.json"

    def get_override(self, skel_hash: str) -> dict[str, Any]:
        path = self._override_path(skel_hash)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise OverrideNotFound(f"no override saved for skeleton {skel_hash}") from None
        except (OSError, ValueError) as exc:
            raise OverrideNotFound(f"the override for {skel_hash} can't be read: {exc}") from None

    def put_override(self, skel_hash: str, body: Any) -> dict[str, Any]:
        path = self._override_path(skel_hash)
        if not isinstance(body, dict):
            raise InputError("send a core-bonemap, or {\"map\": {soma_joint: [bone names]}}")
        if body.get("skeleton_hash") not in (None, skel_hash):
            raise InputError(f"the body is for skeleton {body['skeleton_hash']}, not {skel_hash}")
        try:
            m, complete = normalize_override(body)
        except FormatError as exc:
            raise InputError(str(exc)) from None
        if not m:
            raise InputError("the override maps no joints")
        doc = {"format": "core-bonemap-override", "version": 1, "skeleton_hash": skel_hash,
               "map": {j: b for j, b in m.items()}, "complete": complete, "updated": time.time()}
        if isinstance(body.get("note"), str):
            doc["note"] = body["note"][:500]
        if isinstance(body.get("source"), dict):
            doc["source"] = body["source"]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        self.log.info("override saved for skeleton %s (%d joints)", skel_hash, len(m))
        return doc

    def delete_override(self, skel_hash: str) -> None:
        path = self._override_path(skel_hash)
        if not path.exists():
            raise OverrideNotFound(f"no override saved for skeleton {skel_hash}")
        path.unlink()

    def list_overrides(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.overrides_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({"skeleton_hash": p.stem, "joints": len(d.get("map") or {}), "complete": bool(d.get("complete")),
                        "updated": d.get("updated"), "note": d.get("note")})
        return out

    # -- the job --------------------------------------------------------------------

    @staticmethod
    def _read(d: Path, job: Job) -> tuple[glbskel.Skeleton, dict[str, Any] | None, str | None]:
        """(skeleton, rig.json, where the labels came from) of a job's inputs; InputError when they're unusable."""
        try:
            sk = glbskel.read_skeleton((d / job.inputs["glb"]).read_bytes())
        except glbskel.NoSkeleton as exc:
            raise NoSkeleton(str(exc)) from None
        except GlbError as exc:
            raise BadGlb(str(exc)) from None
        try:
            Tree(sk.names, sk.parents, sk.positions)
        except FormatError as exc:
            raise BadGlb(f"the skeleton can't be used: {exc}") from None
        if len(set(sk.names)) != len(sk.names):
            dup = sorted({n for n in sk.names if sk.names.count(n) > 1})
            raise BadGlb(f"bone names must be unique; repeated: {', '.join(dup[:5])}")
        rig_doc, rig_source = sk.rig_doc, "glb extras.core_rig" if sk.rig_doc else None
        if "rig_json" in job.inputs:
            try:
                rig_doc = json.loads((d / job.inputs["rig_json"]).read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                raise InputError(f"rig_json isn't JSON: {exc}") from None
            if not isinstance(rig_doc, dict) or rig_doc.get("format") != "core-rig":
                raise InputError("rig_json must be the rig service's rig.json (format core-rig)")
            rig_source = "rig_json input"
        return sk, rig_doc, rig_source

    async def accept(self, job: Job) -> None:
        """Refuse at submit what can't work: not a GLB, no skin, a bone_map that doesn't fit the skeleton."""
        d = self.job_dir(job)

        def check() -> None:
            sk, _, _ = self._read(d, job)
            if job.params.get("bone_map") is not None:
                try:
                    over, _ = normalize_override(job.params["bone_map"])
                except FormatError as exc:
                    raise BadBoneMap(str(exc)) from None
                names = set(sk.names)
                for joint, bones in over.items():
                    missing = [b for b in bones if b not in names]
                    if missing:
                        raise BadBoneMap(f"bone_map maps {joint} to {missing[0]!r}, which isn't a bone of this GLB")

        await asyncio.to_thread(check)
        for name in self.file_inputs:  # don't keep a megabyte data: URL in job.json
            v = job.params.get(name)
            if isinstance(v, str) and v.startswith("data:"):
                job.params[name] = v.split(",", 1)[0] + ",…"

    async def run(self, ctx: JobContext) -> None:
        params = ctx.params
        t0 = time.perf_counter()
        ctx.stage("read", 0.05)
        sk, rig_doc, rig_source = await asyncio.to_thread(self._read, ctx.dir, ctx.job)
        ctx.job.timings["read_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        ctx.check_cancelled()

        ctx.stage("label", 0.4)
        t1 = time.perf_counter()
        skel_hash = skeleton_hash(sk.names, sk.parents)
        override, override_from, override_note = params.get("bone_map"), "request" if params.get("bone_map") else None, None
        if override is None and params.get("use_overrides", True):
            try:
                override = self.get_override(skel_hash)
                override_from = "saved"
            except OverrideNotFound:
                override = None
        source = {"glb": params.get("glb") if isinstance(params.get("glb"), str) and not str(params.get("glb")).startswith("data:")
                  else Path(ctx.job.inputs.get("glb", "glb")).name, "job": ctx.job.id, "bones": len(sk.names),
                  "rig_labels": rig_source, "override": override_from}
        if params.get("name"):
            source["name"] = params["name"]

        def label(ov: Any):
            return analyze_skeleton(sk.names, sk.parents, sk.positions, rig_doc=rig_doc, bone_map_override=ov,
                                    humanoid=sk.humanoid, bounds=sk.bounds)

        try:
            lab = await asyncio.to_thread(label, override)
        except FormatError as exc:
            if override_from != "saved":
                raise BadBoneMap(str(exc)) from None
            override_note = f"the saved override for this skeleton doesn't fit it any more and was ignored: {exc}"
            source["override"] = None
            try:
                lab = await asyncio.to_thread(label, None)
            except FormatError as exc2:
                raise BadGlb(str(exc2)) from None
        if override_note:
            lab.notes.append(override_note)
        lab.notes[0:0] = sk.notes
        ctx.job.timings["label_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        ctx.check_cancelled()

        ctx.stage("export", 0.8)
        t2 = time.perf_counter()
        min_conf = params.get("min_confidence")
        min_conf = self.bm.min_confidence if min_conf is None else float(min_conf)
        needs_review = (not lab.is_humanoid) or lab.confidence < min_conf
        if lab.is_humanoid and needs_review:
            lab.notes.append(f"low confidence ({lab.confidence:.2f} < {min_conf:.2f}): check the map before using it")
        doc = lab.doc(skeleton_hash=skel_hash, source=source)
        report = {
            "format": "core-bonemap-report", "version": 1, "skeleton_hash": skel_hash, "method": lab.method,
            "is_humanoid": lab.is_humanoid, "reason": lab.reason, "confidence": doc["confidence"],
            "min_confidence": min_conf, "needs_review": needs_review, "forward": lab.forward,
            "rest": lab.rest, "scale": doc["scale"], "map": doc["map"], "unmapped": lab.unmapped,
            "unused_bones": lab.unused_bones, "notes": lab.notes, "checks": lab.checks,
            "override": source["override"], "glb": {**sk.stats, "rig_labels": rig_source,
                                                    "vrm_humanoid": bool(sk.humanoid),
                                                    "bounds": [[round(float(v), 6) for v in c] for c in sk.bounds] if sk.bounds else None},
            "bones": lab.bones,
        }
        ctx.job.stats.update({"method": lab.method, "is_humanoid": lab.is_humanoid, "confidence": doc["confidence"],
                              "needs_review": needs_review, "bones": len(sk.names), "mapped_joints": len(doc["map"]),
                              "skeleton_hash": skel_hash, "rest_pose": lab.rest.get("pose"), "override": source["override"]})
        await asyncio.to_thread(ctx.add_file("report.json").write_text, json.dumps(report, indent=1), "utf-8")
        if not lab.is_humanoid:
            raise NotHumanoid(f"this skeleton isn't a humanoid: {lab.reason}. report.json lists its bones; send a "
                              "bone_map (or save an override) to map it by hand")
        try:
            bm = load_bonemap(doc)
            await asyncio.to_thread(save_bonemap, ctx.add_file("bonemap.json"), bm)
        except FormatError as exc:
            raise BadBoneMap(f"the map doesn't validate as core-bonemap: {exc}") from None
        ctx.job.timings["export_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        ctx.progress(1.0)
