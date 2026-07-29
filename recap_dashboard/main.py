"""Recap Dashboard shell: FastAPI app, module discovery, generic routes only (SKILL.md).

Run:  .venv/bin/python main.py   (serves http://127.0.0.1:8420)
"""

import importlib.util
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import dedup, schema, voice_history
from core import voice
from core.voice import intent_router, session_guard, tts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("recap.shell")

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Recap Dashboard")


def _discover_modules() -> dict:
    """Scan /modules/*/manifest.json and import each sibling module.py. No hardcoded list."""
    found = {}
    for manifest_path in sorted((ROOT / "modules").glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
            module_id = manifest["id"]
            spec = importlib.util.spec_from_file_location(
                f"recap_modules.{module_id}", manifest_path.parent / "module.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            found[module_id] = {"manifest": manifest, "module": mod}
            logger.info("discovered module %s", module_id)
        except Exception as exc:
            logger.warning("skipping module at %s: %s", manifest_path.parent, exc)
    return found


MODULES = _discover_modules()
_cache: dict[str, list[dict]] = {}  # last run per module; refresh bypasses it


def _load_roadmap() -> list[dict]:
    return json.loads((ROOT / "config" / "roadmap.json").read_text())


@app.get("/api/modules")
def list_modules():
    roadmap = _load_roadmap()
    listed = {e["id"] for e in roadmap}
    out = [
        {
            **entry,
            "built": entry["id"] in MODULES,
            "manifest": MODULES[entry["id"]]["manifest"] if entry["id"] in MODULES else None,
        }
        for entry in roadmap
    ]
    # modules on disk but not yet in the roadmap still get a live tab
    for module_id, info in MODULES.items():
        if module_id not in listed:
            out.append(
                {
                    "id": module_id,
                    "label": info["manifest"].get("label", module_id),
                    "status": "live",
                    "built": True,
                    "manifest": info["manifest"],
                }
            )
    return out


def _merge_view_state(module_id: str, items: list[dict]) -> list[dict]:
    state = dedup.get_view_state(module_id, [i["id"] for i in items])
    return [{**item, "viewed_at": state.get(item["id"])} for item in items]


def _run_module(module_id: str) -> list[dict]:
    info = MODULES[module_id]
    config = getattr(info["module"], "default_config", dict)()
    items = info["module"].run(config)
    schema.validate_items(module_id, items)
    dedup.mark_surfaced(module_id, [i["id"] for i in items])
    _cache[module_id] = items
    return items


def _items_response(module_id: str, use_cache: bool):
    if module_id not in MODULES:
        entry = next((e for e in _load_roadmap() if e["id"] == module_id), None)
        if entry:  # planned tab: empty state, not an error
            return {
                "module_id": module_id,
                "status": entry.get("status", "planned"),
                "note": entry.get("note", ""),
                "items": [],
            }
        raise HTTPException(status_code=404, detail=f"unknown module {module_id!r}")

    if use_cache and module_id in _cache:
        items = _cache[module_id]
    else:
        try:
            items = _run_module(module_id)
        except Exception as exc:
            logger.exception("module %s run failed", module_id)
            raise HTTPException(status_code=502, detail=f"{module_id} run failed: {exc}")
    return {
        "module_id": module_id,
        "status": "live",
        "items": _merge_view_state(module_id, items),
    }


@app.get("/api/{module_id}/items")
def get_items(module_id: str):
    return _items_response(module_id, use_cache=True)


@app.post("/api/{module_id}/refresh")
def refresh(module_id: str):
    return _items_response(module_id, use_cache=False)


@app.post("/api/items/{module_id}/{item_id}/view")
def mark_viewed(module_id: str, item_id: str):
    dedup.mark_viewed(module_id, item_id)
    return {"ok": True}


class VoiceCommandBody(BaseModel):
    current_tab: str = ""


def _tab_label(tab_id: str) -> str:
    if tab_id in MODULES:
        return MODULES[tab_id]["manifest"].get("label", tab_id)
    return next((e["label"] for e in _load_roadmap() if e["id"] == tab_id), tab_id)


def _spoken_summary(tab_id: str, items: list[dict]) -> str:
    label = MODULES[tab_id]["manifest"].get("label", tab_id)
    if not items:
        return f"Nothing to read for {label} right now."
    top = items[:3]
    parts = [f"Top {len(top)} for {label}."]
    parts += [f"{n}. {item['title']}. {item['summary']}" for n, item in enumerate(top, 1)]
    return " ".join(parts)


@app.post("/api/voice/command")
def voice_command(body: VoiceCommandBody):
    """Voice layer: record -> transcribe -> keyword intent -> reuse existing
    shell code paths (refresh/items). Additive only; modules are untouched."""
    if not session_guard.try_acquire():
        raise HTTPException(status_code=409, detail="a voice command is already in flight")
    try:
        session_guard.set_state("listening")
        text = voice.listen(max_seconds=8)
        session_guard.set_state("thinking")
        action = intent_router.match(text, body.current_tab)
        logger.info("voice command %r -> %s(%s)", text, action.action, action.tab_id)

        known_tabs = {e["id"] for e in _load_roadmap()} | set(MODULES)
        result = {"action": action.action, "tab_id": action.tab_id, "text": text, "spoken": False}
        history_note = "no match"  # overwritten by whichever action branch succeeds

        if action.action == "navigate":
            if action.tab_id not in known_tabs:
                result.update(action="none", tab_id=None)
            else:
                history_note = f"switched to {_tab_label(action.tab_id)}"
        elif action.action == "refresh":
            if action.tab_id in MODULES:
                result["items"] = refresh(action.tab_id)["items"]
                history_note = f"{len(result['items'])} items refreshed"
            else:
                result.update(action="none", tab_id=None)
        elif action.action == "speak":
            if action.tab_id in MODULES:
                items = get_items(action.tab_id)["items"]
                tts.speak(_spoken_summary(action.tab_id, items))
                result["spoken"] = True
                history_note = (
                    f"spoke top {len(items[:3])} {_tab_label(action.tab_id)} items"
                    if items
                    else "nothing to read"
                )
            else:
                result.update(action="none", tab_id=None)

        voice_history.log_command(text, result["action"], result["tab_id"], history_note)
        return result
    finally:
        session_guard.release()


@app.get("/api/voice/history")
def voice_history_recent(limit: int = 20):
    return {"entries": voice_history.get_recent(limit)}


@app.post("/api/voice/history/clear")
def voice_history_clear():
    voice_history.clear_history()
    return {"ok": True}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8420)
