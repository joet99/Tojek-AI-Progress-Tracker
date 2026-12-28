#!/usr/bin/env python3
"""Daily AI Progress Tracker updater powered by Google GenAI SDK + Google Search grounding.

Reads GEMINI_API_KEY from the environment, queries Gemini with Google Search grounding
for verified AI milestone evidence from the past 24 hours across the 5 AGI maturity
levels (1: Chatbots, 2: Reasoners, 3: Agents, 4: Innovators, 5: Organizations),
updates `levels`, prepends a new entry to `dailyLog`, and saves `data.json`.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data.json"

# Default model requested by project specification; override with GEMINI_MODEL env var.
# Note: gemini-1.5-flash was retired on the Gemini Developer API, so if a 404/NOT_FOUND
# occurs, the script automatically falls back to current Flash models supporting Search grounding.
DEFAULT_MODEL = "gemini-1.5-flash"
FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
)

LEVEL_NAMES = {
    1: "Chatbots",
    2: "Reasoners",
    3: "Agents",
    4: "Innovators",
    5: "Organizations",
}

MAX_DAILY_LOG_ENTRIES = 60
MAX_POSITIVE_DELTA = 5
MAX_NEGATIVE_DELTA = -2


def load_data(path: Path = DATA_PATH) -> dict[str, Any]:
    """Load the existing tracker state from data.json."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_data(data: dict[str, Any], path: Path = DATA_PATH) -> None:
    """Persist tracker state to data.json with stable formatting."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def build_prompt(current_data: dict[str, Any], today_utc: str) -> str:
    """Construct the grounded research prompt for the past 24 hours."""
    levels_summary = [
        {
            "level": item["level"],
            "name": item["name"],
            "progress": item["progress"],
            "status": item["status"],
            "latestEvidence": item["latestEvidence"],
        }
        for item in current_data.get("levels", [])
    ]
    recent_titles = [
        f"{entry.get('date')}: {entry.get('title')}"
        for entry in current_data.get("dailyLog", [])[:5]
    ]

    return f"""You are an objective AI research analyst maintaining the "Tojek AI Progress Tracker".
Today's UTC date is {today_utc}.

Use Google Search to check for credible, verifiable AI capability milestones, major model launches,
peer-reviewed breakthroughs, benchmark records, or enterprise autonomy deployments published in
the PAST 24 HOURS.

Current 5-Level AGI Maturity Tracker state:
{json.dumps(levels_summary, indent=2)}

Recent log entries already recorded (do NOT duplicate these):
{json.dumps(recent_titles, indent=2)}

Evaluate the strongest single verified development from the past 24 hours across these 5 levels:
- Level 1: Chatbots (Conversational AI)
- Level 2: Reasoners (Human-level problem solving)
- Level 3: Agents (Autonomous multi-step execution)
- Level 4: Innovators (Novel scientific/technical discovery)
- Level 5: Organizations (Autonomous end-to-end organizational workflows)

Return ONLY a valid JSON object (no markdown fences, no commentary) matching this exact schema:
{{
  "hasNewEvidence": true,
  "dailyEntry": {{
    "date": "{today_utc}",
    "level": 3,
    "levelName": "Agents",
    "title": "Concise executive headline (max 110 chars)",
    "summary": "2-sentence objective synthesis explaining what happened and why it advances this level.",
    "impact": "Short 2-4 word signal tag (e.g., '+1% L3 Progress', 'Benchmark Milestone', 'Enterprise Signal', 'Steady Baseline')",
    "sourceTitle": "Credible publisher or organization name",
    "sourceUrl": "https://direct-url-from-search-results"
  }},
  "levelUpdates": [
    {{
      "level": 3,
      "progressDelta": 1,
      "status": "Active Frontier",
      "latestEvidence": "Updated 1-2 sentence synthesis of the strongest current evidence for this level."
    }}
  ]
}}

Rules:
1. If there is no major milestone in the past 24 hours, set "hasNewEvidence": false, still provide a concise
   "dailyEntry" summarizing the most notable verified AI progress signal of the day with "impact": "Daily Watch",
   and return an empty "levelUpdates": [].
2. Be conservative with "progressDelta": use 0 for incremental news, +1 or +2 for meaningful milestones,
   and never exceed +3 in a single 24-hour window.
3. Valid status labels: "Achieved", "Mature", "Active Frontier", "Emerging", "Early Research".
4. Only cite real URLs returned by Google Search grounding; if uncertain, leave "sourceUrl" as an empty string "".
"""


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def extract_grounding_source(response: Any) -> tuple[str, str]:
    """Extract the first verified web citation (title, uri) from grounding metadata."""
    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return "", ""
        metadata = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None) if web else None
            title = getattr(web, "title", None) if web else None
            if uri and str(uri).startswith(("http://", "https://")):
                return str(title or "Verified Source"), str(uri)
    except Exception:
        pass
    return "", ""


def _build_grounding_config(model_name: str) -> types.GenerateContentConfig:
    """Build GenerateContentConfig with Google Search grounding for the given model."""
    if model_name.startswith("gemini-1.5"):
        tool = types.Tool(
            google_search_retrieval=types.GoogleSearchRetrieval()
        )
    else:
        tool = types.Tool(google_search=types.GoogleSearch())

    return types.GenerateContentConfig(
        tools=[tool],
        temperature=0.2,
    )


def query_gemini_with_grounding(
    client: genai.Client,
    prompt: str,
    requested_model: str,
) -> tuple[Any, str]:
    """Call Gemini with Google Search grounding, falling back if a legacy model is retired."""
    models_to_try: list[str] = [requested_model]
    for fallback in FALLBACK_MODELS:
        if fallback not in models_to_try:
            models_to_try.append(fallback)

    last_error: Exception | None = None
    for idx, model_name in enumerate(models_to_try):
        try:
            config = _build_grounding_config(model_name)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            return response, model_name
        except Exception as exc:
            last_error = exc
            err_msg = str(exc).lower()
            is_model_unavailable = any(
                token in err_msg
                for token in ("404", "not found", "not_found", "deprecated", "retired", "no longer available")
            )
            if idx == 0 and is_model_unavailable and len(models_to_try) > 1:
                print(
                    f"[warn] Model '{model_name}' unavailable ({exc}). "
                    f"Falling back to newer Flash model...",
                    file=sys.stderr,
                )
                continue
            if is_model_unavailable and idx < len(models_to_try) - 1:
                continue
            raise

    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


def apply_update(
    current_data: dict[str, Any],
    payload: dict[str, Any],
    now_utc: datetime,
    fallback_source: tuple[str, str] = ("", ""),
) -> dict[str, Any]:
    """Validate and merge the model update payload into tracker data."""
    today_str = now_utc.strftime("%Y-%m-%d")
    updated = json.loads(json.dumps(current_data))
    updated["lastUpdated"] = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Apply level updates with strict guardrails
    levels_by_num = {int(item["level"]): item for item in updated.get("levels", [])}
    for change in payload.get("levelUpdates") or []:
        try:
            lvl_num = int(change.get("level"))
        except (TypeError, ValueError):
            continue
        if lvl_num not in levels_by_num:
            continue

        target = levels_by_num[lvl_num]
        raw_delta = change.get("progressDelta", 0)
        try:
            delta = int(round(float(raw_delta)))
        except (TypeError, ValueError):
            delta = 0
        delta = max(MAX_NEGATIVE_DELTA, min(MAX_POSITIVE_DELTA, delta))

        new_progress = max(0, min(100, int(target.get("progress", 0)) + delta))
        target["progress"] = new_progress

        new_status = str(change.get("status") or "").strip()
        if new_status:
            target["status"] = new_status

        new_evidence = str(change.get("latestEvidence") or "").strip()
        if new_evidence:
            target["latestEvidence"] = new_evidence
            target["lastEvidenceDate"] = today_str

    # Prepend new dailyLog entry
    entry = payload.get("dailyEntry")
    if isinstance(entry, dict) and entry.get("title") and entry.get("summary"):
        try:
            entry_level = int(entry.get("level", 3))
        except (TypeError, ValueError):
            entry_level = 3
        entry_level = max(1, min(5, entry_level))

        source_url = str(entry.get("sourceUrl") or "").strip()
        source_title = str(entry.get("sourceTitle") or "").strip()
        if not source_url.startswith(("http://", "https://")):
            fb_title, fb_url = fallback_source
            source_url = fb_url or updated.get("sourceNotebook", "")
            if not source_title:
                source_title = fb_title or "Google Search Grounded Analysis"

        clean_entry = {
            "date": str(entry.get("date") or today_str),
            "level": entry_level,
            "levelName": LEVEL_NAMES[entry_level],
            "title": str(entry["title"]).strip(),
            "summary": str(entry["summary"]).strip(),
            "impact": str(entry.get("impact") or "Daily Signal").strip(),
            "sourceTitle": source_title or "Verified Source",
            "sourceUrl": source_url,
        }

        daily_log = updated.setdefault("dailyLog", [])
        is_duplicate = any(
            existing.get("date") == clean_entry["date"]
            and existing.get("title", "").lower() == clean_entry["title"].lower()
            for existing in daily_log
        )
        if not is_duplicate:
            daily_log.insert(0, clean_entry)
            updated["dailyLog"] = daily_log[:MAX_DAILY_LOG_ENTRIES]

    return updated


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    requested_model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    current_data = load_data(DATA_PATH)
    now_utc = datetime.now(timezone.utc)
    today_utc = now_utc.strftime("%Y-%m-%d")

    client = genai.Client(api_key=api_key)
    prompt = build_prompt(current_data, today_utc)

    response, used_model = query_gemini_with_grounding(client, prompt, requested_model)
    raw_text = getattr(response, "text", None) or ""
    if not raw_text.strip():
        print("Error: Empty response received from Gemini API.", file=sys.stderr)
        return 1

    payload = extract_json_payload(raw_text)
    fallback_source = extract_grounding_source(response)
    updated_data = apply_update(current_data, payload, now_utc, fallback_source)
    save_data(updated_data, DATA_PATH)

    print(
        f"Successfully updated {DATA_PATH.name} using {used_model} "
        f"(hasNewEvidence={payload.get('hasNewEvidence')}, "
        f"totalLogs={len(updated_data.get('dailyLog', []))})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
