"""
Persist each skill extraction for backend review (LLM primary/secondary, NLP hits).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.skill_extraction import group_primary_name, group_secondaries

LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "extraction_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _groups_from_extraction(extraction: Dict[str, Any]) -> List[dict]:
    return extraction.get("skill_groups") or extraction.get("primary") or []


def _primary_details_for_log(extraction: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for g in _groups_from_extraction(extraction):
        if not isinstance(g, dict):
            continue
        prim = g.get("primary") or {}
        pname = group_primary_name(g)
        rows.append({
            "name": pname,
            "requirement_type": g.get("requirement_type"),
            "llm_importance": prim.get("llm_importance") if isinstance(prim, dict) else g.get("llm_importance"),
            "final_importance": prim.get("importance") if isinstance(prim, dict) else g.get("importance"),
            "secondary": group_secondaries(g),
            "nlp_verified": g.get("nlp_verified"),
            "nlp_verify_reasons": g.get("nlp_verify_reasons", []),
            "primary_vocab_matches": g.get("matched_vocab_tags", []),
            "nlp_attached_tags": g.get("nlp_attached_tags", []),
            "secondary_vocab_hits": g.get("secondary_vocab_hits", []),
        })
    return rows


def save_extraction_log(
    extraction: Dict[str, Any],
    *,
    source_type: str = "unknown",
    text: str = "",
    llm_raw: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    log_id = str(uuid.uuid4())
    groups = _groups_from_extraction(extraction)
    record = {
        "id": log_id,
        "created_at": _utc_now_iso(),
        "source_type": source_type,
        "text_preview": (text or "")[:800],
        "text_length": len(text or ""),
        "meta": meta or {},
        "llm_raw": llm_raw or {},
        "llm_skill_groups": (llm_raw or {}).get("skill_groups", []),
        "extraction": extraction,
        "skill_groups": groups,
        "primary_details": _primary_details_for_log(extraction),
        "nlp_tags": extraction.get("nlp_tags", {}),
        "nlp_attached_to_groups": extraction.get("nlp_attached_to_groups", []),
        "status": extraction.get("status"),
    }

    path = LOG_DIR / f"{log_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"id": log_id, "created_at": record["created_at"], "path": str(path)}


def list_extraction_logs(limit: int = 50) -> List[Dict[str, Any]]:
    files = sorted(LOG_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out: List[Dict[str, Any]] = []
    for path in files[:limit]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            out.append({
                "id": data.get("id", path.stem),
                "created_at": data.get("created_at"),
                "source_type": data.get("source_type"),
                "text_preview": (data.get("text_preview") or "")[:200],
                "status": data.get("status"),
                "group_count": len(data.get("skill_groups") or data.get("primary_details") or []),
            })
        except Exception:
            continue
    return out


def get_extraction_log(log_id: str) -> Optional[Dict[str, Any]]:
    path = LOG_DIR / f"{log_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
