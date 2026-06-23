"""
Skill extraction: nested primary→secondary groups + NLP vocabulary placement + Keyword✓.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.llm_utils import extract_skills_hierarchical_with_llm, VALID_REQUIREMENT_TYPES
from backend.skills import extract_nlp_vocabulary_tags, normalize_skill_name

MAX_PRIMARY_WORDS = 6
RESUME_MAX_GROUPS = 12
JD_MAX_GROUPS = 15

VAGUE_PRIMARY_PHRASES = [
    "content analysis",
    "digital media production",
    "ai-assisted visual creation",
    "ai assisted visual creation",
    "visual creation",
    "media production",
    "digital production",
    "creative content",
    "content creation",
    "problem solving",
    "team player",
    "fast learner",
    "detail oriented",
    "strong communication",
]


def _token_set(text: str) -> set:
    return {t for t in normalize_skill_name(text).split() if t}


def _truncate_primary_name(name: str, max_words: int = MAX_PRIMARY_WORDS) -> str:
    words = name.split()
    if len(words) <= max_words:
        return name.strip()
    return " ".join(words[:max_words]).strip()


def _is_vague_primary(name: str) -> bool:
    norm = normalize_skill_name(name)
    if not norm:
        return True
    for phrase in VAGUE_PRIMARY_PHRASES:
        if phrase in norm or norm in phrase:
            return True
    if norm in {"ai", "ml", "data", "technology", "software", "development", "analysis"}:
        return True
    tokens = norm.split()
    if tokens and tokens[-1] in {"production", "creation", "solutions", "outcomes"}:
        if len(tokens) <= 3 and not _token_set(name) & {
            "rag", "llm", "api", "model", "vision", "docker", "python",
        }:
            return True
    return False


_REQ_TYPE_ORDER = {"core": 0, "supporting": 1, "nice_to_have": 2}


def _clamp_importance_for_req_type(imp: int, req_type: Optional[str]) -> int:
    imp = max(1, min(5, imp))
    if req_type == "nice_to_have":
        return min(imp, 3)
    if req_type == "supporting":
        return min(imp, 4) if imp > 4 else imp
    return imp


def _sanitize_group(group: dict, source_type: str = "unknown") -> Optional[dict]:
    prim = group.get("primary") or {}
    if not isinstance(prim, dict):
        return None
    name = _truncate_primary_name((prim.get("name") or "").strip())
    if not name or _is_vague_primary(name):
        return None
    try:
        imp = int(prim.get("importance") or 3)
    except (TypeError, ValueError):
        imp = 3

    req_type = group.get("requirement_type") or prim.get("requirement_type")
    if req_type and req_type not in VALID_REQUIREMENT_TYPES:
        req_type = None
    if (source_type or "").lower() == "jd" and not req_type:
        req_type = "supporting"

    imp = _clamp_importance_for_req_type(imp, req_type)

    sec_seen = set()
    secondary = []
    for s in group.get("secondary") or []:
        s = str(s).strip()
        if not s:
            continue
        sn = normalize_skill_name(s)
        if sn == normalize_skill_name(name) or sn in sec_seen:
            continue
        sec_seen.add(sn)
        secondary.append(s)

    out = {
        "primary": {"name": name, "importance": imp},
        "secondary": secondary,
    }
    if req_type:
        out["requirement_type"] = req_type
    return out


def skills_are_related(a: str, b: str) -> bool:
    na = normalize_skill_name(a)
    nb = normalize_skill_name(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta, tb = _token_set(a), _token_set(b)
    if not ta or not tb:
        return False
    overlap = ta & tb
    if overlap and len(overlap) / min(len(ta), len(tb)) >= 0.4:
        return True
    alias_pairs = [
        ({"rag", "retrieval"}, {"retrieval", "rag", "vector", "faiss"}),
        ({"fine", "tune"}, {"lora", "qlora", "peft", "adapt"}),
        ({"mcp", "model"}, {"mcp", "context", "protocol"}),
        ({"docker", "container"}, {"docker", "container"}),
        ({"llm", "application"}, {"llm", "langchain", "llamaindex", "develop", "ai", "openai"}),
        ({"multimodal", "llm"}, {"llm", "ai", "multimodal", "vision"}),
        ({"ocr", "document"}, {"paddleocr", "pdf", "parsing", "image"}),
        ({"react", "next"}, {"react", "next", "frontend", "ui"}),
        ({"python"}, {"python", "fastapi", "pandas"}),
        ({"computer", "vision"}, {"vision", "segmentation", "detection", "opencv"}),
        ({"evaluation", "guardrails"}, {"groundedness", "relevance", "observability"}),
    ]
    for keys_a, keys_b in alias_pairs:
        if keys_a <= ta and keys_b <= tb:
            return True
        if keys_a <= tb and keys_b <= ta:
            return True
    return False


def _ai_domain(name: str) -> bool:
    return bool(
        _token_set(name)
        & {
            "ai", "llm", "ml", "machine", "learning", "model", "rag", "nlp",
            "vision", "multimodal", "assistant", "agent", "mcp",
        }
    )


def group_primary_name(group: dict) -> str:
    p = group.get("primary") or {}
    return (p.get("name") if isinstance(p, dict) else "") or group.get("name", "")


def group_secondaries(group: dict) -> List[str]:
    return list(group.get("secondary") or [])


def all_document_secondaries(groups: List[dict]) -> List[str]:
    out: List[str] = []
    seen = set()
    for g in groups:
        for s in group_secondaries(g):
            k = normalize_skill_name(s)
            if k not in seen:
                seen.add(k)
                out.append(s)
    return out


def _find_nlp_vocab_matches(name: str, nlp_tags: List[str]) -> List[str]:
    return [tag for tag in nlp_tags if skills_are_related(name, tag)]


def _secondary_vocab_hit_details(secondary: List[str], all_nlp: List[str]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    for s in secondary:
        matched = _find_nlp_vocab_matches(s, all_nlp)
        if matched:
            hits.append({"secondary": s, "matched_vocab": matched})
    return hits


def _compute_nlp_verified(
    primary_name: str,
    secondary: List[str],
    all_nlp: List[str],
) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    reasons: List[str] = []
    if _find_nlp_vocab_matches(primary_name, all_nlp):
        reasons.append("primary_vocab")
    sec_hits = _secondary_vocab_hit_details(secondary, all_nlp)
    if len(sec_hits) >= 2:
        reasons.append("secondary_vocab>=2")
    return bool(reasons), reasons, sec_hits


def _best_group_index_for_term(term: str, groups: List[dict]) -> Optional[int]:
    best_i = None
    best_score = 0
    for i, g in enumerate(groups):
        pname = group_primary_name(g)
        score = 0
        if skills_are_related(term, pname):
            score += 3
        if _token_set(term) & _token_set(pname):
            score += 2
        for s in group_secondaries(g):
            if skills_are_related(term, s):
                score += 1
        if score > best_score:
            best_score = score
            best_i = i
    return best_i if best_score > 0 else None


def _is_term_covered(term: str, groups: List[dict]) -> bool:
    for g in groups:
        if skills_are_related(term, group_primary_name(g)):
            return True
        for s in group_secondaries(g):
            if skills_are_related(term, s) or normalize_skill_name(term) == normalize_skill_name(s):
                return True
    return False


def _attach_orphan_nlp_tags(groups: List[dict], all_nlp: List[str]) -> List[str]:
    """
    Place vocabulary hits not yet in any primary/secondary into the best-matching group's secondary.
    Returns list of tags that were attached.
    """
    attached: List[str] = []
    if not groups:
        return attached

    for tag in all_nlp:
        if _is_term_covered(tag, groups):
            continue
        idx = _best_group_index_for_term(tag, groups)
        if idx is None:
            continue
        sec = groups[idx].setdefault("secondary", [])
        if not any(normalize_skill_name(tag) == normalize_skill_name(s) for s in sec):
            sec.append(tag)
            groups[idx]["nlp_attached_tags"] = groups[idx].get("nlp_attached_tags", []) + [tag]
            attached.append(tag)
    return attached


def _distribute_orphan_secondaries(
    groups: List[dict], orphan_secondary: List[str]
) -> None:
    """Legacy flat LLM secondary list → assign to best primary group."""
    for s in orphan_secondary:
        if not s:
            continue
        if _is_term_covered(s, groups):
            continue
        idx = _best_group_index_for_term(s, groups)
        if idx is not None:
            sec = groups[idx].setdefault("secondary", [])
            if not any(normalize_skill_name(s) == normalize_skill_name(x) for x in sec):
                sec.append(s)


def _extract_parenthetical_secondary(text: str, primary_names: List[str]) -> List[str]:
    found: List[str] = []
    primary_norm = {normalize_skill_name(p) for p in primary_names}
    for match in re.finditer(r"\(([^)]+)\)", text):
        inner = match.group(1)
        inner = re.sub(r"^(e\.g\.|eg\.|such as|like)\s*,?\s*", "", inner, flags=re.I)
        for part in re.split(r"[,;/]|(?:\s+or\s+)", inner):
            part = part.strip().strip(".")
            if not part or len(part) > 60:
                continue
            if normalize_skill_name(part) not in primary_norm:
                found.append(part)
    return found


def _shared_secondaries(sec_a: List[str], sec_b: List[str]) -> List[str]:
    shared: List[str] = []
    seen = set()
    for a in sec_a:
        for b in sec_b:
            if skills_are_related(a, b):
                key = normalize_skill_name(a)
                if key not in seen:
                    seen.add(key)
                    shared.append(a if len(a) <= len(b) else b)
    return shared


def _primary_pair_supported(
    resume_primary: str,
    jd_primary: str,
    resume_secondary: List[str],
    jd_secondary: List[str],
) -> Tuple[bool, List[str]]:
    shared = _shared_secondaries(resume_secondary, jd_secondary)
    if not shared:
        return False, []
    if skills_are_related(resume_primary, jd_primary):
        return True, shared
    if len(shared) >= 2:
        return True, shared
    if len(shared) >= 1 and _ai_domain(resume_primary) and _ai_domain(jd_primary):
        return True, shared
    return False, []


def fuse_llm_with_nlp(
    llm_result: Dict[str, Any],
    text: str,
    source_type: str = "unknown",
) -> Dict[str, Any]:
    nlp = extract_nlp_vocabulary_tags(text)
    all_nlp = (
        nlp["technical"]
        + nlp["tools"]
        + nlp["soft_skills"]
        + nlp["credentials"]
    )
    source = (source_type or "unknown").lower()
    max_groups = RESUME_MAX_GROUPS if source == "resume" else JD_MAX_GROUPS

    raw_groups = llm_result.get("skill_groups") or []
    orphan_flat: List[str] = []

    cleaned: List[dict] = []
    for g in raw_groups:
        if g.get("_orphan_secondary"):
            orphan_flat.extend(g.get("_orphan_secondary") or [])
        sg = _sanitize_group(g, source_type=source)
        if sg:
            cleaned.append(sg)

    if orphan_flat:
        _distribute_orphan_secondaries(cleaned, orphan_flat)

    primary_names = [group_primary_name(g) for g in cleaned]
    paren = _extract_parenthetical_secondary(text, primary_names)
    if paren:
        _distribute_orphan_secondaries(cleaned, paren)

    nlp_attached = _attach_orphan_nlp_tags(cleaned, all_nlp)

    fused_groups: List[Dict[str, Any]] = []
    for g in cleaned:
        pname = group_primary_name(g)
        secondary = group_secondaries(g)
        prim = g["primary"]
        llm_importance = int(prim.get("importance", 3))

        nlp_ok, nlp_reasons, sec_hits = _compute_nlp_verified(pname, secondary, all_nlp)
        matched_vocab = _find_nlp_vocab_matches(pname, all_nlp)

        final_importance = min(5, llm_importance + (1 if matched_vocab else 0))
        if nlp_ok and "secondary_vocab>=2" in nlp_reasons:
            final_importance = min(5, final_importance + 1)

        req_type = g.get("requirement_type")
        entry = {
            "primary": {
                "name": pname,
                "importance": final_importance,
                "llm_importance": llm_importance,
            },
            "secondary": secondary,
            "importance": final_importance,
            "name": pname,
            "matched_vocab_tags": matched_vocab,
            "secondary_vocab_hits": sec_hits,
            "nlp_verified": nlp_ok,
            "nlp_verify_reasons": nlp_reasons,
            "nlp_attached_tags": g.get("nlp_attached_tags", []),
            "cross_verified": False,
            "paired_primary": None,
            "reliability": "high" if "primary_vocab" in nlp_reasons else (
                "medium" if nlp_ok else "llm_only"
            ),
        }
        if req_type:
            entry["requirement_type"] = req_type
        fused_groups.append(entry)

    def _sort_key(x: dict):
        rt = x.get("requirement_type")
        type_rank = _REQ_TYPE_ORDER.get(rt, 1) if source == "jd" else 0
        return (type_rank, -x["primary"]["importance"], x["primary"]["name"].lower())

    fused_groups.sort(key=_sort_key)
    fused_groups = fused_groups[:max_groups]

    return {
        "skill_groups": fused_groups,
        "primary": fused_groups,
        "secondary": all_document_secondaries(fused_groups),
        "nlp_tags": nlp,
        "nlp_attached_to_groups": nlp_attached,
        "status": llm_result.get("status", "success"),
        "error_msg": llm_result.get("error_msg"),
    }


def apply_cross_document_verification(
    resume_ext: Dict[str, Any],
    jd_ext: Dict[str, Any],
) -> List[Dict[str, Any]]:
    r_groups = resume_ext.get("skill_groups") or resume_ext.get("primary") or []
    j_groups = jd_ext.get("skill_groups") or jd_ext.get("primary") or []

    for g in r_groups + j_groups:
        g["cross_verified"] = False
        g["paired_primary"] = None
        g["cross_matched_secondary"] = []

    pairs: List[Dict[str, Any]] = []
    used_j = set()

    for ri, rg in enumerate(r_groups):
        rp_name = group_primary_name(rg)
        r_sec = group_secondaries(rg)
        best_ji = None
        best_shared: List[str] = []

        for ji, jg in enumerate(j_groups):
            if ji in used_j:
                continue
            ok, shared = _primary_pair_supported(
                rp_name, group_primary_name(jg), r_sec, group_secondaries(jg)
            )
            if ok and len(shared) > len(best_shared):
                best_ji = ji
                best_shared = shared

        if best_ji is None:
            continue

        jg = j_groups[best_ji]
        used_j.add(best_ji)
        pairs.append({
            "resume_primary": rp_name,
            "jd_primary": group_primary_name(jg),
            "shared_secondary": best_shared,
        })

        for g, partner in ((rg, group_primary_name(jg)), (jg, rp_name)):
            g["cross_verified"] = True
            g["paired_primary"] = partner
            g["cross_matched_secondary"] = best_shared

    resume_ext["primary_match_pairs"] = pairs
    jd_ext["primary_match_pairs"] = pairs
    return pairs


def extract_skills_full(text: str, source_type: str = "unknown") -> Dict[str, Any]:
    empty = {
        "skill_groups": [],
        "primary": [],
        "secondary": [],
        "nlp_tags": {
            "technical": [],
            "tools": [],
            "soft_skills": [],
            "credentials": [],
        },
        "status": "empty",
        "llm_raw": {},
    }
    if not (text or "").strip():
        return empty

    llm_result = extract_skills_hierarchical_with_llm(text, source_type=source_type)
    if llm_result.get("status") != "success":
        return {
            **empty,
            "nlp_tags": extract_nlp_vocabulary_tags(text),
            "status": llm_result.get("status", "error"),
            "error_msg": llm_result.get("error_msg"),
            "llm_raw": llm_result,
        }

    fused = fuse_llm_with_nlp(llm_result, text, source_type=source_type)
    fused["llm_raw"] = {"skill_groups": llm_result.get("skill_groups", [])}
    return fused


def verify_resume_jd_extractions(
    resume_ext: Dict[str, Any],
    jd_ext: Dict[str, Any],
) -> Dict[str, Any]:
    resume = copy.deepcopy(resume_ext)
    jd = copy.deepcopy(jd_ext)
    pairs = apply_cross_document_verification(resume, jd)
    return {
        "resume_extraction": resume,
        "jd_extraction": jd,
        "primary_match_pairs": pairs,
    }
