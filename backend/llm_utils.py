import os
import json
import re
from typing import Any, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY is not set. Please add it to your .env file.")

client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY,
)

# Shared naming guidance (Resume + JD should use the same labels when meaning matches)
CANONICAL_CAPABILITY_NAMES = """
Use **normalized capability names** (about 2–6 words): stable, industry-recognizable labels — not full sentences.
**Infer the industry and role** from the document (technology, healthcare, finance, education, legal, marketing,
sales, operations, hospitality, manufacturing, retail, HR, creative, etc.) and name capabilities in that domain's language.

Prefer capability clusters as PRIMARY; put specifics under SECONDARY, including when relevant:
software/tools, certifications/licenses, regulations/standards, methods/frameworks, equipment/systems, domains.

**Examples only — pick labels that match the text; do NOT force tech/AI names on non-tech roles:**
| Domain | Example PRIMARY labels |
| Technology / AI | RAG systems, Backend API development, Machine learning |
| Healthcare | Clinical patient care, Electronic health records management |
| Finance | Financial modeling, Risk analysis, Portfolio management |
| Marketing | Digital marketing, Content strategy, SEO / SEM |
| Operations | Supply chain management, Quality control, Process optimization |
| Legal | Contract drafting, Regulatory compliance, Case analysis |
| Education | Curriculum design, Instructional design |
| Hospitality | Front office operations, Revenue management |
| Manufacturing | Lean manufacturing, Quality assurance, ERP operations |

Do NOT use one-off phrasing ("Built X with Y", "5 years FastAPI") as PRIMARY.
Do NOT invent skills absent from the text.
When resume and JD describe the same capability, use the **same primary label** on both sides when possible.

For regulated professions, licenses, registrations, degrees, and legally required qualifications may be PRIMARY requirement groups.
"""

RESUME_EXTRACTION_PROMPT = """
You extract **resume competitive strengths** from a CV as nested skill groups.
Works for **any industry** (tech, clinical, finance, education, legal, sales, operations, creative, etc.).

Goal: list only **job-relevant advantages** (about 6–12 groups). Do NOT dump every skill mentioned.
Omit minor tools, vague outcomes, and generic soft claims unless they are clearly differentiators in context.

Each group = one PRIMARY + its own SECONDARY list (never a global secondary list).

PRIMARY (2–4 words ideal, max 6 words):
- A concise capability the candidate can sell in their field
- NOT vague outcomes; NOT long task sentences; NOT bare tool names as primary
- Regulated-profession licenses, registrations, degrees, and legally required qualifications may be PRIMARY when clearly held or required

SECONDARY (only under the matching primary):
- Concrete supporting details from the CV: tools, systems, methods, certifications, regulations,
  frameworks, equipment, languages, metrics-backed techniques — whatever fits the industry

""" + CANONICAL_CAPABILITY_NAMES + """

Assign importance 1–5 per primary (5 = strongest differentiator in this CV).

Return ONLY strict JSON (no markdown). Use industry-appropriate names from the CV (examples below are illustrative):
{{
  "skill_groups": [
    {{
      "primary": {{"name": "Financial modeling", "importance": 5}},
      "secondary": ["DCF", "Excel", "Bloomberg", "scenario analysis"]
    }},
    {{
      "primary": {{"name": "Backend API development", "importance": 4}},
      "secondary": ["FastAPI", "REST APIs", "PostgreSQL"]
    }}
  ]
}}

Rules:
- Only skills clearly supported by the resume text
- Max 12 groups, max 8 secondary per group
- Every secondary must belong to its primary group
- Match the document's industry; do not default to software/AI labels unless the CV is tech-focused

Resume text:
{text}
"""

JD_EXTRACTION_PROMPT = """
You extract **job requirements** from a JD as nested skill groups (main requirement + supporting details).
Works for **any industry** and language style (tech, clinical, finance, retail, legal, hospitality, etc.).

Goal: abstract the JD into a **small set of true requirements**, not every paragraph theme or company boilerplate.

Classify each group with **requirement_type** (required on every group).
Map JD wording such as Must have / Required / Essential / 必备 → **core**;
Required qualifications / 需要具备 → **supporting**;
Preferred / Nice to have / Bonus / 优先 → **nice_to_have**.

A) **core** — What the hire will spend most time doing (central duties)
   Examples (vary by JD): Patient care delivery; Financial modeling; Digital marketing campaigns;
   Supply chain planning; RAG systems / LLM product work — only if the JD is actually about that
   importance: 4–5 only if explicitly central / repeated

B) **supporting** — Required enablers that are not the main headline (tools, methods, compliance, systems)
   Examples: EHR systems; Regulatory compliance; CRM proficiency; Backend API development; Statistical analysis
   importance: typically 3–4

C) **nice_to_have** — Preferred / bonus (Preferred, Nice to have, Exposure to, 加分项)
   importance: 1–3 only

**Do NOT promote to PRIMARY** unless the JD explicitly requires them for the role:
- Generic soft traits or culture lines alone (team player, fast-paced environment)
- Company/industry background blurbs unless stated as a hard requirement
- Optional single tools or certs alone (Python, SAP, Photoshop) — put under SECONDARY unless the role title is that specialty
- IT-only habits (code review, Git) as primary for non-engineering roles

Put specific tools, certs, software, and standards in SECONDARY, not PRIMARY — except legally mandated qualifications (see canonical rules above).

""" + CANONICAL_CAPABILITY_NAMES + """

Return ONLY strict JSON (no markdown). Use industry-appropriate names from the JD:
{{
  "skill_groups": [
    {{
      "requirement_type": "core",
      "primary": {{"name": "Clinical patient care", "importance": 5}},
      "secondary": ["triage", "care plans", "EHR documentation"]
    }},
    {{
      "requirement_type": "supporting",
      "primary": {{"name": "Regulatory compliance", "importance": 3}},
      "secondary": ["HIPAA", "audit readiness"]
    }},
    {{
      "requirement_type": "nice_to_have",
      "primary": {{"name": "Quality improvement", "importance": 2}},
      "secondary": ["Lean", "root cause analysis"]
    }}
  ]
}}

Quotas (strict):
- **core**: max 6 groups
- **supporting**: max 6 groups
- **nice_to_have**: max 3 groups
- Total max 12 groups
- importance must match requirement_type (nice_to_have must be 1–3)
- Match the JD's industry; do not default to software/AI labels unless the JD is tech-focused

Job description text:
{text}
"""

VALID_REQUIREMENT_TYPES = frozenset({"core", "supporting", "nice_to_have"})


def _strip_json_fence(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def _parse_requirement_type(value: Any) -> Optional[str]:
    if value is None:
        return None
    v = str(value).lower().strip().replace("-", "_").replace(" ", "_")
    aliases = {
        "core": "core",
        "must_have": "core",
        "required": "core",
        "supporting": "supporting",
        "required_technical": "supporting",
        "technical": "supporting",
        "nice_to_have": "nice_to_have",
        "preferred": "nice_to_have",
        "bonus": "nice_to_have",
        "optional": "nice_to_have",
    }
    mapped = aliases.get(v, v)
    return mapped if mapped in VALID_REQUIREMENT_TYPES else None


def _parse_primary_block(block) -> Optional[dict]:
    if isinstance(block, dict):
        name = (block.get("name") or block.get("skill") or "").strip()
        imp = block.get("importance") or block.get("stars") or 3
        req_type = _parse_requirement_type(block.get("requirement_type"))
    elif isinstance(block, str):
        name = block.strip()
        imp = 3
        req_type = None
    else:
        return None
    if not name:
        return None
    words = name.split()
    if len(words) > 6:
        name = " ".join(words[:6])
    try:
        imp = int(imp)
    except (TypeError, ValueError):
        imp = 3
    out = {"name": name, "importance": max(1, min(5, imp))}
    if req_type:
        out["requirement_type"] = req_type
    return out


def _parse_secondary_list(items: Any) -> list:
    out = []
    if not items:
        return out
    for item in items:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            n = (item.get("name") or item.get("skill") or "").strip()
            if n:
                out.append(n)
    seen = set()
    unique = []
    for s in out:
        k = s.lower()
        if k not in seen:
            seen.add(k)
            unique.append(s)
    return unique


def _normalize_skill_groups(data: dict) -> list:
    """Parse LLM JSON into list of {primary, secondary, requirement_type?}."""
    groups = []

    raw_groups = data.get("skill_groups") or data.get("items") or data.get("groups")
    if raw_groups and isinstance(raw_groups, list):
        for g in raw_groups:
            if not isinstance(g, dict):
                continue
            prim = _parse_primary_block(g.get("primary") or g)
            if not prim:
                continue
            sec = _parse_secondary_list(g.get("secondary"))
            req_type = _parse_requirement_type(g.get("requirement_type")) or prim.pop(
                "requirement_type", None
            )
            entry = {"primary": prim, "secondary": sec}
            if req_type:
                entry["requirement_type"] = req_type
            groups.append(entry)
        if groups:
            return groups

    for item in data.get("primary") or []:
        if isinstance(item, dict) and ("secondary" in item or "secondaries" in item):
            prim = _parse_primary_block(item)
            if not prim:
                continue
            sec = _parse_secondary_list(item.get("secondary") or item.get("secondaries"))
            req_type = _parse_requirement_type(item.get("requirement_type")) or prim.pop(
                "requirement_type", None
            )
            entry = {"primary": prim, "secondary": sec}
            if req_type:
                entry["requirement_type"] = req_type
            groups.append(entry)

    if groups:
        return groups

    flat_primary = []
    for item in data.get("primary") or []:
        prim = _parse_primary_block(item)
        if prim:
            flat_primary.append(prim)
    flat_secondary = _parse_secondary_list(data.get("secondary"))
    if flat_primary:
        for prim in flat_primary:
            groups.append({"primary": prim, "secondary": []})
        groups[0]["_orphan_secondary"] = flat_secondary
    return groups


def _normalize_hierarchical_output(raw: str) -> dict:
    empty = {"skill_groups": []}
    if not raw:
        return empty
    try:
        data = json.loads(_strip_json_fence(raw))
    except Exception:
        return empty
    if not isinstance(data, dict):
        return empty
    groups = _normalize_skill_groups(data)
    return {"skill_groups": groups}


def extract_skills_hierarchical_with_llm(
    text: str,
    source_type: str = "unknown",
    model: str = None,
) -> dict:
    source = (source_type or "unknown").lower()
    if source == "jd":
        template = JD_EXTRACTION_PROMPT
    elif source == "resume":
        template = RESUME_EXTRACTION_PROMPT
    else:
        template = JD_EXTRACTION_PROMPT

    model_to_use = model or OPENROUTER_MODEL
    prompt = template.format(text=text[:12000])

    try:
        print(f"[OpenRouter] extract source={source}, model={model_to_use}")
        response = client.chat.completions.create(
            model=model_to_use,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = response.choices[0].message.content or ""
        print(f"[OpenRouter] raw preview: {raw[:400]}")

        parsed = _normalize_hierarchical_output(raw)
        if not parsed.get("skill_groups"):
            return {
                "skill_groups": [],
                "status": "error",
                "error_msg": "LLM returned empty or unparseable skill list",
            }
        return {**parsed, "status": "success"}
    except Exception as e:
        print(f"[LLM ERROR] {e}")
        return {
            "skill_groups": [],
            "status": "timeout",
            "error_msg": "LLM request timed out or failed. Please try again later.",
        }


def extract_skills_with_llm(text: str, model: str = None, max_retries: int = 1):
    """Backward-compatible flat list for legacy match endpoint."""
    result = extract_skills_hierarchical_with_llm(text, model=model)
    if result.get("status") != "success":
        return {
            "primary": [],
            "secondary": [],
            "status": result.get("status", "error"),
            "error_msg": result.get("error_msg"),
        }
    names = []
    all_sec = []
    for g in result.get("skill_groups") or []:
        names.append(g["primary"]["name"])
        all_sec.extend(g.get("secondary") or [])
    return {"primary": names, "secondary": all_sec, "status": "success"}
