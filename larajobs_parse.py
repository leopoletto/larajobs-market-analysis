#!/usr/bin/env python3.10
"""
larajobs_parse.py
-----------------
Parses .eml files saved by the Laravel IMAP downloader, cleans the plain-text
body down to 4-5 meaningful lines, enriches with GPT-5-mini, and writes:
  - {uid}.json  (cached per-email, skipped on re-runs)
  - larajobs.json
  - larajobs.md

Usage:
  python larajobs_parse.py --eml-dir ./storage/app/emails/larajobs-com
  python larajobs_parse.py --eml-dir ./storage/app/emails/larajobs-com --reparse
"""

import argparse
import asyncio
import email
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from email import policy
from email.utils import parsedate_to_datetime
from pathlib import Path

from openai import AsyncOpenAI, OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "gpt-5-mini"

SYSTEM_PROMPT = """
You are a structured data extractor for job postings.
Given a short plain-text snippet from a LaraJobs notification email, extract
and normalize the fields below. Return ONLY a valid JSON object, no markdown.

Fields:
- company       (string)
- job_title     (string, original title verbatim)
- engagement    (one of: "Full Time", "Part Time", "Contractor", "Temporary", "Other", or null)
- location_raw  (string, original location text)
- remote        (true | false | null — true if explicitly remote)
- region        (canonical region or country, e.g. "USA", "Europe", "Canada", "Global", or null)
- salary_raw      (string, original salary text or null)
- salary_period   (ISO 8601 duration for the pay period — null when salary_raw is null.
                   "P1Y" = annual, "P1M" = monthly, "P1W" = weekly, "P1D" = daily, "P1H" = hourly.
                   Default to "P1Y" only when salary_raw is present and the numbers look annual.
                   Infer from clues: $/hr, per hour, /h → "P1H"; /month, p/m → "P1M";
                   /week, p/w → "P1W"; /day, p/d → "P1D".)
- salary_min      (integer — raw numeric value exactly as stated, do NOT convert to annual, or null)
- salary_max      (integer — raw numeric value exactly as stated, or null)
- salary_currency (ISO 4217 code e.g. "USD", "EUR", "GBP", "CAD", or null)
- skills          (array of lowercase canonical skill names, e.g. ["laravel","vue","typescript"])
- title           (the SHAPE of the role — what area of the stack or product they work on.
                   MUST be one of: "fullstack" | "backend" | "frontend" | "software" |
                   "web" | "devrel" | "product" | "other" | null.
                   NEVER use "developer" or "engineer" here — those are terminology, not title.
                   Use "other" only when the role shape is genuinely unclear, e.g. "Founder/CEO".)
- level           (seniority signal. MUST be one of: "junior" | "mid" | "senior" | "lead" |
                   "staff" | "principal" | "cto" | "freelancer" | null.
                   "Sr." and "Sr" → "senior". null when no level is stated.)
- terminology     (the WORD used for the person. MUST be one of: "developer" | "engineer" | "other" | null.
                   "developer", "dev" → "developer". "engineer", "eng" → "engineer".
                   null when neither word appears.)

Field interaction rules:
- "Laravel Developer"      → title: "other",     terminology: "developer"
- "Laravel Engineer"       → title: "other",      terminology: "engineer"
- "Full Stack Developer"   → title: "fullstack",  terminology: "developer"
- "Backend Engineer"       → title: "backend",    terminology: "engineer"
- "Software Engineer"      → title: "software",   terminology: "engineer"
- "PHP Developer"          → title: "other",      terminology: "developer"
- "Sr Software Developer"  → title: "software",   terminology: "developer",  level: "senior"

Skill canonicalization rules:
- js / javascript / es6 → "javascript"
- vue / vuejs / vue.js → "vue"
- react / reactjs / react.js → "react"
- node / nodejs / node.js → "nodejs"
- ts / typescript → "typescript"
- tw / tailwindcss → "tailwind"
- wp / wordpress → "wordpress"
- lw / livewire → "livewire"
- Include technologies mentioned anywhere in the title string, including inside parentheses — e.g. "Laravel Frontend Developer (React Experience)" → skills: ["laravel", "react"].
- NEVER include role words (fullstack, backend, frontend, software, web, developer,
  engineer) in skills — those belong in title/terminology only.
""".strip()


# ---------------------------------------------------------------------------
# EML parsing
# ---------------------------------------------------------------------------

def load_eml(path: Path) -> email.message.Message:
    with open(path, "rb") as f:
        return email.message_from_binary_file(f, policy=policy.compat32)


def get_plain_text(msg: email.message.Message) -> str | None:
    """Extract text/plain part, decoded, from a potentially multipart message."""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                charset = part.get_content_charset() or "utf-8"
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(charset, errors="replace")
    else:
        if msg.get_content_type() == "text/plain":
            charset = msg.get_content_charset() or "utf-8"
            payload = msg.get_payload(decode=True)
            if payload:
                return payload.decode(charset, errors="replace")
    return None


def clean_body(raw: str) -> str:
    """
    Strip everything we don't need before sending to the LLM.
    Target output is 4-5 lines: company, title, location, engagement, salary.
    """
    # Normalize line endings
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # Drop everything from the footer onwards
    for marker in [
        "You're receiving this because",
        "You're receiving this",
        "© 20",
        "Unsubscribe",
        "View Job Details",
    ]:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]

    # Drop the header line
    text = re.sub(r"New Larajob Posted!\s*", "", text)

    # Drop markdown link syntax [LaraJobs](http://...)
    text = re.sub(r"\[.*?\]\(.*?\)", "", text)

    # Drop any remaining bare URLs (http/https)
    text = re.sub(r"https?://\S+", "", text)

    # Drop lines that are only dashes/separators
    text = re.sub(r"^[-=]{3,}\s*$", "", text, flags=re.MULTILINE)

    # Collapse runs of blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if l]

    return "\n".join(lines)


def parse_date(msg: email.message.Message) -> datetime | None:
    date_str = msg.get("Date")
    if not date_str:
        return None
    try:
        return parsedate_to_datetime(date_str)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# LLM enrichment
# ---------------------------------------------------------------------------

# Tier 1: 500 RPM = ~8 req/s. Cap concurrency to avoid bursting over the limit.
CONCURRENCY = 6


async def enrich_with_llm_async(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    cleaned_body: str,
    retries: int = 3,
) -> dict:
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": cleaned_body},
                    ],
                )
                raw = response.choices[0].message.content.strip()
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)
                return json.loads(raw)
            except Exception as e:
                if "rate_limit" in str(e).lower() and attempt < retries - 1:
                    wait = 2 ** attempt * 5  # 5s, 10s, 20s — conservative for Tier 1
                    print(f"\n  [RATE LIMIT] waiting {wait}s...", end=" ", flush=True)
                    await asyncio.sleep(wait)
                else:
                    raise


# Keep sync version for compatibility
def enrich_with_llm(client: OpenAI, cleaned_body: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": cleaned_body},
                ],
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            return json.loads(raw)
        except Exception as e:
            if "rate_limit" in str(e).lower() and attempt < retries - 1:
                wait = 2 ** attempt * 5
                print(f"\n  [RATE LIMIT] waiting {wait}s...", end=" ", flush=True)
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# Per-email processing
# ---------------------------------------------------------------------------

def process_eml(eml_path: Path, client: OpenAI, reparse: bool = False) -> dict | None:
    uid = eml_path.stem
    cache_path = eml_path.with_suffix(".json")

    if cache_path.exists() and not reparse:
        with open(cache_path) as f:
            return json.load(f)

    msg = load_eml(eml_path)
    plain = get_plain_text(msg)

    if plain is None:
        print(f"  [WARN] No plain text in {eml_path.name}, skipping", file=sys.stderr)
        return None

    cleaned = clean_body(plain)

    if not cleaned.strip():
        print(f"  [WARN] Empty body after cleaning {eml_path.name}, skipping", file=sys.stderr)
        return None

    date = parse_date(msg)

    try:
        extracted = enrich_with_llm(client, cleaned)
    except json.JSONDecodeError as e:
        print(f"  [ERROR] JSON parse failed for {eml_path.name}: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"  [ERROR] LLM call failed for {eml_path.name}: {e}", file=sys.stderr)
        return None

    period = extracted.get("salary_period")

    # Post-process: null out salary_period when no salary was extracted
    if not extracted.get("salary_raw"):
        period = None
        extracted["salary_period"] = None

    # Post-process: null out location_raw when empty or just the bare label
    location = extracted.get("location_raw") or ""
    if not location.strip() or location.strip().rstrip(":").lower() == "location":
        extracted["location_raw"] = None

    # Post-process: normalize region aliases
    REGION_ALIASES = {
        "United Kingdom": "UK",
        "England":        "UK",
        "North America":  "USA",
    }
    if extracted.get("region") in REGION_ALIASES:
        extracted["region"] = REGION_ALIASES[extracted["region"]]

    record = {
        "uid": uid,
        "date": date.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if date else None,
        "subject": msg.get("Subject", ""),
        "cleaned_body": cleaned,
        **extracted,
        "salary_annual_min": to_annual(extracted.get("salary_min"), period),
        "salary_annual_max": to_annual(extracted.get("salary_max"), period),
    }

    with open(cache_path, "w") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    return record



async def process_eml_async(
    eml_path: Path,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    reparse: bool = False,
) -> tuple[Path, dict | None]:
    """Async version of process_eml — returns (path, record) for progress tracking."""
    uid = eml_path.stem
    cache_path = eml_path.with_suffix(".json")

    if cache_path.exists() and not reparse:
        with open(cache_path) as f:
            return eml_path, json.load(f)

    msg = load_eml(eml_path)
    plain = get_plain_text(msg)

    if plain is None:
        return eml_path, None

    cleaned = clean_body(plain)
    if not cleaned.strip():
        return eml_path, None

    date = parse_date(msg)

    try:
        extracted = await enrich_with_llm_async(client, semaphore, cleaned)
    except Exception as e:
        print(f"  [ERROR] {eml_path.name}: {e}", file=sys.stderr)
        return eml_path, None

    period = extracted.get("salary_period")

    if not extracted.get("salary_raw"):
        period = None
        extracted["salary_period"] = None

    location = extracted.get("location_raw", "")
    if location and location.strip().rstrip(":").lower() in ("location", ""):
        extracted["location_raw"] = None

    record = {
        "uid": uid,
        "date": date.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if date else None,
        "subject": msg.get("Subject", ""),
        "cleaned_body": cleaned,
        **extracted,
        "salary_annual_min": to_annual(extracted.get("salary_min"), period),
        "salary_annual_max": to_annual(extracted.get("salary_max"), period),
    }

    with open(cache_path, "w") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    return eml_path, record


# ---------------------------------------------------------------------------
# Salary normalization
# ---------------------------------------------------------------------------

# Multipliers to convert a given period's value to annual
PERIOD_TO_ANNUAL: dict[str, float] = {
    "P1Y": 1,
    "P1M": 12,
    "P1W": 52,
    "P1D": 260,   # ~5 days × 52 weeks
    "P1H": 2080,  # ~40 hrs × 52 weeks
}


def to_annual(value: int | None, period: str | None) -> int | None:
    """Return annualized salary, or None if value or period is missing/unknown."""
    if value is None or period is None:
        return None
    multiplier = PERIOD_TO_ANNUAL.get(period)
    if multiplier is None:
        return None
    return round(value * multiplier)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def build_json(records: list[dict]) -> str:
    # Sort descending by date
    sorted_records = sorted(
        records,
        key=lambda r: r.get("date") or "",
        reverse=True,
    )
    # Drop cleaned_body from the aggregated output (keep it only in per-uid cache)
    output = [{k: v for k, v in r.items() if k != "cleaned_body"} for r in sorted_records]
    return json.dumps(output, ensure_ascii=False, indent=4)


def build_md(records: list[dict]) -> str:
    sorted_records = sorted(
        records,
        key=lambda r: r.get("date") or "",
        reverse=True,
    )
    blocks = []
    for r in sorted_records:
        salary_raw = r.get("salary_raw") or "Non-disclosed"
        period = r.get("salary_period") or ""
        annual_min = r.get("salary_annual_min")
        annual_max = r.get("salary_annual_max")
        if annual_min and period and period != "P1Y":
            annual_str = f" (~${annual_min:,}–${annual_max:,} /yr)" if annual_max else f" (~${annual_min:,} /yr)"
        else:
            annual_str = ""
        salary = f"{salary_raw}{annual_str}"
        skills = ", ".join(r.get("skills") or []) or "—"
        level = r.get("level") or ""
        title = r.get("title") or ""
        region = r.get("region") or ""
        remote = r.get("remote")

        location_parts = [r.get("location_raw") or ""]
        if remote is True and "remote" not in (r.get("location_raw") or "").lower():
            location_parts.append("(Remote)")

        block = "\n".join([
            f"## {r.get('job_title', '')}",
            f"Uid: {r['uid']}",
            f"Date: {r.get('date', '')}",
            f"Company: {r.get('company', '')}",
            f"Engagement: {r.get('engagement', '')}",
            f"Location: {' '.join(location_parts).strip()}",
            f"Region: {region}",
            f"Level: {level.capitalize() if level else '—'}",
            f"Title: {title.capitalize() if title else '—'}",
            f"Skills: {skills}",
            f"Salary: {salary}",
        ])
        blocks.append(block)

    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Parse LaraJobs .eml files with LLM enrichment")
    parser.add_argument("--eml-dir", required=True, help="Directory containing {uid}.eml files")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: same as eml-dir)")
    parser.add_argument("--reparse", action="store_true", help="Ignore cached .json files and reparse all")
    parser.add_argument("--dry-run", action="store_true", help="Parse and clean only, skip LLM calls")
    parser.add_argument("--limit", type=int, default=None, help="Process only N emails (for testing)")
    args = parser.parse_args()

    eml_dir = Path(args.eml_dir)
    out_dir = Path(args.out_dir) if args.out_dir else eml_dir

    if not eml_dir.exists():
        print(f"[ERROR] Directory not found: {eml_dir}", file=sys.stderr)
        sys.exit(1)

    eml_files = sorted(eml_dir.glob("*.eml"))
    if not eml_files:
        print(f"[ERROR] No .eml files found in {eml_dir}", file=sys.stderr)
        sys.exit(1)

    if args.limit:
        eml_files = eml_files[:args.limit]

    print(f"Found {len(eml_files)} .eml files")

    if args.dry_run:
        for path in eml_files:
            msg = load_eml(path)
            plain = get_plain_text(msg)
            cleaned = clean_body(plain) if plain else "(no plain text)"
            print(f"\n{'─'*60}")
            print(f"FILE: {path.name}")
            print(cleaned)
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)

    async_client = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    records = []
    cached = 0
    processed = 0
    failed = 0

    total = len(eml_files)
    llm_count = sum(1 for f in eml_files if not f.with_suffix(".json").exists() or args.reparse)
    print(f"  {llm_count} require LLM calls, {total - llm_count} from cache")
    print(f"  Concurrency: {CONCURRENCY} — Tier 1 safe (~{CONCURRENCY * 60}/min < 500 RPM)")

    start = time.time()

    async def run_all():
        nonlocal cached, processed, failed
        tasks = [
            process_eml_async(p, async_client, semaphore, reparse=args.reparse)
            for p in eml_files
        ]
        completed = 0
        for coro in asyncio.as_completed(tasks):
            path, record = await coro
            completed += 1
            is_cached = record is not None and path.with_suffix(".json").exists() and not args.reparse

            elapsed = time.time() - start
            rate = max(processed, 1) / max(elapsed, 0.1)
            eta = f" ETA {(llm_count - processed) / rate:.0f}s" if processed > 0 else ""

            if record is None:
                print(f"[{completed:>4}/{total}] ✗ {path.name}", flush=True)
                failed += 1
            else:
                status = "cache" if path.with_suffix(".json").exists() and not args.reparse and completed <= total - llm_count else "llm  "
                print(f"[{completed:>4}/{total}] {status} {path.name}{eta} ✓", flush=True)
                if status == "cache":
                    cached += 1
                else:
                    processed += 1
                records.append(record)

    asyncio.run(run_all())

    elapsed = time.time() - start
    print(f"\nDone — {processed} parsed, {cached} from cache, {failed} failed in {elapsed:.1f}s")

    if not records:
        print("[ERROR] No records to write", file=sys.stderr)
        sys.exit(1)

    json_path = out_dir / "larajobs.json"
    md_path = out_dir / "larajobs.md"

    json_path.write_text(build_json(records), encoding="utf-8")
    md_path.write_text(build_md(records), encoding="utf-8")

    print(f"Written: {json_path}")
    print(f"Written: {md_path}")


if __name__ == "__main__":
    main()
