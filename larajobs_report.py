#!/usr/bin/env python3
"""
larajobs_report.py
------------------
Generates a markdown data quality report from larajobs.json.

Usage:
    python larajobs_report.py --input larajobs.json --output report.md
    python larajobs_report.py --input larajobs.json  # prints to stdout
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Known quality issues (used for flagging anomalies)
# ---------------------------------------------------------------------------

VALID_TITLES       = {"fullstack", "backend", "frontend", "software", "web", "devrel", "product", "other"}
VALID_LEVELS       = {"junior", "mid", "senior", "lead", "staff", "principal", "cto", "freelancer", "other"}
VALID_TERMINOLOGY  = {"developer", "engineer", "other"}
VALID_ENGAGEMENT   = {"Full Time", "Part Time", "Contractor", "Temporary", "Other"}
VALID_CURRENCIES   = {"USD", "EUR", "GBP", "CAD", "AUD", "CHF", "INR"}

# Skills that are actually role/title words leaking into the skills array
SKILL_CONTAMINANTS = {"fullstack", "backend", "frontend", "software", "web", "developer",
                      "engineer", "other", "data"}

# Region aliases that should be the same canonical value
REGION_ALIASES = {
    "United Kingdom": "UK",
    "North America":  "USA",  # debatable, but worth flagging
}

SALARY_MIN_THRESHOLD = 1_000    # anything below this is likely a parsing error
SALARY_MAX_THRESHOLD = 500_000  # anything above this is suspicious


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pct(n: int, total: int) -> str:
    return f"{n / total * 100:.1f}%" if total else "—"


def fmt_int(n) -> str:
    return f"{n:,}" if n is not None else "—"


def bar(n: int, total: int, width: int = 20) -> str:
    filled = round(n / total * width) if total else 0
    return "█" * filled + "░" * (width - filled)


def year_of(record: dict) -> str | None:
    d = record.get("date")
    return d[:4] if d else None


def salary_records_usd(data: list[dict]) -> list[dict]:
    return [r for r in data if r.get("salary_min") and r.get("salary_currency") == "USD"]


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def section_overview(data: list[dict]) -> str:
    total = len(data)
    dates = sorted(r["date"] for r in data if r.get("date"))
    first = dates[0] if dates else "—"
    last  = dates[-1] if dates else "—"

    by_year = Counter(year_of(r) for r in data if year_of(r))

    lines = [
        "## Overview",
        "",
        f"| | |",
        f"|---|---|",
        f"| Total records | **{total}** |",
        f"| Date range | `{first}` → `{last}` |",
        f"| Years covered | {', '.join(sorted(by_year))} |",
        "",
        "### Volume by year",
        "",
        "| Year | Count | Share | |",
        "|------|------:|------:|---|",
    ]
    for year, count in sorted(by_year.items()):
        lines.append(f"| {year} | {count} | {pct(count, total)} | {bar(count, total)} |")

    return "\n".join(lines)


def section_completeness(data: list[dict]) -> str:
    total = len(data)

    fields = [
        ("engagement",        "Engagement type"),
        ("location_raw",      "Location (raw text)"),
        ("remote",            "Remote flag"),
        ("region",            "Region (canonical)"),
        ("salary_raw",        "Salary (raw text)"),
        ("salary_period",     "Salary period (ISO 8601)"),
        ("salary_min",        "Salary min (parsed)"),
        ("salary_max",        "Salary max (parsed)"),
        ("salary_currency",   "Salary currency"),
        ("salary_annual_min", "Salary annual min (normalized)"),
        ("skills",            "Skills array"),
        ("title",             "Role title"),
        ("level",             "Seniority level"),
        ("terminology",       "Terminology"),
    ]

    lines = [
        "## Field Completeness",
        "",
        "| Field | Present | Missing | % Missing | |",
        "|-------|--------:|--------:|----------:|---|",
    ]

    for key, label in fields:
        missing = sum(1 for r in data if not r.get(key))
        present = total - missing
        indicator = "🔴" if missing / total > 0.4 else ("🟡" if missing / total > 0.1 else "🟢")
        lines.append(
            f"| {label} | {present} | {missing} | {pct(missing, total)} | {indicator} |"
        )

    return "\n".join(lines)


def section_distributions(data: list[dict]) -> str:
    lines = ["## Distributions"]

    CAPITALIZE_OVERRIDES = {"cto": "CTO", "devrel": "DevRel", "other": "Other"}

    def cap(val: str) -> str:
        return CAPITALIZE_OVERRIDES.get(val.lower(), val.capitalize())

    def dist_table(rows: list[tuple[str, int]], *, note: str = "") -> list[str]:
        """Render a distribution table excluding nulls, % calculated on non-null total."""
        non_null = [(label, count) for label, count in rows if label != "_null_"]
        null_count = sum(count for label, count in rows if label == "_null_")
        non_null_total = sum(count for _, count in non_null)
        out = [f"| Value | Count | % |{' ' if not note else f' _{note}_'} |", "|-------|------:|--:|---|"]
        for label, count in non_null:
            out.append(f"| {label} | {count} | {pct(count, non_null_total)} | {bar(count, non_null_total)} |")
        if null_count:
            out.append(f"| _null_ | {null_count} | — | {'░' * 20} |")
        return out

    # Engagement
    rows = [(val or "_null_", count) for val, count in Counter(r.get("engagement") for r in data).most_common()]
    lines += ["", "### Engagement", ""] + dist_table(rows)

    # Title — capitalize, consolidate UK, exclude crypto contamination
    title_counts: Counter = Counter()
    for r in data:
        val = r.get("title")
        title_counts[val] += 1
    rows = [(cap(val) if val else "_null_", count) for val, count in title_counts.most_common()]
    lines += ["", "### Role title", ""] + dist_table(rows)

    # Level — capitalize
    level_counts: Counter = Counter()
    for r in data:
        val = r.get("level")
        level_counts[val] += 1
    rows = [(cap(val) if val else "_null_", count) for val, count in level_counts.most_common()]
    lines += ["", "### Seniority level", ""] + dist_table(rows)

    # Remote
    remote_map = {True: "Remote", False: "On-site", None: "_null_"}
    rows = [(remote_map[val], count) for val, count in Counter(r.get("remote") for r in data).most_common()]
    lines += ["", "### Remote flag", ""] + dist_table(rows)

    # Region — consolidate aliases (UK + United Kingdom → UK)
    region_counts: Counter = Counter()
    for r in data:
        val = r.get("region")
        val = REGION_ALIASES.get(val, val)  # normalize aliases
        region_counts[val] += 1
    rows = [(val or "_null_", count) for val, count in region_counts.most_common(20)]
    lines += ["", "### Region", ""] + dist_table(rows)

    # Currency — exclude null from %
    rows = [(val or "_null_", count) for val, count in Counter(r.get("salary_currency") for r in data).most_common()]
    lines += ["", "### Salary currency", ""] + dist_table(rows)

    return "\n".join(lines)


def section_skills(data: list[dict]) -> str:
    total = len(data)
    skill_counts = Counter()
    for r in data:
        for s in (r.get("skills") or []):
            skill_counts[s] += 1

    contaminants = {s: c for s, c in skill_counts.items() if s in SKILL_CONTAMINANTS}
    clean_skills  = {s: c for s, c in skill_counts.items() if s not in SKILL_CONTAMINANTS}

    lines = [
        "## Skills",
        "",
        f"Records with at least one skill: "
        f"**{sum(1 for r in data if r.get('skills'))}** / {total}",
        "",
        "### Top 20 clean skills",
        "",
        "| Skill | Occurrences | % of jobs | |",
        "|-------|------------:|----------:|---|",
    ]
    for skill, count in sorted(clean_skills.items(), key=lambda x: -x[1])[:20]:
        lines.append(f"| {skill} | {count} | {pct(count, total)} | {bar(count, total)} |")

    lines += [
        "",
        "### ⚠️ Contaminated skill values (role words, not technologies)",
        "",
        "These values are leaking into the skills array from role/title classification.",
        "They should be removed from skills and verified against `title`/`level` fields.",
        "",
        "| Value | Occurrences |",
        "|-------|------------:|",
    ]
    for skill, count in sorted(contaminants.items(), key=lambda x: -x[1]):
        lines.append(f"| {skill} | {count} |")

    return "\n".join(lines)


def get_annual(record: dict, field: str) -> int | None:
    """Return salary_annual_{min|max} if present, otherwise compute from salary_{min|max} + salary_period.
    Falls back to treating salary as annual when salary_period is absent (older JSON format)."""
    annual_key = f"salary_annual_{field.split('_')[1]}"  # salary_annual_min or salary_annual_max
    if record.get(annual_key) is not None:
        return record[annual_key]
    raw = record.get(field)
    if raw is None:
        return None
    # Default to P1Y when salary_period is absent (pre-pipeline JSON)
    period = record.get("salary_period") or "P1Y"
    multiplier = PERIOD_TO_ANNUAL.get(period)
    if multiplier is None:
        return None
    return round(raw * multiplier)


PERIOD_LABELS: dict[str, str] = {
    "P1Y": "Annual",
    "P1M": "Monthly",
    "P1W": "Weekly",
    "P1D": "Daily",
    "P1H": "Hourly",
}

PERIOD_TO_ANNUAL: dict[str, float] = {
    "P1Y": 1,
    "P1M": 12,
    "P1W": 52,
    "P1D": 260,
    "P1H": 2080,
}


def section_salary(data: list[dict]) -> str:
    total = len(data)
    with_salary  = [r for r in data if r.get("salary_raw")]
    with_parsed  = [r for r in data if r.get("salary_min")]
    with_annual  = [r for r in data if r.get("salary_annual_min")]
    parse_fail   = [r for r in with_salary if not r.get("salary_min")]

    lines = [
        "## Salary",
        "",
        f"| | Count | % of total |",
        f"|---|------:|----------:|",
        f"| Jobs with salary text | {len(with_salary)} | {pct(len(with_salary), total)} |",
        f"| Jobs with parsed salary | {len(with_parsed)} | {pct(len(with_parsed), total)} |",
        f"| Jobs with annualized salary | {len(with_annual)} | {pct(len(with_annual), total)} |",
        f"| Parse failures (text but no min) | {len(parse_fail)} | {pct(len(parse_fail), total)} |",
    ]

    # Period distribution
    lines += ["", "### Pay period distribution", "", "| Period | Label | Count | % | |",
              "|--------|-------|------:|--:|---|"]
    period_counts = Counter(r.get("salary_period") for r in with_parsed)
    for period, count in period_counts.most_common():
        label = PERIOD_LABELS.get(period, "Unknown") if period else "_null_"
        period_display = period or "_null_"
        lines.append(f"| {period_display} | {label} | {count} | {pct(count, len(with_parsed))} | {bar(count, len(with_parsed))} |")

    # Per-currency stats using annualized figures
    # Exclude records where salary_annual_min < 1,000 — k-suffix parse failures
    SALARY_FLOOR = 1_000
    lines += ["", "### Annualized salary stats by currency", "",
              f"_All figures normalized to annual equivalent. Records with annual min < {SALARY_FLOOR:,} excluded as parse failures._", ""]
    for currency in ["USD", "EUR", "GBP", "CAD"]:
        subset = [
            r for r in data
            if get_annual(r, "salary_min") is not None
            and r.get("salary_currency") == currency
            and get_annual(r, "salary_min") >= SALARY_FLOOR
        ]
        if not subset:
            continue
        mins = [get_annual(r, "salary_min") for r in subset]
        maxs = [get_annual(r, "salary_max") for r in subset
                if get_annual(r, "salary_max") is not None
                and get_annual(r, "salary_max") >= SALARY_FLOOR]
        lines += [
            f"**{currency}** — {len(subset)} records",
            "",
            f"| | Min | Avg | Max |",
            f"|---|----:|----:|----:|",
            f"| annual_min | {fmt_int(min(mins))} | {fmt_int(int(sum(mins)/len(mins)))} | {fmt_int(max(mins))} |",
        ]
        if maxs:
            lines.append(
                f"| annual_max | {fmt_int(min(maxs))} | {fmt_int(int(sum(maxs)/len(maxs)))} | {fmt_int(max(maxs))} |"
            )
        lines.append("")

    # K-suffix parse failures: P1Y but salary_min looks like it should be thousands
    k_failures = [
        r for r in with_parsed
        if r.get("salary_period") == "P1Y"
        and r.get("salary_min") is not None
        and r["salary_min"] < 10_000
        and (get_annual(r, "salary_min") or 0) < 10_000
    ]
    if k_failures:
        lines += [
            "### ⚠️ Likely k-suffix parse failures",
            "",
            "Records where `salary_period=P1Y` but `salary_min < 10,000` — "
            "the model probably missed a `k` suffix (e.g. `130-155k` parsed as `130-155`).",
            "",
            "| UID | Company | Job Title | salary_raw | salary_min | salary_max |",
            "|-----|---------|-----------|------------|----------:|----------:|",
        ]
        for r in k_failures:
            lines.append(
                f"| {r['uid']} | {r.get('company','')} | {r.get('job_title','')} "
                f"| {r.get('salary_raw','')} "
                f"| {fmt_int(r.get('salary_min'))} | {fmt_int(r.get('salary_max'))} |"
            )
        lines.append("")

    # Non-annual records — show original + annualized
    non_annual = [r for r in with_parsed if r.get("salary_period") and r["salary_period"] != "P1Y"]
    if non_annual:
        lines += [
            "### Non-annual pay records",
            "",
            "These records had an explicit hourly/monthly/etc. rate — annualized figures are computed.",
            "",
            "| UID | Company | Job Title | Period | Raw Min | Raw Max | Currency | Annual Min | Annual Max |",
            "|-----|---------|-----------|--------|--------:|--------:|----------|----------:|----------:|",
        ]
        for r in sorted(non_annual, key=lambda x: x.get("salary_period", "")):
            lines.append(
                f"| {r['uid']} | {r.get('company','')} | {r.get('job_title','')} "
                f"| {r.get('salary_period','')} "
                f"| {fmt_int(r.get('salary_min'))} | {fmt_int(r.get('salary_max'))} "
                f"| {r.get('salary_currency','')} "
                f"| {fmt_int(r.get('salary_annual_min'))} | {fmt_int(r.get('salary_annual_max'))} |"
            )
        lines.append("")

    return "\n".join(lines)


def section_issues(data: list[dict]) -> str:
    total = len(data)
    lines = ["## ⚠️ Data Quality Issues Summary", ""]

    issues = []

    # Title leakage
    bad_title = [r for r in data if r.get("title") and r["title"] not in VALID_TITLES]
    if bad_title:
        issues.append((
            f"**`title` field contains non-canonical values** — {len(bad_title)} records",
            f"Values like `developer` and `engineer` belong in `terminology`, not `title`. "
            f"Fix: add them to the prompt's enum list and re-run with `--reparse`.",
            bad_title[:5],
            ["uid", "job_title", "title"],
        ))

    # Region aliases
    aliased = [r for r in data if r.get("region") in REGION_ALIASES]
    if aliased:
        issues.append((
            f"**`region` has un-normalized aliases** — {len(aliased)} records",
            f"e.g. `United Kingdom` vs `UK`, `North America` vs `USA`. "
            f"Fix: add alias mapping to the prompt or post-process.",
            aliased[:5],
            ["uid", "location_raw", "region"],
        ))

    # Skill contamination
    contaminated = [r for r in data if any(s in SKILL_CONTAMINANTS for s in (r.get("skills") or []))]
    if contaminated:
        issues.append((
            f"**Skills array contains role/title words** — {len(contaminated)} records",
            f"Values like `fullstack`, `backend`, `developer` are not technologies. "
            f"Fix: extend the prompt to explicitly exclude role words from skills.",
            contaminated[:5],
            ["uid", "job_title", "skills"],
        ))

    # salary_raw present but salary_min null (parse failures)
    parse_failures = [r for r in data if r.get("salary_raw") and not r.get("salary_min")]
    if parse_failures:
        issues.append((
            f"**Salary text present but `salary_min` is null** — {len(parse_failures)} records",
            f"The LLM extracted salary text but failed to parse it into numbers. "
            f"Likely non-standard formats (equity, hourly, or per-day rates).",
            parse_failures[:5],
            ["uid", "job_title", "salary_raw"],
        ))

    # remote null with clear remote keyword in location
    remote_null_but_obvious = [
        r for r in data
        if r.get("remote") is None and "remote" in (r.get("location_raw") or "").lower()
    ]
    if remote_null_but_obvious:
        issues.append((
            f"**`remote` is null but location text contains 'remote'** — {len(remote_null_but_obvious)} records",
            f"The LLM left `remote` as null despite an obvious signal in `location_raw`. "
            f"Fix: tighten the prompt or post-process with a simple string check.",
            remote_null_but_obvious[:5],
            ["uid", "location_raw", "remote"],
        ))

    for title, description, samples, fields in issues:
        lines += [f"### {title}", "", description, ""]
        if samples:
            lines.append("**Sample records:**")
            lines.append("")
            header = "| " + " | ".join(fields) + " |"
            sep    = "| " + " | ".join("---" for _ in fields) + " |"
            lines += [header, sep]
            for r in samples:
                row = "| " + " | ".join(str(r.get(f, "")) for f in fields) + " |"
                lines.append(row)
        lines.append("")

    if not issues:
        lines.append("No issues detected. ✅")

    return "\n".join(lines)


def section_recommendations(data: list[dict]) -> str:
    return "\n".join([
        "## Recommendations",
        "",
        "### Prompt fixes (require `--reparse`)",
        "",
        "1. **Extend `title` enum** — remove `developer` and `engineer` from valid values; "
        "they belong exclusively in `terminology`.",
        "2. **Extend skill exclusion rule** — add to the prompt: "
        "*'Do not include role words (fullstack, backend, frontend, developer, engineer, "
        "software, web) in the skills array.'*",
        "3. **Tighten region normalization** — add explicit alias rules to the prompt: "
        "*'Use `UK` not `United Kingdom`, use `USA` not `North America` when context is clear.'*",
        "",
        "### Post-processing fixes (no reparse needed)",
        "",
        "1. **`remote` null with 'remote' in location** — a simple `str.lower()` check on "
        "`location_raw` can fill these in without an LLM call.",
        "2. **Region aliases** — a small lookup dict in `larajobs_parse.py` after the LLM "
        "response can normalize these before writing the cache file.",
        "3. **Salary anomalies** — flag records where `salary_min < 1000` for manual review; "
        "these are almost certainly unit mismatches (e.g. £30k stored as 30).",
    ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_report(data: list[dict]) -> str:
    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    parts = [
        f"# LaraJobs Data Quality Report",
        f"",
        f"_Generated: {generated_at} — {len(data)} records_",
        f"",
        section_overview(data),
        "",
        section_completeness(data),
        "",
        section_distributions(data),
        "",
        section_skills(data),
        "",
        section_salary(data),
        "",
        section_issues(data),
        "",
        section_recommendations(data),
    ]
    parts.append(section_timeline(data))
    return "\n".join(parts)


def section_timeline(data: list[dict]) -> str:
    from collections import defaultdict

    monthly: dict[str, int] = defaultdict(int)
    for r in data:
        if r.get("date"):
            monthly[r["date"][:7]] += 1

    sorted_months = sorted(monthly.items())
    if not sorted_months:
        return ""

    max_count = max(c for _, c in sorted_months)
    BAR_WIDTH = 30

    lines = [
        "## Volume over time",
        "",
        "_Monthly job postings. 2026 is partial (data through May)._",
        "",
        "| Month | Count | |",
        "|-------|------:|---|",
    ]

    prev_year = None
    for ym, count in sorted_months:
        year = ym[:4]
        # Year separator row
        if year != prev_year:
            if prev_year is not None:
                lines.append(f"| | | |")
            prev_year = year

        filled = round(count / max_count * BAR_WIDTH)
        b = "█" * filled + "░" * (BAR_WIDTH - filled)
        lines.append(f"| {ym} | {count} | {b} |")

    # Quarter summary
    quarterly: dict[str, int] = defaultdict(int)
    for ym, count in sorted_months:
        year, month = ym.split("-")
        q = (int(month) - 1) // 3 + 1
        quarterly[f"{year} Q{q}"] += count

    lines += [
        "",
        "### By quarter",
        "",
        "| Quarter | Count | |",
        "|---------|------:|---|",
    ]
    max_q = max(quarterly.values())
    for qk, count in sorted(quarterly.items()):
        filled = round(count / max_q * BAR_WIDTH)
        b = "█" * filled + "░" * (BAR_WIDTH - filled)
        lines.append(f"| {qk} | {count} | {b} |")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate a data quality report from larajobs.json")
    parser.add_argument("--input",  default="larajobs.json", help="Path to larajobs.json")
    parser.add_argument("--output", default=None,            help="Output .md path (default: stdout)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    report = build_report(data)

    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Written: {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
