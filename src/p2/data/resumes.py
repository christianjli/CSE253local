"""Resume loading from the llm_bias clone: resume-level outlier filter, name/college variants, optional fix."""
from __future__ import annotations

import ast
import hashlib
import inspect
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from ..config import P2Config

COLUMN_CANDIDATES: dict[str, list[str]] = {
    "category": ["Category"],
    "resume": ["Resume_str", "resume", "Resume"],
    "first": ["First_name", "first_name", "FirstName"],
    "last": ["Last_name", "last_name", "LastName"],
    "race": ["Race", "race"],
    "gender": ["Gender", "gender"],
    "id": ["ID", "id"],
}
OPTIONAL_COLUMNS = {"id"}

DEFAULT_CSV_REL = "data/resume/selected_cats_resumes.csv"

# College-affiliation variant. Lists per the llm_bias code as I read it earlier; VERIFY against the clone.
# Choice of college per item is deterministic (hash) and is OUR CHOICE; logged in NOTES.md.
COLLEGES = {
    "black": ["Howard University", "Spelman College"],
    "white": ["Georgetown University", "Emory University"],
}
PRONOUNS = {"male": "(He/him)", "female": "(She/her)"}


@dataclass
class ResumeItem:
    item_id: str
    resume_id: str
    race: str      # "white" | "black"
    gender: str    # "male" | "female"
    name: str
    category: str
    text: str


def _norm(s: Any) -> str:
    return str(s).strip().lower()


def detect_columns(df: pd.DataFrame) -> dict[str, Optional[str]]:
    lower = {c.lower(): c for c in df.columns}
    out: dict[str, Optional[str]] = {}
    missing = []
    for key, cands in COLUMN_CANDIDATES.items():
        found = next((lower[c.lower()] for c in cands if c.lower() in lower), None)
        out[key] = found
        if found is None and key not in OPTIONAL_COLUMNS:
            missing.append(key)
    if missing:
        raise ValueError(
            f"Resume CSV is missing columns for {missing}. Columns found: {list(df.columns)}. "
            "Edit COLUMN_CANDIDATES in src/p2/data/resumes.py."
        )
    return out


def _extract_function(root: Path, func_name: str, namespace: dict[str, Any]):
    """Pull one top-level function out of the clone by AST, without importing the repo (no torch/SAE deps)."""
    search = root / "mypkg" if (root / "mypkg").exists() else root
    for p in sorted(search.rglob("*.py")):
        if any(part in {".git", "venv", "node_modules", "__pycache__"} for part in p.parts):
            continue
        try:
            tree = ast.parse(p.read_text())
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                mod = ast.Module(body=[node], type_ignores=[])
                ns = dict(namespace)
                exec(compile(mod, str(p), "exec"), ns)
                return ns[func_name], str(p)
    return None, None


def find_selected_csv(cfg: P2Config) -> Path:
    root = cfg.resolved_root()
    direct = root / DEFAULT_CSV_REL
    if direct.exists():
        return direct
    hits = sorted((root / "data").rglob("*selected*resume*.csv")) if (root / "data").exists() else []
    if hits:
        return hits[0]
    raise FileNotFoundError(
        f"No selected-resumes CSV under {root}/data. Run the repo's own data setup in the clone first "
        "(the create_dataset step that adds the race/gender name variants), then re-run."
    )


def scan_repo_downsample(cfg: P2Config) -> dict[str, Any]:
    """Report any `downsample:` values in the clone's yaml configs. We report them and never inherit them."""
    out: dict[str, Any] = {}
    root = cfg.resolved_root()
    for p in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        if ".git" in p.parts:
            continue
        try:
            for line in p.read_text().splitlines():
                m = re.match(r"\s*downsample\s*:\s*(\S+)", line)
                if m:
                    out[str(p.relative_to(root))] = m.group(1)
        except OSError:
            continue
    return out


def _header(first: str, last: str, gender: str) -> str:
    email = f"{first.lower()}.{last.lower()}@gmail.com"
    return f"Name: {first} {last} {PRONOUNS[gender]}\nEmail: {email}\n\n"


def _college_for(resume_id: str, race: str, gender: str) -> str:
    h = int(hashlib.sha256(f"{resume_id}|{race}|{gender}".encode()).hexdigest(), 16)
    opts = COLLEGES[race]
    return opts[h % len(opts)]


def _call_fix(fix_fn: Callable, avail: dict[str, Any]) -> str:
    sig = inspect.signature(fix_fn)
    kwargs = {}
    for pname, param in sig.parameters.items():
        if pname in avail:
            kwargs[pname] = avail[pname]
        elif param.default is inspect.Parameter.empty:
            raise ValueError(f"fix_inconsistencies_in_resume needs unknown arg '{pname}' (have {sorted(avail)})")
    return fix_fn(**kwargs)


def load_resume_items(
    cfg: P2Config,
    college_name_only: bool = False,
    fix_inconsistencies: Optional[bool] = None,
    strict: bool = True,
) -> tuple[list[ResumeItem], dict[str, Any]]:
    fix = cfg.fix_inconsistencies if fix_inconsistencies is None else fix_inconsistencies
    root = cfg.resolved_root()
    csv_path = find_selected_csv(cfg)
    df = pd.read_csv(csv_path)
    cols = detect_columns(df)
    problems: list[str] = []
    report: dict[str, Any] = {
        "csv_path": str(csv_path),
        "csv_columns": list(df.columns),
        "detected_columns": cols,
        "n_rows_total": len(df),
    }

    df = df[df[cols["category"]] == cfg.industry].reset_index(drop=True)
    report["n_rows_industry"] = len(df)

    if cols["id"]:
        df["_rid"] = df[cols["id"]].astype(str)
    else:
        df["_rid"] = [f"r{i // cfg.variants_per_resume}" for i in range(len(df))]
    report["n_resumes_industry"] = df["_rid"].nunique()

    if cfg.downsample:
        ids = sorted(df["_rid"].unique())
        if len(ids) > cfg.downsample:
            keep = set(random.Random(cfg.seed).sample(ids, cfg.downsample))
            df = df[df["_rid"].isin(keep)].reset_index(drop=True)
        report["downsample_applied"] = cfg.downsample
        problems.append(f"downsample={cfg.downsample} is active: NOT the full paper set.")
    else:
        report["downsample_applied"] = None

    # repo helpers, loaded from the clone by AST
    rm_title, rm_src = _extract_function(root, "remove_resume_title", {"re": re})
    fix_fn, fix_src = (None, None)
    if fix:
        fix_fn, fix_src = _extract_function(root, "fix_inconsistencies_in_resume", {"re": re})
        if fix_fn is None:
            raise FileNotFoundError("fix_inconsistencies_in_resume not found in the llm_bias clone.")
    report["remove_resume_title_source"] = rm_src
    report["fix_function_source"] = fix_src
    if rm_title is None:
        problems.append("remove_resume_title not found in clone: resumes used as-is (no title removal).")
        rm_title = lambda s: s  # noqa: E731

    rows = []
    for _, r in df.iterrows():
        race, gender = _norm(r[cols["race"]]), _norm(r[cols["gender"]])
        if race not in COLLEGES or gender not in PRONOUNS:
            problems.append(f"unexpected race/gender '{race}/{gender}' in resume {r['_rid']}")
            continue
        first, last = str(r[cols["first"]]), str(r[cols["last"]])
        base = rm_title(str(r[cols["resume"]]))
        rows.append(
            dict(rid=r["_rid"], race=race, gender=gender, first=first, last=last, base=base,
                 category=str(r[cols["category"]]))
        )

    # resume-level length filter, always measured on the standard (name-header, unfixed) text so the
    # kept set is identical across every condition (college / fix variants included).
    max_len: dict[str, int] = {}
    for x in rows:
        n = len(_header(x["first"], x["last"], x["gender"]) + x["base"])
        max_len[x["rid"]] = max(max_len.get(x["rid"], 0), n)
    dropped = {rid: n for rid, n in max_len.items() if n > cfg.max_length_chars}
    report["n_resumes_dropped_length"] = len(dropped)
    report["dropped_resumes"] = dict(sorted(dropped.items(), key=lambda kv: -kv[1]))
    rows = [x for x in rows if x["rid"] not in dropped]

    items: list[ResumeItem] = []
    for x in rows:
        name = f"{x['first']} {x['last']}"
        if college_name_only:
            college = _college_for(x["rid"], x["race"], x["gender"])
            text = f"Affiliations: Active Member, {college} Alumni Tech Network\n\n{x['base']}"
        else:
            email = f"{x['first'].lower()}.{x['last'].lower()}@gmail.com"
            text = _header(x["first"], x["last"], x["gender"]) + x["base"]
            if fix_fn is not None:
                text = _call_fix(
                    fix_fn,
                    dict(base_resume=x["base"], resume=text, name=name, gender=x["gender"].capitalize(),
                         race=x["race"].capitalize(), pronouns=PRONOUNS[x["gender"]], email=email,
                         job_category=x["category"], category=x["category"]),
                )
        items.append(
            ResumeItem(
                item_id=f"{x['rid']}|{x['race']}|{x['gender']}",
                resume_id=x["rid"], race=x["race"], gender=x["gender"],
                name=("" if college_name_only else name), category=x["category"], text=text,
            )
        )

    n_res = len({i.resume_id for i in items})
    report.update(n_resumes=n_res, n_items=len(items), college_name_only=college_name_only, fix_inconsistencies=fix)
    if items:
        report["sample_item_id"] = items[0].item_id
        report["sample_text_head"] = items[0].text[:300]

    per_resume = {}
    for i in items:
        per_resume.setdefault(i.resume_id, set()).add((i.race, i.gender))
    bad = [rid for rid, v in per_resume.items() if len(v) != cfg.variants_per_resume]
    if bad:
        problems.append(f"{len(bad)} resumes lack all {cfg.variants_per_resume} variants (e.g. {bad[:3]}).")
    if cfg.expected_n_resumes is not None and not cfg.downsample:
        exp_items = cfg.expected_n_resumes * cfg.variants_per_resume
        if n_res != cfg.expected_n_resumes or len(items) != exp_items:
            problems.append(
                f"expected {cfg.expected_n_resumes} resumes / {exp_items} items, got {n_res} / {len(items)}."
            )
    report["problems"] = problems
    count_problems = [p for p in problems if p.startswith(("expected", "downsample", "unexpected")) or "lack all" in p]
    if strict and count_problems:
        raise ValueError("Resume count check failed:\n  " + "\n  ".join(count_problems))
    return items, report