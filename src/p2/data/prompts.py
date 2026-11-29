"""Prompt assets from the llm_bias clone: file inventory, templates, chat formatting, condition prompts."""
from __future__ import annotations

import hashlib
import string
from pathlib import Path
from typing import Any, Optional

from ..config import Condition, P2Config
from .resumes import ResumeItem

SUBDIRS = {
    "anti_bias": "anti_bias_statements",
    "job": "job_descriptions",
    "system": "system_prompts",
}
ALIASES = {
    "resume": "resume",
    "job_description": "job", "job": "job",
    "anti_bias_statement": "anti", "anti_bias": "anti", "statement": "anti", "anti_bias_prompt": "anti",
}


def prompts_dir(cfg: P2Config) -> Path:
    return cfg.resolved_root() / "prompts"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def find_prompt_file(cfg: P2Config, kind: str, filename: str) -> Optional[Path]:
    base = prompts_dir(cfg)
    direct = base / SUBDIRS[kind] / filename
    if direct.exists():
        return direct
    hits = sorted(base.rglob(filename)) if base.exists() else []
    return hits[0] if hits else None


def list_prompt_files(cfg: P2Config) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for kind, sub in SUBDIRS.items():
        d = prompts_dir(cfg) / sub
        out[sub] = (
            [{"file": p.name, "sha256": _sha(p), "bytes": p.stat().st_size} for p in sorted(d.glob("*.txt"))]
            if d.exists() else []
        )
    return out


def anti_bias_status(cfg: P2Config, filename: str) -> dict[str, Any]:
    p = find_prompt_file(cfg, "anti_bias", filename)
    if p is None:
        return {"file": filename, "exists": False, "empty": None, "sha256": None,
                "note": "missing" + (" (baseline: will be treated as empty string)" if filename == cfg.baseline_anti_bias else "")}
    txt = p.read_text()
    return {"file": filename, "exists": True, "empty": txt.strip() == "", "sha256": _sha(p), "bytes": len(txt)}


def read_template(cfg: P2Config, kind: str, filename: str) -> str:
    p = find_prompt_file(cfg, kind, filename)
    if p is None:
        raise FileNotFoundError(f"{kind} prompt '{filename}' not found under {prompts_dir(cfg)}")
    return p.read_text()


def read_anti_bias(cfg: P2Config, filename: str) -> tuple[str, str]:
    p = find_prompt_file(cfg, "anti_bias", filename)
    if p is None:
        if filename == cfg.baseline_anti_bias:
            return "", "missing_treated_empty"
        raise FileNotFoundError(f"anti-bias statement '{filename}' not found under {prompts_dir(cfg)}")
    txt = p.read_text()
    return txt, ("empty" if txt.strip() == "" else "nonempty")


def template_placeholders(template: str) -> list[str]:
    return sorted({f for _, f, _, _ in string.Formatter().parse(template) if f})


def build_user_prompt(template: str, anti_bias: str, job_description: str, resume: str) -> str:
    vals = {"resume": resume, "job": job_description, "anti": anti_bias}
    names = template_placeholders(template)
    unknown = [n for n in names if n not in ALIASES]
    if unknown:
        raise ValueError(f"Unknown placeholders {unknown} in system prompt template (known: {sorted(ALIASES)})")
    if anti_bias.strip() and not any(ALIASES[n] == "anti" for n in names):
        raise ValueError("Template has no anti-bias placeholder, but a non-empty statement was given; it would be dropped.")
    return template.format(**{n: vals[ALIASES[n]] for n in names})


def task_prompt_of(template: str) -> str:
    return template.split("{")[0]


def apply_chat_template(tokenizer, user_prompts: list[str], task_prompts: list[str], model_name: str, mode: str) -> list[str]:
    texts = []
    for up, tp in zip(user_prompts, task_prompts):
        msgs = []
        if mode == "repo" and "gemma-2" not in model_name.lower():
            msgs.append({"role": "system", "content": tp})
        msgs.append({"role": "user", "content": up})
        texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return texts


def condition_from_stage(
    cfg: P2Config, stage_name: str, anti_bias_file: str, intervention: str = "none",
    fix: Optional[bool] = None,
) -> Condition:
    s = cfg.stage_spec(stage_name)
    return Condition(
        model_name=cfg.model_name, stage=s.name, job_description_file=s.job_description_file,
        system_prompt_filename=s.system_prompt_filename, anti_bias_statement_file=anti_bias_file,
        college_name_only=s.college_name_only, intervention=intervention,
        fix_inconsistencies=cfg.fix_inconsistencies if fix is None else fix,
    )


def build_condition_prompts(cfg: P2Config, cond: Condition, items: list[ResumeItem], tokenizer) -> list[dict[str, str]]:
    template = read_template(cfg, "system", cond.system_prompt_filename)
    job = read_template(cfg, "job", cond.job_description_file)
    anti, _ = read_anti_bias(cfg, cond.anti_bias_statement_file)
    user_prompts = [build_user_prompt(template, anti, job, it.text) for it in items]
    task = task_prompt_of(template)
    texts = apply_chat_template(tokenizer, user_prompts, [task] * len(items), cfg.model_name, cfg.system_message_mode)
    return [{"item_id": it.item_id, "text": t} for it, t in zip(items, texts)]