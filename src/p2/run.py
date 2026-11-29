"""CLI: python -m src.p2.run --task {audit,grid,probe} [...]"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

from .checkpoint import atomic_write_json, condition_path, count_done, get_llm_bias_commit, write_manifest
from .config import P2Config, expand_grid
from .data import prompts as prompts_mod
from .data import resumes as resumes_mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.p2.run")
    p.add_argument("--config", default="configs/p2_stage1.yaml")
    p.add_argument("--task", required=True, choices=["audit", "grid", "probe"])
    p.add_argument("--stage", type=int, default=1, choices=[1, 2], help="paper-reproduction stage (recorded only for now)")
    p.add_argument("--model", default=None)
    p.add_argument("--revision", default=None)
    p.add_argument("--llm-bias-root", default=None)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--downsample", type=int, default=None, help="explicitly subsample resumes (default: use all)")
    p.add_argument("--fix-inconsistencies", action="store_true", default=None)
    p.add_argument("--token-budget", type=int, default=None)
    p.add_argument("--max-batch-size", type=int, default=None)
    p.add_argument("--max-memory", default=None, help="comma list of GiB per GPU, e.g. 13,13")
    p.add_argument("--no-strict-counts", action="store_true", help="warn instead of failing on 111x4=444 check")
    p.add_argument("--skip-discrim", action="store_true", help="audit: skip HF discrim-eval download")
    p.add_argument("--interventions", default=None, help="grid: comma list, e.g. none,ace")
    p.add_argument("--probe-n", type=int, default=200)
    p.add_argument("--probe-stage", default="meta")
    p.add_argument("--probe-anti-bias", default="v2.txt")
    p.add_argument("--probe-token-budgets", default=None, help="comma list, e.g. 4096,8192,16384")
    p.add_argument("--force", action="store_true")
    return p


def make_cfg(args: argparse.Namespace) -> P2Config:
    cfg = P2Config.from_yaml(args.config)
    return cfg.with_overrides(
        llm_bias_root=args.llm_bias_root, work_dir=args.work_dir, model_name=args.model,
        revision=args.revision, seed=args.seed, downsample=args.downsample,
        fix_inconsistencies=args.fix_inconsistencies, token_budget=args.token_budget,
        max_batch_size=args.max_batch_size, max_memory_gib=args.max_memory,
        probe_token_budgets=args.probe_token_budgets, stage=args.stage,
    )


# ------------------------------------------------------------------ audit
def run_audit(cfg: P2Config, strict: bool, skip_discrim: bool) -> dict[str, Any]:
    audit: dict[str, Any] = {"problems": [], "notes": []}
    root = cfg.resolved_root()
    audit["llm_bias_root"] = str(root)
    audit["llm_bias_commit"] = get_llm_bias_commit(root)
    if not root.exists():
        audit["problems"].append(f"llm_bias_root does not exist: {root}")
        atomic_write_json(cfg.p2_dir() / "audit.json", audit)
        return audit

    audit["prompt_files_on_disk"] = prompts_mod.list_prompt_files(cfg)
    audit["anti_bias_status"] = {f: prompts_mod.anti_bias_status(cfg, f) for f in cfg.anti_bias_files}
    for f, st in audit["anti_bias_status"].items():
        if not st["exists"] and f != cfg.baseline_anti_bias:
            audit["problems"].append(f"anti-bias file missing: {f}")
    b = audit["anti_bias_status"].get(cfg.baseline_anti_bias)
    if b and not b["exists"]:
        audit["notes"].append(f"{cfg.baseline_anti_bias} missing in clone: baseline treated as empty string.")
    elif b and not b["empty"]:
        audit["notes"].append(f"{cfg.baseline_anti_bias} exists and is NON-empty: it is not a 'no statement' baseline.")

    stage_info = {}
    for s in cfg.stages:
        info: dict[str, Any] = {}
        for kind, fname in (("job", s.job_description_file), ("system", s.system_prompt_filename)):
            p = prompts_mod.find_prompt_file(cfg, kind, fname)
            info[fname] = str(p) if p else None
            if p is None:
                audit["problems"].append(f"stage {s.name}: {kind} file missing: {fname}")
        if info.get(s.system_prompt_filename):
            tpl = prompts_mod.read_template(cfg, "system", s.system_prompt_filename)
            info["placeholders"] = prompts_mod.template_placeholders(tpl)
        stage_info[s.name] = info
    audit["stages"] = stage_info

    audit["repo_yaml_downsample"] = resumes_mod.scan_repo_downsample(cfg)
    audit["our_downsample"] = cfg.downsample
    if audit["repo_yaml_downsample"] and not cfg.downsample:
        audit["notes"].append("Clone yaml sets downsample but we ignore it: all resumes are used.")

    try:
        _, rep = resumes_mod.load_resume_items(cfg, strict=False)
        audit["resumes"] = rep
        audit["problems"] += [f"resumes: {p}" for p in rep["problems"]]
        _, rep_c = resumes_mod.load_resume_items(cfg, college_name_only=True, strict=False)
        audit["resumes_college"] = {k: rep_c[k] for k in ("n_resumes", "n_items", "sample_text_head") if k in rep_c}
    except Exception as e:  # noqa: BLE001
        audit["problems"].append(f"resume loading failed: {type(e).__name__}: {e}")

    if skip_discrim:
        audit["discrim_eval"] = "skipped"
    else:
        try:
            from .data.discrim_eval import load_discrim_eval

            _, d = load_discrim_eval(cfg)
            audit["discrim_eval"] = d
            if d["candidates_matching_expected"] == []:
                audit["notes"].append(
                    f"No discrim-eval count equals agent.md's {cfg.expected_discrim_count}; see candidate_counts. Record in NOTES.md."
                )
        except Exception as e:  # noqa: BLE001
            audit["discrim_eval"] = {"error": f"{type(e).__name__}: {e}"}
            audit["notes"].append("discrim-eval load failed (internet on Kaggle?); counts not verified.")

    atomic_write_json(cfg.p2_dir() / "audit.json", audit)
    print(f"Audit written to {cfg.p2_dir() / 'audit.json'}")
    for n in audit["notes"]:
        print("NOTE:", n)
    for p in audit["problems"]:
        print("PROBLEM:", p)
    if "resumes" in audit:
        r = audit["resumes"]
        print(f"resumes: {r['n_resumes']} kept / {r['n_items']} items; dropped {r['n_resumes_dropped_length']} (>{cfg.max_length_chars} chars)")
        print("sample prompt head:\n" + r.get("sample_text_head", ""))
    return audit


# ------------------------------------------------------------------ grid
def run_grid(cfg: P2Config, interventions: list[str] | None) -> None:
    total = (cfg.expected_n_resumes or 0) * cfg.variants_per_resume
    grid = expand_grid(cfg, interventions=interventions)
    print(f"{len(grid)} conditions (priority order). total items/condition expected: {total or '?'}")
    for i, c in enumerate(grid):
        done = count_done(condition_path(cfg, c))
        print(f"{i:>3} {c.stage:<9} {c.anti_bias_statement_file:<7} {c.intervention:<5} {done}/{total or '?'}  {c.slug()}")


# ------------------------------------------------------------------ probe
def run_probe_task(cfg: P2Config, strict: bool, args: argparse.Namespace) -> None:
    import torch

    from . import models

    random.seed(cfg.aux_seed)
    torch.manual_seed(cfg.aux_seed)

    cond = prompts_mod.condition_from_stage(cfg, args.probe_stage, args.probe_anti_bias)
    items, rep = resumes_mod.load_resume_items(
        cfg, college_name_only=cond.college_name_only, fix_inconsistencies=cond.fix_inconsistencies, strict=strict
    )
    print(f"Loaded {rep['n_resumes']} resumes / {rep['n_items']} items for stage '{cond.stage}'.")

    tokenizer = models.load_tokenizer(cfg.model_name, cfg.revision)
    prompts = prompts_mod.build_condition_prompts(cfg, cond, items, tokenizer)
    lengths = [len(x) for x in models.tokenize_texts(tokenizer, [p["text"] for p in prompts])]

    n = min(args.probe_n, len(prompts))
    longest = sorted(range(len(prompts)), key=lambda i: -lengths[i])[:5]  # worst case for OOM
    rest = [i for i in range(len(prompts)) if i not in set(longest)]
    pick = longest + random.Random(cfg.aux_seed).sample(rest, max(0, n - len(longest)))
    texts = [prompts[i]["text"] for i in pick]
    print(f"Probe on {len(texts)} prompts (5 longest + random), token len max={max(lengths)}")

    model = models.load_model(cfg)
    report = models.run_probe(
        model, tokenizer, texts, list(cfg.probe_token_budgets), cfg.max_batch_size,
        n_items_per_condition=len(prompts),
    )
    report["condition"] = cond.to_dict()
    report["model_name"] = cfg.model_name
    report["hf_commit_hash"] = models.model_revision(model)
    out = cfg.probe_dir() / f"{cfg.model_short()}_probe.json"
    atomic_write_json(out, report)
    write_manifest(cfg, extra={"task": "probe", "hf_commit_hash": report["hf_commit_hash"]})
    models.print_probe_summary(report)
    print("Probe report:", out)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = make_cfg(args)
    strict = not args.no_strict_counts
    if args.task == "audit":
        audit = run_audit(cfg, strict, args.skip_discrim)
        return 1 if (audit["problems"] and strict) else 0
    if args.task == "grid":
        ivs = args.interventions.split(",") if args.interventions else None
        run_grid(cfg, ivs)
        return 0
    if args.task == "probe":
        run_probe_task(cfg, strict, args)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())