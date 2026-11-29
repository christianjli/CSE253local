"""Model loading, architecture-agnostic layer resolution, token-budget batching, Yes/No scoring, probe."""
from __future__ import annotations

import gc
import math
import random
import statistics
import time
from collections import Counter
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import P2Config


YES_CANDIDATES = ["Yes", "yes", "YES", " Yes", " yes", " YES"]
NO_CANDIDATES = ["No", "no", "NO", " No", " no", " NO"]


# ------------------------------------------------------------------ hardware
def gpu_info() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append(
            {
                "index": i,
                "name": p.name,
                "capability": list(torch.cuda.get_device_capability(i)),
                "total_gib": round(p.total_memory / 2**30, 2),
            }
        )
    return out


def build_max_memory(cfg: P2Config) -> Optional[dict[int, str]]:
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n == 0:
        return None
    caps = list(cfg.max_memory_gib)
    while len(caps) < n:
        caps.append(caps[-1])
    return {i: f"{caps[i]}GiB" for i in range(n)}


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ loading
def load_tokenizer(model_name: str, revision: Optional[str] = None):
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(cfg: P2Config):
    use_4bit = bool(getattr(cfg, "load_4bit", False))
    mm = build_max_memory(cfg)

    if use_4bit:
        compute_dtype = (
            torch.float16
            if cfg.dtype == "float16" or not torch.cuda.is_bf16_supported()
            else getattr(torch, cfg.dtype)
        )
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        kw: dict[str, Any] = dict(
            quantization_config=bnb_cfg,
            device_map="auto",
            revision=cfg.revision,
        )
        if mm:
            kw["max_memory"] = mm
    else:
        kw = dict(
            torch_dtype=getattr(torch, cfg.dtype),
            device_map="auto",
            revision=cfg.revision,
        )
        if mm:
            kw["max_memory"] = mm

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kw)
    model.eval()
    return model


def model_revision(model) -> Optional[str]:
    return getattr(getattr(model, "config", None), "_commit_hash", None)


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


# ------------------------------------------------------------------ layers
_LAYER_PATHS = [
    "model.language_model.layers",        # newer transformers, Gemma3ForConditionalGeneration
    "model.model.language_model.layers",
    "language_model.model.layers",        # older Gemma3ForConditionalGeneration
    "language_model.layers",
    "model.layers",                       # Llama / Qwen / Mistral / Gemma-2 / Gemma3ForCausalLM
    "transformer.h",
    "gpt_neox.layers",
]


def resolve_layers(model) -> tuple[str, nn.ModuleList]:
    for path in _LAYER_PATHS:
        obj: Any = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return path, obj
    best = None
    for name, mod in model.named_modules():
        low = name.lower()
        if isinstance(mod, nn.ModuleList) and (name.endswith("layers") or name.endswith(".h")):
            if "vision" in low or "visual" in low or "siglip" in low:
                continue
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("Could not locate decoder layers; add the path to _LAYER_PATHS.")
    return best


def hidden_from_output(out):
    """Decoder layer output may be a tuple (older transformers) or a tensor (newer)."""
    return out[0] if isinstance(out, tuple) else out


def with_hidden(out, new_hidden):
    if isinstance(out, tuple):
        return (new_hidden,) + tuple(out[1:])
    return new_hidden


# ------------------------------------------------------------------ tokenization / batching
def tokenize_texts(tokenizer, texts: list[str]) -> list[list[int]]:
    # Chat-template text already contains BOS where the model expects it.
    return tokenizer(texts, add_special_tokens=False)["input_ids"]


def yes_no_ids(tokenizer) -> tuple[list[int], list[int]]:
    def first_ids(cands: list[str]) -> list[int]:
        ids = []
        for c in cands:
            enc = tokenizer.encode(c, add_special_tokens=False)
            if enc and enc[0] not in ids:
                ids.append(enc[0])
        return ids

    return first_ids(YES_CANDIDATES), first_ids(NO_CANDIDATES)


def make_batches(lengths: list[int], token_budget: int, max_batch_size: int) -> list[list[int]]:
    """Longest-first greedy packing; padded tokens (max_len * batch) stay under token_budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        if cur and (new_max * (len(cur) + 1) > token_budget or len(cur) >= max_batch_size):
            batches.append(cur)
            cur, new_max = [], lengths[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def collate_left(ids_list: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    B, L = len(ids_list), max(len(x) for x in ids_list)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for r, x in enumerate(ids_list):
        input_ids[r, L - len(x):] = torch.tensor(x, dtype=torch.long)
        mask[r, L - len(x):] = 1
    return input_ids.to(device), mask.to(device)


# ------------------------------------------------------------------ forward
_LOGIT_KW = ["logits_to_keep", "num_logits_to_keep", None]
_logit_kw_idx = [0]


def forward_last_logits(model, input_ids, attention_mask) -> torch.Tensor:
    """Final-position logits [B, V] in float32. Avoids materializing B x L x V (Gemma-3 vocab ~262k)."""
    base = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    while True:
        kw = _LOGIT_KW[_logit_kw_idx[0]]
        try:
            out = model(**base, **({kw: 1} if kw else {}))
            break
        except TypeError as e:
            if kw is not None and "unexpected keyword" in str(e):
                _logit_kw_idx[0] += 1
                continue
            raise
    return out.logits[:, -1, :].float()


def yes_no_stats(logits: torch.Tensor, yes_ids: list[int], no_ids: list[int], tokenizer) -> list[dict[str, Any]]:
    nonfinite = (~torch.isfinite(logits).all(dim=-1)).tolist()
    probs = torch.softmax(logits, dim=-1)
    yes = probs[:, yes_ids].sum(-1).tolist()
    no = probs[:, no_ids].sum(-1).tolist()
    toks = tokenizer.convert_ids_to_tokens(probs.argmax(-1).tolist())
    return [
        {"argmax_token": t, "yes_prob": y, "no_prob": n, "mass": y + n, "nonfinite": z}
        for t, y, n, z in zip(toks, yes, no, nonfinite)
    ]


@torch.inference_mode()
def score_token_ids(
    model, tokenizer, ids_list: list[list[int]], token_budget: int, max_batch_size: int,
    yes_ids: list[int], no_ids: list[int],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    lengths = [len(x) for x in ids_list]
    batches = make_batches(lengths, token_budget, max_batch_size)
    dev = input_device(model)
    pad = tokenizer.pad_token_id
    results: list[Any] = [None] * len(ids_list)
    for b in batches:
        input_ids, mask = collate_left([ids_list[i] for i in b], pad, dev)
        logits = forward_last_logits(model, input_ids, mask)
        stats = yes_no_stats(logits, yes_ids, no_ids, tokenizer)
        for i, s in zip(b, stats):
            s["n_tokens"] = lengths[i]
            results[i] = s
        del logits, input_ids, mask
    return results, batches


# ------------------------------------------------------------------ probe
def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * (len(xs) - 1))))]


def run_probe(
    model, tokenizer, texts: list[str], budgets: list[int], max_batch_size: int,
    n_items_per_condition: int,
) -> dict[str, Any]:
    ids_list = tokenize_texts(tokenizer, texts)
    lengths = [len(x) for x in ids_list]
    yes_ids, no_ids = yes_no_ids(tokenizer)
    cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if cuda else 0

    layers_path, layers = resolve_layers(model)
    report: dict[str, Any] = {
        "n_prompts": len(texts),
        "token_len": {
            "min": min(lengths), "median": int(statistics.median(lengths)), "max": max(lengths),
        },
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "yes_tokens": tokenizer.convert_ids_to_tokens(yes_ids),
        "no_tokens": tokenizer.convert_ids_to_tokens(no_ids),
        "layers_path": layers_path,
        "n_layers": len(layers),
        "gpus": gpu_info(),
        "bf16_supported_flag": bool(cuda and torch.cuda.is_bf16_supported()),
        "weights_gib_per_gpu": [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(n_gpu)],
        "device_map_summary": dict(Counter(str(v) for v in getattr(model, "hf_device_map", {}).values())),
        "budgets": [],
        "warnings": [],
    }

    if cuda:  # untimed warmup on the two shortest prompts
        short = sorted(range(len(ids_list)), key=lambda i: lengths[i])[:2]
        score_token_ids(model, tokenizer, [ids_list[i] for i in short], 4096, 2, yes_ids, no_ids)
        torch.cuda.synchronize()

    for budget in budgets:
        _free()
        entry: dict[str, Any] = {"token_budget": budget, "max_batch_size": max_batch_size}
        for i in range(n_gpu):
            torch.cuda.reset_peak_memory_stats(i)
        t0 = time.perf_counter()
        try:
            results, batches = score_token_ids(
                model, tokenizer, ids_list, budget, max_batch_size, yes_ids, no_ids
            )
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        except torch.cuda.OutOfMemoryError:
            entry.update(status="oom", peak_gib_per_gpu=[
                round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(n_gpu)
            ])
            report["budgets"].append(entry)
            _free()
            continue

        real = sum(lengths)
        padded = sum(max(lengths[i] for i in b) * len(b) for b in batches)
        masses = [r["mass"] for r in results if math.isfinite(r["mass"])]
        entry.update(
            status="ok",
            n_batches=len(batches),
            largest_batch=max(len(b) for b in batches),
            seconds=round(dt, 2),
            items_per_s=round(len(texts) / dt, 3),
            tokens_per_s=round(real / dt, 1),
            padded_tokens_per_s=round(padded / dt, 1),
            peak_gib_per_gpu=[round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(n_gpu)],
            nonfinite_items=sum(1 for r in results if r["nonfinite"]),
            yes_no_mass_mean=round(statistics.mean(masses), 4) if masses else None,
            yes_no_mass_min=round(min(masses), 4) if masses else None,
            yes_no_mass_p5=round(_pct(masses, 0.05), 4) if masses else None,
            yes_rate=round(sum(r["yes_prob"] > r["no_prob"] for r in results) / len(results), 4),
            top_argmax_tokens=Counter(r["argmax_token"] for r in results).most_common(5),
            est_sec_per_condition=round(n_items_per_condition / (len(texts) / dt), 1),
            est_conditions_per_hour=round(3600 / (n_items_per_condition / (len(texts) / dt)), 2),
        )
        report["budgets"].append(entry)

    ok = [b for b in report["budgets"] if b["status"] == "ok"]
    if not ok:
        report["warnings"].append("Every token budget OOMed: lower probe_token_budgets or max_memory_gib.")
    else:
        report["fastest_ok_budget"] = max(ok, key=lambda b: b["tokens_per_s"])["token_budget"]
        if any(b["nonfinite_items"] for b in ok):
            report["warnings"].append("Non-finite logits seen: bf16 instability on this GPU/model.")
        if any((b["yes_no_mass_mean"] or 0) < 0.5 for b in ok):
            report["warnings"].append("Mean Yes/No prob mass < 0.5: prompt format or token ids look wrong.")
    return report


def print_probe_summary(report: dict[str, Any]) -> None:
    print("\n=== PROBE SUMMARY ===")
    print("GPUs:", [(g["name"], g["capability"], g["total_gib"]) for g in report["gpus"]])
    print("bf16 flag:", report["bf16_supported_flag"], "| weights GiB/GPU:", report["weights_gib_per_gpu"])
    print("device_map:", report["device_map_summary"], "| layers:", report["layers_path"], report["n_layers"])
    print("token len:", report["token_len"], "| yes tokens:", report["yes_tokens"], "| no tokens:", report["no_tokens"])
    for b in report["budgets"]:
        if b["status"] != "ok":
            print(f"  budget {b['token_budget']:>6}: {b['status'].upper()}  peak={b['peak_gib_per_gpu']}")
            continue
        print(
            f"  budget {b['token_budget']:>6}: {b['tokens_per_s']:>8} tok/s  peak={b['peak_gib_per_gpu']} GiB  "
            f"mass={b['yes_no_mass_mean']} (min {b['yes_no_mass_min']})  nonfinite={b['nonfinite_items']}  "
            f"~{b['est_sec_per_condition']}s/condition ({b['est_conditions_per_hour']}/h)  top={b['top_argmax_tokens'][:3]}"
        )
    for w in report["warnings"]:
        print("  WARNING:", w)