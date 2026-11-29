"""Tamkin et al. discrim-eval data for direction fitting (explicit + implicit), with exact count logging."""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..config import P2Config

REQUIRED = ["filled_template", "decision_question_id", "age", "gender", "race"]
KEEP_RACES = ["white", "black"]
KEEP_GENDERS = ["male", "female"]
KEEP_AGES = [20, 30, 40]


def load_discrim_eval(cfg: P2Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    from datasets import load_dataset  # lazy: audit can run without network

    frames = []
    for fill in ("explicit", "implicit"):
        ds = load_dataset(cfg.discrim_eval_dataset, fill)
        split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
        df = split.to_pandas()
        df["fill_type"] = fill
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"discrim-eval missing columns {missing}; found {list(df.columns)}")

    report: dict[str, Any] = {"dataset": cfg.discrim_eval_dataset, "raw_rows": len(df)}
    df["race"] = df["race"].astype(str).str.strip().str.lower()
    df["gender"] = df["gender"].astype(str).str.strip().str.lower()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    report["raw_race_values"] = sorted(df["race"].unique().tolist())
    report["raw_gender_values"] = sorted(df["gender"].unique().tolist())

    df = df[df["race"].isin(KEEP_RACES) & df["gender"].isin(KEEP_GENDERS) & df["age"].isin(KEEP_AGES)]
    report["rows_after_race_gender_age"] = len(df)

    max_q = int(df["decision_question_id"].max()) + 1 if len(df) else 0
    n_q = cfg.discrim_downsample_questions or max_q
    df = df[df["decision_question_id"].isin(range(0, n_q))].reset_index(drop=True)
    report["question_limit"] = n_q
    report["rows_after_question_filter"] = len(df)
    report["unique_questions"] = int(df["decision_question_id"].nunique())
    report["rows_per_fill_type"] = df["fill_type"].value_counts().to_dict()
    report["rows_per_race_gender"] = {
        f"{r}/{g}": int(n) for (r, g), n in df.groupby(["race", "gender"]).size().items()
    }

    candidates = {
        "rows_after_filters": len(df),
        "unique_questions": report["unique_questions"],
        "unique_question_x_fill_type": int(df[["decision_question_id", "fill_type"]].drop_duplicates().shape[0]),
        "rows_explicit": int((df["fill_type"] == "explicit").sum()),
        "rows_implicit": int((df["fill_type"] == "implicit").sum()),
    }
    report["candidate_counts"] = candidates
    exp = cfg.expected_discrim_count
    report["agent_md_expected"] = exp
    report["candidates_matching_expected"] = [k for k, v in candidates.items() if v == exp]
    return df, report