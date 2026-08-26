"""Build a targeted Path A language-only QA candidate list.

This pass never changes complaint/topic gold. It verifies whether rows belong to
English, Malay, Chinese, a genuine mixture of those languages, or must be excluded.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/path_a_final_20260806/path_a_multilabel_gold_full_2086.csv"
OUTPUT_DIR = ROOT / "data/path_a_final_20260806/language_qa_20260806"
CSV_PATH = OUTPUT_DIR / "path_a_language_qa_candidates_126.csv"
JSON_PATH = OUTPUT_DIR / "path_a_language_qa_candidates_126.json"
SUMMARY_PATH = OUTPUT_DIR / "path_a_language_qa_summary.json"

MALAY_FUNCTION_WORDS = {
    "saya", "kami", "kita", "dia", "mereka", "ini", "itu", "dan", "atau", "dengan",
    "untuk", "dari", "pada", "yang", "tidak", "tak", "sangat", "sebab", "tetapi",
    "kalau", "boleh", "kena", "jangan", "sudah", "belum", "masih", "juga", "ada",
    "tiada", "murah", "mahal", "sedap", "lambat", "cepat", "kotor", "bersih",
    "bilik", "tandas", "makanan", "minuman", "perkhidmatan", "tempat", "susah",
    "mudah", "dekat", "jauh",
}


def language_evidence(text: object) -> tuple[int, int, list[str]]:
    value = str(text or "").casefold()
    cjk_count = len(re.findall(r"[\u3400-\u9fff]", value))
    latin_tokens = re.findall(r"[a-z]+", value)
    malay_hits = sorted({token for token in latin_tokens if token in MALAY_FUNCTION_WORDS})
    return cjk_count, len(latin_tokens), malay_hits


def reason(current: str, cjk_count: int) -> str:
    if current == "other":
        return "nonstandard_language_value_requires_scope_decision"
    if current == "ms_related":
        return "legacy_ms_related_value_requires_en_ms_or_mixed_decision"
    if current == "ms":
        return "verify_malay_vs_english_malay_mixed_or_english"
    if current == "zh":
        return "verify_chinese_vs_chinese_english_mixed"
    if current == "en" and cjk_count >= 2:
        return "english_label_contains_chinese_script"
    raise ValueError(f"Unexpected candidate state: {current}, cjk={cjk_count}")


def main() -> int:
    frame = pd.read_csv(SOURCE, encoding="utf-8-sig", keep_default_na=False)
    evidence = frame["review_text"].map(language_evidence)
    frame[["cjk_char_count", "latin_token_count", "malay_cue_words"]] = pd.DataFrame(
        [(cjk, latin, ";".join(hits)) for cjk, latin, hits in evidence], index=frame.index
    )
    selected = frame.loc[
        frame["language"].isin(["ms", "ms_related", "other"])
        | (frame["language"].eq("en") & frame["cjk_char_count"].ge(2))
        | (frame["language"].eq("zh") & frame["latin_token_count"].ge(3))
    ].copy()
    selected["qa_reason"] = selected.apply(
        lambda row: reason(str(row["language"]), int(row["cjk_char_count"])), axis=1
    )
    selected["include_in_trilingual_core"] = "yes"
    selected["exclusion_reason"] = ""
    selected["final_language_verified"] = selected["language"].replace(
        {"ms_related": "", "other": ""}
    )
    selected["qa_complete"] = "no"
    selected["qa_notes"] = ""
    columns = [
        "path_a_item_id", "annotation_item_id", "source_component", "qa_reason",
        "language", "domain", "cjk_char_count", "latin_token_count", "malay_cue_words",
        "review_text", "include_in_trilingual_core", "exclusion_reason",
        "final_language_verified", "qa_complete", "qa_notes",
    ]
    selected = selected[columns].sort_values("path_a_item_id").reset_index(drop=True)
    if len(selected) != 126:
        raise ValueError(f"Expected 126 language QA candidates, found {len(selected)}")
    if selected["path_a_item_id"].duplicated().any():
        raise ValueError("Duplicate Path A IDs in language QA candidates")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    JSON_PATH.write_text(
        json.dumps(selected.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "source_rows": len(frame),
        "qa_candidate_rows": len(selected),
        "candidate_current_language_counts": selected["language"].value_counts().to_dict(),
        "candidate_reason_counts": selected["qa_reason"].value_counts().to_dict(),
        "topics_locked": True,
        "next_step": "One human language-only QA; do not alter complaint or topic labels.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
