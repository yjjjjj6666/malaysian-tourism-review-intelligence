#!/usr/bin/env python3
"""Create Malay machine-translation drafts from English training-only gold rows.

The output is an annotation aid, not final gold data. Human reviewers must check
meaning and topic preservation before any row can be added to training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "translation_id",
    "text",
    "source_language",
    "target_language",
    "machine_translation_malay",
    "translation_status",
    "training_only",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        default="facebook/nllb-200-distilled-600M",
        help="Hugging Face sequence-to-sequence model.",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-source-length", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def is_blank(value: object) -> bool:
    return pd.isna(value) or not str(value).strip()


def validate_source(frame: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame.empty:
        raise ValueError("The translation source is empty.")
    if frame["translation_id"].isna().any() or frame["translation_id"].duplicated().any():
        raise ValueError("translation_id must be non-empty and unique.")
    if not frame["source_language"].astype(str).str.lower().eq("en").all():
        raise ValueError("Every source row must be English (source_language=en).")
    if not frame["target_language"].astype(str).str.lower().eq("ms").all():
        raise ValueError("Every target row must be Malay (target_language=ms).")
    if not frame["training_only"].astype(str).str.lower().eq("yes").all():
        raise ValueError("Every translation row must be marked training_only=yes.")
    if frame["text"].map(is_blank).any():
        raise ValueError("Source text contains blank rows.")


def restore_checkpoint(source: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return source
    previous = pd.read_csv(output_path, keep_default_na=False)
    if "translation_id" not in previous or previous["translation_id"].duplicated().any():
        raise ValueError("The resume file has invalid translation_id values.")
    previous = previous.set_index("translation_id")
    result = source.copy()
    for column in (
        "machine_translation_malay",
        "human_corrected_malay",
        "translation_status",
        "meaning_preserved",
        "labels_preserved",
        "reviewer_notes",
    ):
        if column not in result or column not in previous:
            continue
        mapped = result["translation_id"].map(previous[column])
        result[column] = mapped.where(mapped.astype(str).str.strip().ne(""), result[column])
    return result


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source = pd.read_csv(args.input_csv, keep_default_na=False)
    validate_source(source)
    frame = restore_checkpoint(source, args.output_csv) if args.resume else source.copy()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    print(f"Loading {args.model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, src_lang="eng_Latn")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()

    target_token_id = tokenizer.convert_tokens_to_ids("zsm_Latn")
    if target_token_id is None or target_token_id == tokenizer.unk_token_id:
        raise ValueError("The tokenizer does not expose the NLLB Malay token zsm_Latn.")

    pending = [
        index
        for index, value in frame["machine_translation_malay"].items()
        if is_blank(value)
    ]
    print(f"Rows: {len(frame)}; pending translations: {len(pending)}")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(pending), args.batch_size):
        indices = pending[start : start + args.batch_size]
        texts = frame.loc[indices, "text"].astype(str).tolist()
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_source_length,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=target_token_id,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                do_sample=False,
            )
        translations = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for index, translation in zip(indices, translations, strict=True):
            frame.at[index, "machine_translation_malay"] = translation.strip()
            if is_blank(frame.at[index, "translation_status"]):
                frame.at[index, "translation_status"] = "machine_draft"
        frame.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
        completed = min(start + len(indices), len(pending))
        print(f"Translated {completed}/{len(pending)} pending rows")

    translated = frame["machine_translation_malay"].astype(str).str.strip().ne("")
    print(f"Saved {translated.sum()}/{len(frame)} drafts to {args.output_csv}")
    print("Human review is mandatory before these training-only rows are accepted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
