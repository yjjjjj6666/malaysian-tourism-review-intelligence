#!/usr/bin/env python3
"""Collect low-rating Malay travel-app review candidates from Google Play."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_native_malay_public_candidate_pack import (  # noqa: E402
    ML_COLUMNS,
    cue_scores,
    detect_language,
    load_exclusion_hashes,
    normalize_text,
    text_hash,
)

try:
    from google_play_scraper import Sort, reviews
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Install google-play-scraper before running this collector") from exc


OUTPUT_DIR = ROOT / "data/malay_expansion_2026/native_google_play_collection_20260806"

APPS: list[dict[str, str]] = [
    {
        "app_id": "com.agoda.mobile.consumer",
        "app_title": "Agoda",
        "candidate_role": "training_candidate",
        "domain": "hotel_booking_app",
    },
    {
        "app_id": "com.traveloka.android",
        "app_title": "Traveloka",
        "candidate_role": "training_candidate",
        "domain": "travel_booking_app",
    },
    {
        "app_id": "com.airasia.mobile",
        "app_title": "AirAsia MOVE",
        "candidate_role": "training_candidate",
        "domain": "airline_booking_app",
    },
    {
        "app_id": "aero.sita.lab.resmobileweb.android.mh",
        "app_title": "Malaysia Airlines",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "airline_booking_app",
    },
    {
        "app_id": "easiphone.easibookbustickets",
        "app_title": "Easybook",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "ground_transport_booking_app",
    },
    {
        "app_id": "com.ktmb.user.mobile",
        "app_title": "KTMB Mobile",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "rail_booking_app",
    },
    {
        "app_id": "in.redbus.android",
        "app_title": "redBus",
        "candidate_role": "training_candidate",
        "domain": "ground_transport_booking_app",
    },
    {
        "app_id": "com.klook",
        "app_title": "Klook",
        "candidate_role": "training_candidate",
        "domain": "activity_booking_app",
    },
    {
        "app_id": "ctrip.english",
        "app_title": "Trip.com",
        "candidate_role": "training_candidate",
        "domain": "travel_booking_app",
    },
    {
        "app_id": "com.metech.firefly",
        "app_title": "Firefly Airlines",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "airline_booking_app",
    },
    {
        "app_id": "com.atnetwork.airpazdev",
        "app_title": "Airpaz",
        "candidate_role": "training_candidate",
        "domain": "travel_booking_app",
    },
    {
        "app_id": "com.kabinkitatop.bookcabin",
        "app_title": "BookCabin",
        "candidate_role": "training_candidate",
        "domain": "travel_booking_app",
    },
    {
        "app_id": "mpay.apps.kits.superapp",
        "app_title": "KITS Style",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "rail_booking_app",
    },
    {
        "app_id": "com.manjalabs.rapidondemand",
        "app_title": "Rapid On-Demand",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "local_transport_app",
    },
    {
        "app_id": "com.rwgenting.graviton",
        "app_title": "Resorts World Genting",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "resort_app",
    },
    {
        "app_id": "com.genting.skyworlds",
        "app_title": "Genting Skyworlds",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "attraction_app",
    },
    {
        "app_id": "com.sunway.hotel",
        "app_title": "Sunway Hotels and Resorts",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "hotel_app",
    },
    {
        "app_id": "com.cuticutilangkawi.ccl",
        "app_title": "Cuti Cuti Langkawi",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "destination_booking_app",
    },
    {
        "app_id": "com.go_langkawi.android",
        "app_title": "Go Langkawi",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "destination_booking_app",
    },
    {
        "app_id": "com.kkklmy.app",
        "app_title": "KKKL Malaysia",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "ground_transport_booking_app",
    },
    {
        "app_id": "com.cityexpress.app",
        "app_title": "City Express Malaysia",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "ground_transport_booking_app",
    },
    {
        "app_id": "tourismmalaysia.aplikasi",
        "app_title": "Travel Malaysia",
        "candidate_role": "permanent_heldout_candidate",
        "domain": "destination_guide_app",
    },
]

MALAY_COLLOQUIAL_MARKERS = {
    "ape", "banyak", "bawak", "beli", "best", "betul", "bila", "bodo", "bodoh", "buat", "duit",
    "je", "jer", "jgn", "kenapa", "korang", "la", "lah", "lepas", "mahu", "mana", "mcm", "ni",
    "nk", "org", "pastu", "pon", "pulak", "sampai", "tak", "takde", "terus", "tolong", "x", "xde",
}


def _fetch_app(app: dict[str, str], per_score: int) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for score in (1, 2, 3):
        try:
            result, _token = reviews(
                app["app_id"],
                lang="ms",
                country="my",
                sort=Sort.NEWEST,
                count=per_score,
                filter_score_with=score,
            )
        except Exception as exc:
            errors.append(f"score={score}: {exc.__class__.__name__}: {exc}")
            continue
        for item in result:
            rows.append(
                {
                    "review_id": str(item.get("reviewId") or ""),
                    "platform": "google_play",
                    "app_id": app["app_id"],
                    "app_title": app["app_title"],
                    "candidate_role": app["candidate_role"],
                    "domain": app["domain"],
                    "source_url": (
                        "https://play.google.com/store/apps/details?id="
                        f"{app['app_id']}&hl=ms&gl=MY"
                    ),
                    "rating": item.get("score"),
                    "review_date": item.get("at"),
                    "review_text": str(item.get("content") or ""),
                    "thumbs_up_count": item.get("thumbsUpCount"),
                    "review_created_version": item.get("reviewCreatedVersion"),
                    "request_language": "ms",
                    "request_country": "MY",
                }
            )
    return rows, errors


def _candidate_language_features(value: object) -> dict[str, object]:
    text = normalize_text(value)
    token_set = set(text.split())
    function_score, domain_score, negative_score, phrase_score, indonesian_score = cue_scores(text)
    language, probability = detect_language(text)
    colloquial_score = len(token_set & MALAY_COLLOQUIAL_MARKERS)
    malay_priority_score = (
        2 * function_score
        + domain_score
        + 4 * phrase_score
        + 2 * colloquial_score
        - 2 * indonesian_score
    )
    return {
        "auto_language": language,
        "auto_language_probability": probability,
        "malay_function_score": function_score,
        "malay_domain_score": domain_score,
        "negative_cue_score": negative_score,
        "strong_phrase_score": phrase_score,
        "malay_colloquial_score": colloquial_score,
        "indonesian_risk_score": indonesian_score,
        "malay_priority_score": malay_priority_score,
    }


def _prepare_candidates(raw: pd.DataFrame, train_target: int, heldout_target: int) -> pd.DataFrame:
    work = raw.copy()
    work["review_text"] = work["review_text"].map(normalize_text)
    work = work[work["review_text"].str.len().between(8, 1600)].copy()
    work["normalized_text_sha256"] = work["review_text"].map(text_hash)
    work["alnum_text_sha256"] = work["review_text"].map(
        lambda value: text_hash(value, alnum_only=True)
    )
    work = work.drop_duplicates("alnum_text_sha256", keep="first").copy()

    features = pd.DataFrame(
        work["review_text"].map(_candidate_language_features).tolist(), index=work.index
    )
    work = pd.concat([work, features], axis=1)
    language_signal = (
        work["auto_language"].isin(["id", "ms"])
        | work["malay_function_score"].ge(2)
        | work["strong_phrase_score"].ge(1)
        | work["malay_colloquial_score"].ge(2)
    )
    work = work[language_signal].copy()

    exact_exclusions, alnum_exclusions, _counts = load_exclusion_hashes()
    work = work[
        ~work["normalized_text_sha256"].isin(exact_exclusions)
        & ~work["alnum_text_sha256"].isin(alnum_exclusions)
    ].copy()

    work["language_risk"] = ""
    work.loc[work["indonesian_risk_score"].gt(0), "language_risk"] = "possible_indonesian"
    work.loc[
        work["malay_priority_score"].lt(4) & work["language_risk"].eq(""),
        "language_risk",
    ] = "possible_code_mixed_or_short"
    work["source_group"] = "google_play|" + work["app_id"].astype(str)
    work["heldout_lock"] = work["candidate_role"].eq("permanent_heldout_candidate").map(
        {True: "yes", False: "no"}
    )

    selected: list[pd.DataFrame] = []
    for role, target in [
        ("training_candidate", train_target),
        ("permanent_heldout_candidate", heldout_target),
    ]:
        role_frame = work[work["candidate_role"].eq(role)].copy()
        role_frame = role_frame.sort_values(
            [
                "language_risk",
                "malay_priority_score",
                "rating",
                "auto_language_probability",
                "review_date",
            ],
            ascending=[True, False, True, False, False],
            kind="stable",
        )
        role_frame = role_frame.groupby("app_id", group_keys=False).head(180)
        selected.append(role_frame.head(target))
    output = pd.concat(selected, ignore_index=True)

    train_apps = set(output.loc[output["candidate_role"].eq("training_candidate"), "app_id"])
    heldout_apps = set(
        output.loc[output["candidate_role"].eq("permanent_heldout_candidate"), "app_id"]
    )
    if train_apps & heldout_apps:
        raise AssertionError("App groups overlap between training and heldout candidates")

    output["language_verified"] = ""
    output["is_complaint"] = ""
    for column in ML_COLUMNS:
        output[column] = ""
    output["needs_discussion"] = ""
    output["annotation_complete"] = ""
    output["annotator_notes"] = ""

    rows: list[pd.DataFrame] = []
    for role, prefix in [
        ("training_candidate", "msgptrain"),
        ("permanent_heldout_candidate", "msgphold"),
    ]:
        role_frame = output[output["candidate_role"].eq(role)].copy().reset_index(drop=True)
        role_frame.insert(
            0,
            "native_candidate_id",
            [f"{prefix}_{index:04d}" for index in range(1, len(role_frame) + 1)],
        )
        rows.append(role_frame)
    return pd.concat(rows, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--per-score", type=int, default=250)
    parser.add_argument("--train-target", type=int, default=900)
    parser.add_argument("--heldout-target", type=int, default=360)
    args = parser.parse_args(argv)

    all_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for app in APPS:
        rows, errors = _fetch_app(app, args.per_score)
        all_rows.extend(rows)
        if errors:
            failures.append({"app_id": app["app_id"], "errors": errors})
        print(
            f"Fetched {len(rows):4d}: {app['app_title']} "
            f"[{app['candidate_role']}]",
            flush=True,
        )

    if not all_rows:
        raise RuntimeError("No Google Play reviews were collected")
    raw = pd.DataFrame(all_rows)
    raw = raw.drop_duplicates(["app_id", "review_id"], keep="first").reset_index(drop=True)
    candidates = _prepare_candidates(raw, args.train_target, args.heldout_target)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "native_malay_google_play_raw.csv"
    train_path = args.output_dir / "native_malay_google_play_training_candidates.csv"
    heldout_path = args.output_dir / "native_malay_google_play_permanent_heldout_candidates.csv"
    raw.to_csv(raw_path, index=False, encoding="utf-8-sig")

    train = candidates[candidates["candidate_role"].eq("training_candidate")].copy()
    heldout = candidates[
        candidates["candidate_role"].eq("permanent_heldout_candidate")
    ].copy()
    train.to_csv(train_path, index=False, encoding="utf-8-sig")
    heldout.to_csv(heldout_path, index=False, encoding="utf-8-sig")

    train_apps = set(train["app_id"])
    heldout_apps = set(heldout["app_id"])
    report = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_rows": int(len(raw)),
        "training_candidates": int(len(train)),
        "heldout_candidates": int(len(heldout)),
        "training_apps": sorted(train_apps),
        "heldout_apps": sorted(heldout_apps),
        "app_group_overlap": sorted(train_apps & heldout_apps),
        "training_app_counts": Counter(train["app_title"]).most_common(),
        "heldout_app_counts": Counter(heldout["app_title"]).most_common(),
        "training_language_risk": Counter(train["language_risk"]).most_common(),
        "heldout_language_risk": Counter(heldout["language_risk"]).most_common(),
        "failures": failures,
        "warning": (
            "These are high-recall candidates, not native Malay gold. A human must verify "
            "Malay versus Indonesian/code-mixed language, complaint state, and all seven labels."
        ),
    }
    (args.output_dir / "native_malay_google_play_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
