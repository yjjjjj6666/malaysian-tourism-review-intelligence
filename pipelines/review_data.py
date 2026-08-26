from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    import dateparser
except ImportError:
    dateparser = None

try:
    import fasttext
except ImportError:
    fasttext = None

try:
    from google_play_scraper import Sort, reviews_all
except ImportError:
    Sort = None
    reviews_all = None


RAW_BASE_COLUMNS = [
    "review_id",
    "source_review_id",
    "text",
    "rating",
    "label",
    "date",
    "platform",
    "source_file",
    "location",
    "item_name",
    "country",
]

LANGUAGE_COLUMNS = [
    "lang_raw",
    "lang_prob",
    "lang_group",
    "is_mixed",
    "lang_group_simple",
    "final_lang",
]

STRING_COLUMNS = [
    "source_review_id",
    "text",
    "label",
    "platform",
    "source_file",
    "location",
    "item_name",
    "country",
]

MS_WORDS = {
    "yang", "dan", "untuk", "tidak", "ini", "itu", "saya", "kami", "anda", "mereka",
    "dengan", "pada", "ada", "sudah", "belum", "sangat", "baik", "terbaik", "bilik",
    "tempahan", "harga", "murah", "mahal", "makanan", "sedap", "layanan", "boleh",
    "tak", "nak", "juga", "kerana", "sebab", "dekat", "jauh", "bersih", "selesa",
    "bagus", "perkhidmatan", "memang", "teruk", "cantik", "pun", "dah", "sini",
    "tempat", "orang", "semua", "lagi", "kalau", "masa", "lepas", "dalam", "luar",
    "kedai", "ramai", "mesra", "pelayan", "servis", "cepat", "lambat", "susah",
    "senang", "tukar", "balik", "pergi", "datang", "sekejap", "cukup", "kurang",
    "lebih", "paling", "biasa", "mantap", "best", "halal", "buka", "puasa", "sahur",
    "sambal", "belacan", "kat", "je", "sahaja", "kena", "suruh", "suka", "sangatlah",
    "terima", "kasih", "sampai", "tolong", "bantu", "tiket", "bas", "ferry",
    "penerbangan", "lapangan", "terbang", "hotel", "biliknya", "penginapan",
    "pelancongan", "pelancong", "jalanan", "makan", "minum", "kotor", "maaf",
    "bagitahu", "sediakan", "buruk", "cantiknya", "harganya", "takde", "xde",
    "memuaskan", "kecewa", "terlalu", "bolehla", "selesaikan", "mohon", "urusan",
}

EN_HINT_WORDS = {
    "the", "and", "is", "was", "were", "very", "good", "bad", "service", "staff",
    "room", "hotel", "food", "clean", "great", "location", "price", "booking",
    "app", "nice", "not", "too", "really", "helpful", "friendly", "excellent", "terrible",
}

DATAFORSEO_LOCATION_ALIASES = {
    "malaysia": "Malaysia",
    "kl": "Kuala Lumpur,Federal Territory of Kuala Lumpur,Malaysia",
    "kuala lumpur": "Kuala Lumpur,Federal Territory of Kuala Lumpur,Malaysia",
    "kuala lumpur, malaysia": "Kuala Lumpur,Federal Territory of Kuala Lumpur,Malaysia",
    "jb": "Johor Bahru,Johor,Malaysia",
    "johor bahru": "Johor Bahru,Johor,Malaysia",
    "johor bahru, malaysia": "Johor Bahru,Johor,Malaysia",
    "shah alam": "Shah Alam,Selangor,Malaysia",
    "shah alam, malaysia": "Shah Alam,Selangor,Malaysia",
    "langkawi": "Langkawi,Kedah,Malaysia",
    "langkawi, malaysia": "Langkawi,Kedah,Malaysia",
    "penang": "Penang,Malaysia",
    "penang, malaysia": "Penang,Malaysia",
    "petaling jaya": "Petaling Jaya,Selangor,Malaysia",
    "petaling jaya, malaysia": "Petaling Jaya,Selangor,Malaysia",
}


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin1"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(path, engine="python", encoding_errors="ignore")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            return pd.read_json(path)
    raise ValueError(f"Unsupported file type: {path}")


def save_table(df: pd.DataFrame, csv_path: Path, parquet_path: Path | None = None) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    if parquet_path is not None:
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_parquet(parquet_path, index=False)
        except Exception:
            # Some live-review payloads mix strings and Timestamp objects in object columns.
            # Normalize object cells to stable strings so parquet export remains robust.
            safe_df = df.copy()
            for column in safe_df.columns:
                if safe_df[column].dtype != "object":
                    continue
                safe_df[column] = safe_df[column].map(
                    lambda value: (
                        value.isoformat()
                        if isinstance(value, pd.Timestamp)
                        else (None if pd.isna(value) else str(value))
                    )
                )
            safe_df.to_parquet(parquet_path, index=False)


def normalize_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def rating_to_label(rating: object) -> str | float:
    try:
        value = float(rating)
    except (TypeError, ValueError):
        return np.nan
    if value <= 2:
        return "neg"
    if value == 3:
        return "neu"
    return "pos"


def extract_numeric_rating(value: object) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else np.nan


def parse_tripadvisor_date(value: object, relative_base: str) -> pd.Timestamp:
    if pd.isna(value):
        return pd.NaT
    base = pd.Timestamp(relative_base)
    text = str(value).strip().replace("Reviewed ", "").strip()
    if not text:
        return pd.NaT
    if dateparser is not None:
        parsed = dateparser.parse(
            text,
            languages=["en"],
            settings={
                "RELATIVE_BASE": base.to_pydatetime(),
                "PREFER_DAY_OF_MONTH": "first",
                "RETURN_AS_TIMEZONE_AWARE": False,
                "DATE_ORDER": "DMY",
            },
        )
        if parsed is not None:
            return pd.Timestamp(parsed).normalize()
    lowered = text.lower()
    if lowered == "yesterday":
        return (base - pd.Timedelta(days=1)).normalize()
    if lowered == "today":
        return base.normalize()
    match = re.fullmatch(r"(\d+)\s+(day|week|month|year)s?\s+ago", lowered)
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit]
        return (base - pd.Timedelta(days=amount * days)).normalize()
    parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    return pd.Timestamp(parsed).normalize() if not pd.isna(parsed) else pd.NaT


def ordered_columns(df: pd.DataFrame, leading_columns: list[str]) -> list[str]:
    return leading_columns + [column for column in df.columns if column not in leading_columns]


def ensure_raw_columns(df: pd.DataFrame, keep_extras: bool = True) -> pd.DataFrame:
    output = df.copy()
    for column in RAW_BASE_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan
    output["label"] = output["label"].where(output["label"].notna(), output["rating"].apply(rating_to_label))
    output["text"] = output["text"].map(normalize_text)
    output["rating"] = pd.to_numeric(output["rating"], errors="coerce")
    output["date"] = pd.to_datetime(output["date"], errors="coerce", format="mixed")
    output = output.dropna(subset=["text", "rating", "date"])
    output = output[output["text"].str.len() >= 2]
    output = output[(output["rating"] >= 1) & (output["rating"] <= 5)]
    for column in STRING_COLUMNS:
        output[column] = output[column].fillna("").astype(str)
    output["review_id"] = pd.to_numeric(output["review_id"], errors="coerce")
    if output["review_id"].isna().any():
        output["review_id"] = range(1, len(output) + 1)
    output["review_id"] = output["review_id"].astype(int)
    columns = ordered_columns(output, RAW_BASE_COLUMNS) if keep_extras else RAW_BASE_COLUMNS
    return output[columns].reset_index(drop=True)


def bootstrap_from_app_reviews(path: Path) -> pd.DataFrame:
    df = ensure_raw_columns(read_table(path), keep_extras=True)
    if "final_lang" in df.columns and "lang_group_simple" not in df.columns:
        df["lang_group_simple"] = df["final_lang"]
    return df


def load_tripadvisor_backbone(path: Path, experiment_start: str, experiment_end: str, relative_base: str) -> pd.DataFrame:
    df = read_table(path).rename(
        columns={
            "Review": "text",
            "Rating": "rating",
            "Dates": "date_raw",
            "Restaurant": "item_name",
            "Location": "location",
        }
    )
    df["text"] = df["text"].map(normalize_text)
    df["rating"] = df["rating"].apply(extract_numeric_rating)
    df["date"] = df["date_raw"].apply(lambda value: parse_tripadvisor_date(value, relative_base))
    df["platform"] = "tripadvisor"
    df["source_file"] = path.name
    df["country"] = "Malaysia"
    df = df.dropna(subset=["text", "rating", "date"])
    df = df[df["text"].str.len() >= 5]
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)]
    df = df[(df["date"] >= pd.Timestamp(experiment_start)) & (df["date"] < pd.Timestamp(experiment_end))]
    df["label"] = df["rating"].apply(rating_to_label)
    df = df.drop_duplicates(subset=["platform", "text", "date"]).reset_index(drop=True)
    df["source_review_id"] = df.index.astype(str)
    df["review_id"] = range(1, len(df) + 1)
    return ensure_raw_columns(df, keep_extras=True)


def collect_google_play_reviews(app_ids: list[str], request_langs: list[str], country: str, max_n: int, since: str) -> pd.DataFrame:
    if reviews_all is None or Sort is None:
        raise RuntimeError("google_play_scraper is not installed. Install it to fetch Google Play reviews.")
    since_ts = pd.Timestamp(since, tz="UTC")
    frames: list[pd.DataFrame] = []
    for app_id in app_ids:
        for lang in request_langs:
            rows = reviews_all(app_id, sleep_milliseconds=0, lang=lang, country=country, sort=Sort.NEWEST)
            df = pd.DataFrame(rows)
            if df.empty:
                continue
            df = df.rename(
                columns={
                    "reviewId": "review_id",
                    "content": "text",
                    "score": "rating",
                    "at": "date",
                    "replyContent": "reply_text",
                    "repliedAt": "reply_date",
                    "reviewCreatedVersion": "review_created_version",
                    "appVersion": "app_version",
                }
            )
            df["source"] = "google_play"
            df["platform"] = "google_play"
            df["item_name"] = app_id
            df["country"] = country.upper()
            df["lang_hint"] = lang
            df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce", format="mixed")
            if "reply_date" in df.columns:
                df["reply_date"] = pd.to_datetime(df["reply_date"], utc=True, errors="coerce", format="mixed")
            df = df.dropna(subset=["review_id", "text", "rating", "date"])
            df["text"] = df["text"].map(normalize_text)
            df = df[df["text"].str.len() >= 2]
            df = df[df["date"] >= since_ts]
            frames.append(df.head(max_n).reset_index(drop=True))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["review_id"]).reset_index(drop=True)


def standardize_google_play(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    output = df.copy()
    if "source_review_id" not in output.columns:
        if "review_id" in output.columns:
            output["source_review_id"] = output["review_id"].astype(str)
        else:
            output["source_review_id"] = range(1, len(output) + 1)
            output["source_review_id"] = output["source_review_id"].astype(str)
    output["date"] = pd.to_datetime(output["date"], utc=True, errors="coerce", format="mixed").dt.tz_localize(None)
    output["label"] = output["rating"].apply(rating_to_label)
    output["platform"] = "google_play"
    if "source_file" not in output.columns:
        if "lang_hint" in output.columns:
            output["source_file"] = output["item_name"].astype(str) + "_" + output["lang_hint"].astype(str)
        else:
            output["source_file"] = output["item_name"].astype(str)
    if "location" not in output.columns:
        output["location"] = ""
    if "country" not in output.columns:
        output["country"] = "MY"
    return ensure_raw_columns(output, keep_extras=True).drop_duplicates(subset=["platform", "text", "date"]).reset_index(drop=True)


def _parse_scalar_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce", format="mixed")
    if pd.isna(timestamp):
        return pd.NaT
    return timestamp.tz_convert(None) if getattr(timestamp, "tzinfo", None) else timestamp


def _extract_rating_value(value: object) -> float:
    if isinstance(value, dict):
        value = value.get("value")
    return float(value) if pd.notna(pd.to_numeric(value, errors="coerce")) else np.nan


def to_dataforseo_location_name(value: object, fallback: str = "Malaysia") -> str:
    text = normalize_text(value)
    if not text:
        return fallback
    alias = DATAFORSEO_LOCATION_ALIASES.get(text.lower())
    if alias:
        return alias
    if "malaysia" in text.lower():
        return text
    return text


def _country_from_location(value: object, fallback: str = "Malaysia") -> str:
    text = normalize_text(value)
    if not text:
        return fallback
    if "malaysia" in text.lower():
        return "Malaysia"
    parts = [part.strip() for part in text.split(",") if part.strip()]
    return parts[-1] if parts else fallback


def build_dataforseo_watchlist_template(
    df: pd.DataFrame,
    top_n: int = 20,
    default_language: str = "English",
    default_depth: int = 20,
    default_sort_by: str = "newest",
) -> pd.DataFrame:
    template_columns = [
        "enabled",
        "keyword",
        "location_name",
        "language_name",
        "depth",
        "sort_by",
        "tag",
        "place_id",
        "cid",
        "review_count",
        "source_platform",
        "source_location",
        "notes",
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=template_columns)

    reviews = ensure_raw_columns(df, keep_extras=True)
    seed = reviews[reviews["platform"].astype(str).str.lower() == "tripadvisor"].copy()
    if seed.empty:
        seed = reviews.copy()
    seed = seed[seed["item_name"].astype(str).str.strip() != ""]
    if seed.empty:
        return pd.DataFrame(columns=template_columns)

    grouped = (
        seed.groupby(["platform", "item_name", "location"], dropna=False)
        .size()
        .reset_index(name="review_count")
        .sort_values(["review_count", "item_name"], ascending=[False, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    grouped["enabled"] = True
    grouped["keyword"] = grouped["item_name"].map(normalize_text)
    grouped["location_name"] = grouped["location"].map(to_dataforseo_location_name)
    grouped["language_name"] = default_language
    grouped["depth"] = int(default_depth)
    grouped["sort_by"] = default_sort_by
    grouped["tag"] = "pilot_watchlist"
    grouped["place_id"] = ""
    grouped["cid"] = ""
    grouped["source_platform"] = grouped["platform"].astype(str)
    grouped["source_location"] = grouped["location"].map(normalize_text)
    grouped["notes"] = "Auto-seeded from existing thesis places; replace keyword with exact Google Maps place when available."
    return grouped[template_columns]


def normalize_dataforseo_google_reviews(responses: dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    response_list = responses if isinstance(responses, list) else [responses]
    rows: list[dict[str, Any]] = []

    for response in response_list:
        for task in response.get("tasks", []) or []:
            task_data = task.get("data") if isinstance(task.get("data"), dict) else {}
            task_id = normalize_text(task.get("id"))
            task_tag = normalize_text(task.get("tag") or task_data.get("tag"))
            requested_keyword = normalize_text(task_data.get("keyword") or task.get("keyword"))
            requested_location = normalize_text(task_data.get("location_name") or task.get("location_name"))
            requested_language = normalize_text(task_data.get("language_name") or task.get("language_name") or "English")
            task_cost = pd.to_numeric(task.get("cost"), errors="coerce")

            for result in task.get("result", []) or []:
                if not isinstance(result, dict):
                    continue
                place_title = normalize_text(result.get("title") or requested_keyword)
                place_sub_title = normalize_text(result.get("sub_title") or requested_location)
                place_rating = _extract_rating_value(result.get("rating"))
                place_reviews_count = pd.to_numeric(result.get("reviews_count"), errors="coerce")
                feature_id = normalize_text(result.get("feature_id"))
                place_id = normalize_text(result.get("place_id"))
                cid = normalize_text(result.get("cid"))
                source_file = f"dataforseo_google_reviews_{task_id}" if task_id else "dataforseo_google_reviews"

                for item in result.get("items", []) or []:
                    if not isinstance(item, dict):
                        continue
                    review_text = normalize_text(item.get("review_text") or item.get("original_review_text"))
                    review_timestamp = _parse_scalar_timestamp(item.get("timestamp"))
                    review_rating = _extract_rating_value(item.get("rating"))
                    if not review_text or pd.isna(review_timestamp) or pd.isna(review_rating):
                        continue

                    owner_timestamp = _parse_scalar_timestamp(item.get("owner_timestamp"))
                    rows.append(
                        {
                            "source_review_id": normalize_text(item.get("review_id") or item.get("review_url")),
                            "text": review_text,
                            "rating": review_rating,
                            "label": rating_to_label(review_rating),
                            "date": review_timestamp,
                            "platform": "google_reviews",
                            "source_file": source_file,
                            "location": place_sub_title or requested_location,
                            "item_name": place_title or requested_keyword,
                            "country": _country_from_location(place_sub_title or requested_location),
                            "reply_text": normalize_text(item.get("owner_answer") or item.get("original_owner_answer")),
                            "reply_date": owner_timestamp,
                            "lang_hint": normalize_text(item.get("original_language")),
                            "time_ago": normalize_text(item.get("time_ago")),
                            "owner_time_ago": normalize_text(item.get("owner_time_ago")),
                            "profile_name": normalize_text(item.get("profile_name")),
                            "profile_url": normalize_text(item.get("profile_url")),
                            "review_url": normalize_text(item.get("review_url")),
                            "local_guide": normalize_bool(item.get("local_guide")),
                            "photos_count": pd.to_numeric(item.get("photos_count"), errors="coerce"),
                            "reviewer_reviews_count": pd.to_numeric(item.get("reviews_count"), errors="coerce"),
                            "place_rating": place_rating,
                            "place_reviews_count": place_reviews_count,
                            "feature_id": feature_id,
                            "place_id": place_id,
                            "cid": cid,
                            "requested_keyword": requested_keyword,
                            "requested_location_name": requested_location,
                            "requested_language_name": requested_language,
                            "source_task_id": task_id,
                            "source_task_tag": task_tag,
                            "source_task_cost": task_cost,
                            "check_url": normalize_text(result.get("check_url")),
                        }
                    )

    if not rows:
        return pd.DataFrame()
    output = pd.DataFrame(rows)
    output = ensure_raw_columns(output, keep_extras=True)
    output = output.drop_duplicates(subset=["platform", "source_review_id", "text", "date"]).reset_index(drop=True)
    return output


def normalize_dataforseo_tripadvisor_reviews(responses: dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    response_list = responses if isinstance(responses, list) else [responses]
    rows: list[dict[str, Any]] = []

    for response in response_list:
        for task in response.get("tasks", []) or []:
            task_data = task.get("data") if isinstance(task.get("data"), dict) else {}
            task_id = normalize_text(task.get("id"))
            task_tag = normalize_text(task.get("tag") or task_data.get("tag"))
            requested_location = normalize_text(task_data.get("location_name") or task.get("location_name"))
            requested_url_path = normalize_text(task_data.get("url_path") or task.get("url_path"))
            task_cost = pd.to_numeric(task.get("cost"), errors="coerce")

            for result in task.get("result", []) or []:
                if not isinstance(result, dict):
                    continue
                place_title = normalize_text(result.get("title"))
                place_location = normalize_text(result.get("location") or requested_location)
                place_rating = _extract_rating_value(result.get("rating"))
                place_reviews_count = pd.to_numeric(result.get("reviews_count"), errors="coerce")
                result_url_path = normalize_text(result.get("url_path") or requested_url_path)
                source_file = f"dataforseo_tripadvisor_reviews_{task_id}" if task_id else "dataforseo_tripadvisor_reviews"

                for item in result.get("items", []) or []:
                    if not isinstance(item, dict):
                        continue
                    review_text = normalize_text(item.get("review_text"))
                    review_timestamp = _parse_scalar_timestamp(item.get("timestamp"))
                    review_rating = _extract_rating_value(item.get("rating"))
                    if not review_text or pd.isna(review_timestamp) or pd.isna(review_rating):
                        continue

                    responses = item.get("responses") or []
                    owner_response = responses[0] if responses and isinstance(responses[0], dict) else {}
                    owner_timestamp = _parse_scalar_timestamp(owner_response.get("timestamp"))
                    user_profile = item.get("user_profile") if isinstance(item.get("user_profile"), dict) else {}
                    rows.append(
                        {
                            "source_review_id": normalize_text(item.get("review_id") or item.get("url")),
                            "text": review_text,
                            "rating": review_rating,
                            "label": rating_to_label(review_rating),
                            "date": review_timestamp,
                            "platform": "tripadvisor",
                            "source_file": source_file,
                            "location": place_location or requested_location,
                            "item_name": place_title,
                            "country": _country_from_location(place_location or requested_location),
                            "reply_text": normalize_text(owner_response.get("text")),
                            "reply_date": owner_timestamp,
                            "lang_hint": normalize_text(item.get("original_language") or item.get("language")),
                            "profile_name": normalize_text(user_profile.get("name")),
                            "profile_url": normalize_text(user_profile.get("url")),
                            "review_url": normalize_text(item.get("url")),
                            "review_title": normalize_text(item.get("title")),
                            "date_of_visit": _parse_scalar_timestamp(item.get("date_of_visit")),
                            "review_language": normalize_text(item.get("language")),
                            "place_rating": place_rating,
                            "place_reviews_count": place_reviews_count,
                            "tripadvisor_url_path": result_url_path,
                            "requested_url_path": requested_url_path,
                            "source_task_id": task_id,
                            "source_task_tag": task_tag,
                            "source_task_cost": task_cost,
                            "check_url": normalize_text(result.get("check_url")),
                        }
                    )

    if not rows:
        return pd.DataFrame()
    output = pd.DataFrame(rows)
    output = ensure_raw_columns(output, keep_extras=True)
    output = output.drop_duplicates(subset=["platform", "source_review_id", "text", "date"]).reset_index(drop=True)
    return output


def combine_multisource(*frames: pd.DataFrame | None) -> pd.DataFrame:
    if len(frames) == 1 and isinstance(frames[0], (list, tuple)):
        frames = tuple(frames[0])
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        raise ValueError("At least one non-empty source dataframe is required.")
    combined = pd.concat([ensure_raw_columns(frame, keep_extras=True) for frame in frames], ignore_index=True)
    combined = combined.drop_duplicates(subset=["platform", "text", "date"]).reset_index(drop=True)
    combined["review_id"] = range(1, len(combined) + 1)
    return combined[ordered_columns(combined, RAW_BASE_COLUMNS)]


def slice_platform(df: pd.DataFrame, platform: str) -> pd.DataFrame:
    if "platform" not in df.columns:
        return pd.DataFrame()
    subset = df[df["platform"].astype(str).str.lower() == platform.lower()].copy()
    return subset.reset_index(drop=True)


def write_legacy_reference(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def has_chinese(text: object) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(text)))


def has_latin(text: object) -> bool:
    return bool(re.search(r"[A-Za-z]", str(text)))


def tokenize_latin(text: object) -> list[str]:
    return re.findall(r"[A-Za-z]+", str(text).lower())


def count_malay_words(text: object) -> int:
    return sum(1 for token in tokenize_latin(text) if token in MS_WORDS)


def count_english_hint_words(text: object) -> int:
    return sum(1 for token in tokenize_latin(text) if token in EN_HINT_WORDS)


def heuristic_detect_lang(text: object) -> tuple[str, float]:
    value = normalize_text(text)
    if not value:
        return "unk", 0.0
    zh = has_chinese(value)
    latin = has_latin(value)
    ms_hits = count_malay_words(value)
    en_hits = count_english_hint_words(value)
    if zh and not latin:
        return "zh", 0.90
    if zh and latin:
        return "zh", 0.75
    if ms_hits >= 4 and en_hits <= 1:
        return "ms", 0.78
    if ms_hits >= 3:
        return "ms", 0.72
    if latin and en_hits >= 1:
        return "en", 0.65
    if latin:
        return "en", 0.60
    return "unk", 0.0


def detect_lang(text: object, fasttext_model: object | None = None) -> tuple[str, float]:
    value = normalize_text(text)
    if not value:
        return "unk", 0.0
    if fasttext_model is not None:
        try:
            labels, probs = fasttext_model.predict(value, k=1)
            lang = labels[0].replace("__label__", "")
            prob = float(probs[0])
            if prob >= 0.60:
                return lang, prob
        except Exception:
            pass
    return heuristic_detect_lang(value)


def assign_lang_group(text: object, lang_raw: object) -> tuple[str, bool]:
    value = str(text)
    raw = "ms" if str(lang_raw) == "id" else str(lang_raw)
    zh = has_chinese(value)
    latin = has_latin(value)
    ms_hits = count_malay_words(value)
    en_hits = count_english_hint_words(value)
    if zh and latin:
        if ms_hits >= 2 and en_hits >= 1:
            return "mix_en_zh_ms", True
        if ms_hits >= 2:
            return "mix_zh_ms", True
        return "mix_en_zh", True
    if zh and not latin:
        return "zh", False
    if raw == "ms":
        return ("mix_en_ms", True) if en_hits >= 3 and ms_hits >= 2 else ("ms", False)
    if raw == "en":
        if ms_hits >= 4 and en_hits <= 1:
            return "ms", False
        return ("mix_en_ms", True) if ms_hits >= 3 else ("en", False)
    if raw == "zh":
        return "zh", False
    if latin and ms_hits >= 3 and en_hits >= 2:
        return "mix_en_ms", True
    if latin and ms_hits >= 3:
        return "ms", False
    if latin:
        return "en", False
    return "unk", False


def simplify_lang_group(value: object) -> str:
    text = str(value)
    return "mixed" if text.startswith("mix_") else text


def normalize_existing_language_annotations(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["lang_raw"] = output["lang_raw"].fillna("unk").astype(str)
    output["lang_prob"] = pd.to_numeric(output["lang_prob"], errors="coerce").fillna(0.0)
    if "lang_group" not in output.columns:
        output["lang_group"] = output["lang_raw"]
    output["lang_group"] = output["lang_group"].fillna(output["lang_raw"]).astype(str)
    if "is_mixed" not in output.columns:
        output["is_mixed"] = output["lang_group"].map(lambda value: str(value).startswith("mix_"))
    output["is_mixed"] = output["is_mixed"].map(normalize_bool)
    if "lang_group_simple" not in output.columns:
        output["lang_group_simple"] = output["lang_group"].map(simplify_lang_group)
    output["lang_group_simple"] = output["lang_group_simple"].fillna(output["lang_group"]).astype(str)
    if "final_lang" not in output.columns:
        output["final_lang"] = output["lang_group_simple"]
    output["final_lang"] = output["final_lang"].fillna(output["lang_group_simple"]).astype(str)
    return output


def load_fasttext_model(model_path: Path | None) -> object | None:
    if fasttext is None or model_path is None or not model_path.exists():
        return None
    return fasttext.load_model(str(model_path))


def _apply_language_detection(output: pd.DataFrame, model: object | None, mask: pd.Series | None = None) -> pd.DataFrame:
    target = output.index if mask is None else output.index[mask.fillna(False)]
    if len(target) == 0:
        return output
    detected = output.loc[target, "text"].map(lambda value: detect_lang(value, model))
    output.loc[target, "lang_raw"] = detected.map(lambda item: item[0])
    output.loc[target, "lang_prob"] = detected.map(lambda item: item[1])
    assigned = output.loc[target].apply(lambda row: assign_lang_group(row["text"], row["lang_raw"]), axis=1)
    output.loc[target, "lang_group"] = assigned.map(lambda item: item[0])
    output.loc[target, "is_mixed"] = assigned.map(lambda item: item[1])
    output.loc[target, "lang_group_simple"] = output.loc[target, "lang_group"].map(simplify_lang_group)
    output.loc[target, "final_lang"] = output.loc[target, "lang_group_simple"]
    return output


def tag_languages(df: pd.DataFrame, fasttext_model_path: Path | None = None, prefer_existing: bool = True) -> pd.DataFrame:
    output = ensure_raw_columns(df, keep_extras=True)
    model = load_fasttext_model(fasttext_model_path)
    if prefer_existing and set(LANGUAGE_COLUMNS[:-1]).issubset(output.columns):
        output = normalize_existing_language_annotations(output)
        needs_retag = (
            output["lang_raw"].astype(str).str.strip().str.lower().isin({"", "unk", "nan", "none"})
            | output["final_lang"].astype(str).str.strip().str.lower().isin({"", "unk", "nan", "none"})
            | (pd.to_numeric(output["lang_prob"], errors="coerce").fillna(0.0) <= 0)
        )
        output = _apply_language_detection(output, model, mask=needs_retag)
        return normalize_existing_language_annotations(output)
    output = _apply_language_detection(output, model)
    return normalize_existing_language_annotations(output)


def build_train_val_test(master_lang_df: pd.DataFrame, allowed_langs: tuple[str, ...], random_state: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = normalize_existing_language_annotations(master_lang_df.copy())
    df = df[df["lang_group_simple"].isin(allowed_langs)].copy()
    df["text"] = df["text"].map(normalize_text)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    df = df.dropna(subset=["text", "rating", "label", "date"])
    df = df[df["text"].str.len() >= 2]
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)]
    df = df.reset_index(drop=True)
    df["review_id"] = range(1, len(df) + 1)
    df["final_lang"] = df["lang_group_simple"]
    df["stratify_tag"] = df["label"].astype(str) + "__" + df["final_lang"].astype(str)
    tag_counts = df["stratify_tag"].value_counts()
    stratify_col = df["stratify_tag"] if (tag_counts >= 3).all() else df["label"]
    train_val_df, test_df = train_test_split(df, test_size=0.15, random_state=random_state, stratify=stratify_col)
    train_val_df = train_val_df.copy()
    train_val_df["stratify_tag"] = train_val_df["label"].astype(str) + "__" + train_val_df["final_lang"].astype(str)
    tag_counts_tv = train_val_df["stratify_tag"].value_counts()
    stratify_col_tv = train_val_df["stratify_tag"] if (tag_counts_tv >= 2).all() else train_val_df["label"]
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.17647058823529413,
        random_state=random_state,
        stratify=stratify_col_tv,
    )
    for split_df in (df, train_df, val_df, test_df):
        if "stratify_tag" in split_df.columns:
            split_df.drop(columns=["stratify_tag"], inplace=True)
    return tuple(split.reset_index(drop=True) for split in (df, train_df, val_df, test_df))
