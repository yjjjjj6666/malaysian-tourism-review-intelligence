from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import NON_ACTIONABLE_THEMES


ACTIONABLE_STATES = {"complaint", "unresolved_or_escalated"}
NORMALIZED_NON_ACTIONABLE_THEMES = {str(item).strip().lower() for item in NON_ACTIONABLE_THEMES}


def prepare_dates(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    output = df.copy()
    if date_col in output.columns:
        output[date_col] = pd.to_datetime(output[date_col], errors="coerce", format="mixed")
    return output


def _resolve_reference_date(df: pd.DataFrame, reference_date: str | None = None, date_col: str = "date") -> pd.Timestamp:
    if reference_date:
        return pd.Timestamp(reference_date)
    if date_col in df.columns and df[date_col].notna().any():
        return pd.Timestamp(df[date_col].max())
    return pd.Timestamp.utcnow().normalize()


def apply_time_window(
    df: pd.DataFrame,
    preset: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    reference_date: str | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    output = prepare_dates(df, date_col=date_col)
    if date_col not in output.columns or output[date_col].isna().all():
        return output

    ref = _resolve_reference_date(output, reference_date=reference_date, date_col=date_col)
    end_ts = pd.Timestamp(end_date) if end_date else ref

    if preset == "all":
        start_ts = None
    elif preset == "30d":
        start_ts = end_ts - pd.Timedelta(days=30)
    elif preset == "90d":
        start_ts = end_ts - pd.Timedelta(days=90)
    elif preset == "180d":
        start_ts = end_ts - pd.Timedelta(days=180)
    elif preset == "1y":
        start_ts = end_ts - pd.Timedelta(days=365)
    elif preset == "5y":
        start_ts = end_ts - pd.Timedelta(days=365 * 5)
    elif preset == "custom":
        start_ts = pd.Timestamp(start_date) if start_date else None
    else:
        start_ts = pd.Timestamp(start_date) if start_date else None

    filtered = output.copy()
    if start_ts is not None:
        filtered = filtered[filtered[date_col] >= start_ts]
    filtered = filtered[filtered[date_col] <= end_ts]
    return filtered.reset_index(drop=True)


def build_experiment_dataset(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    sources: list[str] | None = None,
) -> pd.DataFrame:
    output = apply_time_window(df, preset="custom", start_date=start_date, end_date=end_date)
    if sources and "platform" in output.columns:
        output = output[output["platform"].astype(str).isin(sources)]
    return output.reset_index(drop=True)


def build_dashboard_dataset(
    df: pd.DataFrame,
    history_mode: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    return apply_time_window(df, preset=history_mode, start_date=start_date, end_date=end_date)


def _actionable_subset(df: pd.DataFrame) -> pd.DataFrame:
    output = prepare_dates(df)
    if "complaint_state" in output.columns:
        output = output[output["complaint_state"].astype(str).isin(ACTIONABLE_STATES)]
    if "broad_theme" in output.columns:
        output = output[output["broad_theme"].notna()]
        themes = output["broad_theme"].astype(str).str.strip()
        output = output[themes != ""]
        output = output[~themes.str.lower().isin(NORMALIZED_NON_ACTIONABLE_THEMES)]
    return output.reset_index(drop=True)


def compute_monthly_theme_counts(df: pd.DataFrame) -> pd.DataFrame:
    actionable = _actionable_subset(df)
    if actionable.empty or "date" not in actionable.columns:
        return pd.DataFrame()
    actionable["year_month"] = actionable["date"].dt.to_period("M").astype(str)
    grouped = (
        actionable.groupby(["year_month", "broad_theme"])
        .size()
        .reset_index(name="count")
    )
    wide = grouped.pivot(index="year_month", columns="broad_theme", values="count").fillna(0).reset_index()
    wide.columns.name = None
    return wide


def _theme_trend_status(recent_count: int, previous_count: int) -> str:
    if recent_count == 0 and previous_count == 0:
        return "Quiet"
    if previous_count == 0 and recent_count > 0:
        return "Rising"
    ratio = recent_count / max(previous_count, 1)
    if ratio >= 1.25:
        return "Rising"
    if ratio <= 0.75:
        return "Declining"
    return "Stable"


def _theme_trend_label(recent_count: int, previous_count: int) -> str:
    if recent_count == 0 and previous_count == 0:
        return "Quiet"
    if previous_count == 0 and recent_count > 0:
        return "Strongly Rising"
    ratio = recent_count / max(previous_count, 1)
    if ratio >= 1.75:
        return "Strongly Rising"
    if ratio >= 1.25:
        return "Rising"
    if ratio > 1.0:
        return "Moderately Rising"
    if ratio <= 0.5:
        return "Strongly Declining"
    if ratio <= 0.75:
        return "Moderately Declining"
    return "Stable"


def compute_recent_theme_summary(
    df: pd.DataFrame,
    reference_date: str | None = None,
    recent_days: int = 90,
) -> pd.DataFrame:
    actionable = _actionable_subset(df)
    if actionable.empty:
        return pd.DataFrame()

    ref = _resolve_reference_date(actionable, reference_date=reference_date)
    recent_start = ref - pd.Timedelta(days=recent_days)
    prev_start = recent_start - pd.Timedelta(days=recent_days)

    rows = []
    total_rows = len(actionable)
    for theme_name, theme_df in actionable.groupby("broad_theme"):
        total_count = len(theme_df)
        recent_df = theme_df[theme_df["date"] >= recent_start]
        previous_df = theme_df[(theme_df["date"] >= prev_start) & (theme_df["date"] < recent_start)]
        unresolved_recent = (
            recent_df["complaint_state"].astype(str).eq("unresolved_or_escalated").sum()
            if "complaint_state" in recent_df.columns
            else 0
        )
        rows.append(
            {
                "broad_theme": theme_name,
                "total_count": total_count,
                "share_ratio": round(total_count / max(total_rows, 1), 4),
                "recent_90d_count": len(recent_df),
                "recent_90d_ratio": round(len(recent_df) / max(total_count, 1), 4),
                "recent_unresolved_count": int(unresolved_recent),
                "recent_unresolved_ratio": round(unresolved_recent / max(len(recent_df), 1), 4) if len(recent_df) else 0.0,
                "previous_90d_count": len(previous_df),
                "trend_status": _theme_trend_status(len(recent_df), len(previous_df)),
                "trend_label": _theme_trend_label(len(recent_df), len(previous_df)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["recent_90d_count", "recent_unresolved_count", "total_count"],
        ascending=False,
    ).reset_index(drop=True)


def compute_place_intelligence_summary(
    df: pd.DataFrame,
    reference_date: str | None = None,
    recent_days: int = 90,
) -> pd.DataFrame:
    reviews = prepare_dates(df)
    if reviews.empty:
        return pd.DataFrame()

    place_col = "item_name" if "item_name" in reviews.columns else "place_name"
    if place_col not in reviews.columns:
        return pd.DataFrame()

    ref = _resolve_reference_date(reviews, reference_date=reference_date)
    recent_start = ref - pd.Timedelta(days=recent_days)
    rows = []

    group_cols = [place_col]
    if "location" in reviews.columns:
        group_cols.append("location")
    if "platform" in reviews.columns:
        group_cols.append("platform")

    for keys, group in reviews.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        total_reviews = len(group)
        negative_reviews = int(group["label"].astype(str).eq("neg").sum()) if "label" in group.columns else 0
        complaint_reviews = int(group["complaint_state"].astype(str).isin(ACTIONABLE_STATES).sum()) if "complaint_state" in group.columns else 0
        unresolved_reviews = int(group["complaint_state"].astype(str).eq("unresolved_or_escalated").sum()) if "complaint_state" in group.columns else 0
        owner_reply_coverage = (
            round(group["owner_reply_present"].fillna(False).astype(bool).mean(), 4)
            if "owner_reply_present" in group.columns
            else 0.0
        )
        recent_group = group[group["date"] >= recent_start]
        top_theme = None
        if "broad_theme" in group.columns:
            theme_counts = group["broad_theme"].dropna().astype(str).value_counts()
            top_theme = theme_counts.index[0] if not theme_counts.empty else None

        row = {
            place_col: keys[0],
            "total_reviews": total_reviews,
            "avg_rating": round(pd.to_numeric(group["rating"], errors="coerce").mean(), 3) if "rating" in group.columns else None,
            "negative_reviews": negative_reviews,
            "negative_ratio": round(negative_reviews / max(total_reviews, 1), 4),
            "complaint_reviews": complaint_reviews,
            "complaint_ratio": round(complaint_reviews / max(total_reviews, 1), 4),
            "unresolved_reviews": unresolved_reviews,
            "unresolved_ratio": round(unresolved_reviews / max(complaint_reviews, 1), 4) if complaint_reviews else 0.0,
            "recent_reviews": len(recent_group),
            "recent_unresolved_reviews": int(recent_group["complaint_state"].astype(str).eq("unresolved_or_escalated").sum()) if "complaint_state" in recent_group.columns else 0,
            "owner_reply_coverage": owner_reply_coverage,
            "top_theme": top_theme,
        }
        if "location" in reviews.columns:
            row["location"] = keys[1]
        if "platform" in reviews.columns:
            row["platform"] = keys[-1]
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary["risk_score"] = (
        40 * summary["negative_ratio"]
        + 35 * summary["unresolved_ratio"]
        + 15 * (1 - summary["owner_reply_coverage"])
        + 10 * np.minimum(summary["recent_unresolved_reviews"] / 5.0, 1.0)
    ).round(2)
    return summary.sort_values(["risk_score", "unresolved_reviews", "negative_reviews"], ascending=False).reset_index(drop=True)


def compute_recent_escalation_watch(df: pd.DataFrame, reference_date: str | None = None, recent_days: int = 90) -> pd.DataFrame:
    reviews = prepare_dates(df)
    if reviews.empty or "complaint_state" not in reviews.columns:
        return pd.DataFrame()
    ref = _resolve_reference_date(reviews, reference_date=reference_date)
    recent = reviews[(reviews["date"] >= ref - pd.Timedelta(days=recent_days)) & (reviews["complaint_state"].astype(str) == "unresolved_or_escalated")]
    if recent.empty:
        return pd.DataFrame()
    cols = [column for column in ["date", "platform", "location", "item_name", "broad_theme", "complaint_state", "primary_emotion", "text", "state_reason"] if column in recent.columns]
    return recent.sort_values("date", ascending=False)[cols].head(200).reset_index(drop=True)


def compute_platform_risk_watch(df: pd.DataFrame) -> pd.DataFrame:
    reviews = prepare_dates(df)
    if reviews.empty or "platform" not in reviews.columns:
        return pd.DataFrame()
    rows = []
    for platform, group in reviews.groupby("platform"):
        total = len(group)
        complaints = int(group["complaint_state"].astype(str).isin(ACTIONABLE_STATES).sum()) if "complaint_state" in group.columns else 0
        unresolved = int(group["complaint_state"].astype(str).eq("unresolved_or_escalated").sum()) if "complaint_state" in group.columns else 0
        rows.append(
            {
                "platform": platform,
                "total_reviews": total,
                "complaint_ratio": round(complaints / max(total, 1), 4),
                "unresolved_ratio": round(unresolved / max(complaints, 1), 4) if complaints else 0.0,
                "avg_rating": round(pd.to_numeric(group["rating"], errors="coerce").mean(), 3) if "rating" in group.columns else None,
            }
        )
    watch = pd.DataFrame(rows)
    if watch.empty:
        return watch
    watch["platform_risk_score"] = (
        55 * watch["complaint_ratio"]
        + 35 * watch["unresolved_ratio"]
        + 10 * np.maximum(0, (3.0 - watch["avg_rating"].fillna(3.0)) / 2.0)
    ).round(2)
    return watch.sort_values("platform_risk_score", ascending=False).reset_index(drop=True)
