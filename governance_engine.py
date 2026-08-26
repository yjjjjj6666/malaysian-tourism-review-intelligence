from __future__ import annotations

import pandas as pd

from config import NON_ACTIONABLE_THEMES


THEME_STAKEHOLDERS = {
    "Booking / Refund / Reservation problems": "Platform operator / booking management team / customer support",
    "Customer support / Complaint handling problems": "Customer support center / escalation team / service operations",
    "Scam / Fake listing / Trust problems": "Trust & safety / compliance / platform operations",
    "Service quality / Staff attitude problems": "Frontline operations / service manager / training lead",
    "Cleanliness / Environment / Facility problems": "Property operations / housekeeping / facilities management",
    "Food quality / Dining problems": "Kitchen operations / restaurant manager / quality assurance",
    "Technical / App / Payment problems": "Product engineering / payment operations / QA",
    "Pricing / Hidden charge / Overpricing problems": "Revenue management / pricing governance / finance operations",
}

THEME_ACTIONS = {
    "Booking / Refund / Reservation problems": "Tighten booking-status sync, shorten refund SLA, and add manual escalation for reservation mismatches.",
    "Customer support / Complaint handling problems": "Set response-time KPI, add human takeover, and review unresolved backlog weekly.",
    "Scam / Fake listing / Trust problems": "Escalate to trust and safety, audit listing integrity, and add fraud-review workflow immediately.",
    "Service quality / Staff attitude problems": "Launch coaching for frontline staff and track repeat complaints by property.",
    "Cleanliness / Environment / Facility problems": "Prioritize housekeeping checks, facilities maintenance, and preventive hygiene audits.",
    "Food quality / Dining problems": "Audit freshness, menu consistency, and kitchen quality-control practices.",
    "Technical / App / Payment problems": "Patch broken flows, monitor payment failures, and add rollback-safe incident response.",
    "Pricing / Hidden charge / Overpricing problems": "Review pricing transparency, fee disclosure, and escalation handling for charge disputes.",
}

THEME_LIKELY_CAUSES = {
    "Booking / Refund / Reservation problems": "Booking workflow failure, delayed refund handling, reservation mismatch, weak booking-status synchronization",
    "Customer support / Complaint handling problems": "Slow response, unresolved ticket handling, ineffective escalation, overreliance on bot support",
    "Scam / Fake listing / Trust problems": "Misleading listing information, fake inventory, weak merchant verification, inconsistent online description and actual service",
    "Service quality / Staff attitude problems": "Inconsistent service standards, weak frontline training, overload during peak periods, poor complaint recovery",
    "Cleanliness / Environment / Facility problems": "Weak housekeeping controls, delayed maintenance, poor hygiene inspection discipline, property-condition mismatch",
    "Food quality / Dining problems": "Unstable kitchen quality control, inconsistent freshness, menu execution gaps, weak service coordination",
    "Technical / App / Payment problems": "Broken app flows, payment gateway instability, weak release QA, poor incident escalation for digital journeys",
    "Pricing / Hidden charge / Overpricing problems": "Poor fee disclosure, inconsistent pricing governance, weak partner controls, mismatch between shown and charged prices",
}

THEME_OPERATIONAL_IMPACTS = {
    "Booking / Refund / Reservation problems": "High churn risk, refund-cost escalation, and severe trust damage at point of purchase",
    "Customer support / Complaint handling problems": "Complaint backlog growth, repeat contact volume, and weak recovery after service failure",
    "Scam / Fake listing / Trust problems": "Trust-and-safety exposure, reputational damage, and regulatory risk if complaints accumulate",
    "Service quality / Staff attitude problems": "Lower repeat visits, weaker service reputation, and higher frontline escalation volume",
    "Cleanliness / Environment / Facility problems": "Property-level reputation damage, health and safety concerns, and reduced guest confidence",
    "Food quality / Dining problems": "Lower dining conversion, weaker brand perception, and repeat dissatisfaction for in-venue experiences",
    "Technical / App / Payment problems": "Checkout drop-off, payment failure cost, and broader platform reliability concerns",
    "Pricing / Hidden charge / Overpricing problems": "Dispute volume increase, conversion drop, and stronger accusations of unfair treatment",
}


def _priority_from_scores(
    complaint_state: str,
    trend_status: str | None,
    primary_emotion: str | None,
    unresolved_score: float,
    escalation_score: float,
) -> tuple[str, float]:
    score = 1.2
    if complaint_state == "unresolved_or_escalated":
        score += 2.0
    elif complaint_state == "complaint":
        score += 1.0

    if trend_status == "Rising":
        score += 0.8
    elif trend_status == "Stable":
        score += 0.3

    if primary_emotion in {"warning_or_trust_risk", "anger"}:
        score += 0.7
    elif primary_emotion in {"frustration", "disappointment"}:
        score += 0.4

    score += min(1.2, unresolved_score + escalation_score)
    score = round(min(score, 5.0), 2)

    if score >= 4.2:
        return "High", score
    if score >= 2.8:
        return "Medium", score
    return "Low", score


def recommend_for_record(record: pd.Series | dict, trend_status: str | None = None) -> dict[str, object]:
    theme = record.get("broad_theme") or "General service risk"
    complaint_state = str(record.get("complaint_state") or "general_opinion")
    primary_emotion = record.get("primary_emotion")
    unresolved_score = float(record.get("unresolved_score") or 0.0)
    escalation_score = float(record.get("escalation_score") or 0.0)
    stakeholder = THEME_STAKEHOLDERS.get(theme, "Operations / management")
    action = THEME_ACTIONS.get(theme, "Investigate the issue, assign ownership, and monitor repeat complaints.")

    priority_level, priority_score = _priority_from_scores(
        complaint_state=complaint_state,
        trend_status=trend_status,
        primary_emotion=primary_emotion,
        unresolved_score=unresolved_score,
        escalation_score=escalation_score,
    )

    reasoning_bits = [complaint_state.replace("_", " ")]
    if trend_status:
        reasoning_bits.append(f"trend {trend_status.lower()}")
    if primary_emotion:
        reasoning_bits.append(f"emotion {primary_emotion}")
    if unresolved_score >= 0.5:
        reasoning_bits.append("high unresolved score")
    if escalation_score >= 0.4:
        reasoning_bits.append("high escalation score")

    return {
        "stakeholder": stakeholder,
        "priority_level": priority_level,
        "priority_score": priority_score,
        "recommended_action": action,
        "reasoning_snippet": ", ".join(reasoning_bits),
    }


def attach_governance_signals(
    enriched_reviews: pd.DataFrame,
    theme_trend_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    reviews = enriched_reviews.copy()
    trend_lookup = {}
    if theme_trend_summary is not None and not theme_trend_summary.empty and "broad_theme" in theme_trend_summary.columns:
        trend_lookup = (
            theme_trend_summary.set_index("broad_theme")["trend_status"].astype(str).to_dict()
        )

    rows = []
    for _, row in reviews.iterrows():
        theme = row.get("broad_theme")
        if pd.isna(theme) or str(theme).strip().lower() in NORMALIZED_NON_ACTIONABLE_THEMES:
            continue
        trend_status = trend_lookup.get(theme)
        signal = recommend_for_record(row, trend_status=trend_status)
        rows.append(
            {
                "review_uid": row.get("review_uid"),
                "review_id": row.get("review_id"),
                "date": row.get("date"),
                "platform": row.get("platform"),
                "item_name": row.get("item_name"),
                "location": row.get("location"),
                "broad_theme": theme,
                "complaint_state": row.get("complaint_state"),
                "primary_emotion": row.get("primary_emotion"),
                "trend_status": trend_status,
                **signal,
            }
        )
    return pd.DataFrame(rows)


def summarize_governance_by_theme(
    enriched_reviews: pd.DataFrame,
    governance_signals: pd.DataFrame,
    theme_trend_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    reviews = enriched_reviews.copy()
    actionable = reviews[reviews["broad_theme"].notna()].copy() if "broad_theme" in reviews.columns else pd.DataFrame()
    if actionable.empty:
        return pd.DataFrame()
    actionable = actionable[~actionable["broad_theme"].astype(str).str.strip().str.lower().isin(NORMALIZED_NON_ACTIONABLE_THEMES)].copy()
    if actionable.empty:
        return pd.DataFrame()

    trend_summary = theme_trend_summary.copy() if theme_trend_summary is not None else pd.DataFrame()
    trend_lookup = trend_summary.set_index("broad_theme").to_dict("index") if not trend_summary.empty and "broad_theme" in trend_summary.columns else {}

    rows = []
    for theme_name, group in actionable.groupby("broad_theme"):
        complaint_count = int(group["complaint_state"].astype(str).isin({"complaint", "unresolved_or_escalated"}).sum()) if "complaint_state" in group.columns else len(group)
        unresolved_count = int(group["complaint_state"].astype(str).eq("unresolved_or_escalated").sum()) if "complaint_state" in group.columns else 0
        avg_rating = round(pd.to_numeric(group["rating"], errors="coerce").mean(), 3) if "rating" in group.columns else None
        theme_signals = governance_signals[governance_signals["broad_theme"] == theme_name] if not governance_signals.empty else pd.DataFrame()
        priority_level = "Low"
        priority_score = 0.0
        stakeholder = THEME_STAKEHOLDERS.get(theme_name, "Operations / management")
        action = THEME_ACTIONS.get(theme_name, "Investigate the issue and assign ownership.")
        reasoning = ""
        if not theme_signals.empty:
            top_signal = theme_signals.sort_values("priority_score", ascending=False).iloc[0]
            priority_level = top_signal["priority_level"]
            priority_score = float(top_signal["priority_score"])
            stakeholder = top_signal["stakeholder"]
            action = top_signal["recommended_action"]
            reasoning = top_signal["reasoning_snippet"]

        trend_row = trend_lookup.get(theme_name, {})
        rows.append(
            {
                "broad_theme": theme_name,
                "count": len(group),
                "complaint_count": complaint_count,
                "unresolved_count": unresolved_count,
                "percentage": round(len(group) / max(len(actionable), 1) * 100, 4),
                "avg_rating": avg_rating,
                "priority_level": priority_level,
                "priority_score": round(priority_score, 2),
                "recent_90d_count": int(trend_row.get("recent_90d_count", 0)),
                "recent_90d_ratio": float(trend_row.get("recent_90d_ratio", 0.0)),
                "recent_unresolved_count": int(trend_row.get("recent_unresolved_count", 0)),
                "recent_unresolved_ratio": float(trend_row.get("recent_unresolved_ratio", 0.0)),
                "trend_status": trend_row.get("trend_status"),
                "stakeholder": stakeholder,
                "recommended_action": action,
                "reasoning_snippet": reasoning,
            }
        )

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    return summary.sort_values(
        ["priority_score", "recent_unresolved_count", "count"],
        ascending=False,
    ).reset_index(drop=True)
NORMALIZED_NON_ACTIONABLE_THEMES = {str(item).strip().lower() for item in NON_ACTIONABLE_THEMES}
