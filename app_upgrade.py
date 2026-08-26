from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from complaint_state import classify_complaint_state
from config import (
    DB_BACKEND,
    DB_PATH,
    DB_TARGET,
    GROUPED_SENTIMENT_XLMR_MODEL_DIR,
    NON_ACTIONABLE_THEMES,
    PLACE_INTELLIGENCE_SUPPORTED_PLATFORMS,
    UPGRADE_ESCALATION_WATCH_CSV,
    UPGRADE_EXPORT_MANIFEST_JSON,
    UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV,
    UPGRADE_PLACE_SUMMARY_CSV,
    UPGRADE_PLATFORM_RISK_CSV,
    UPGRADE_REVIEWS_ENRICHED_CSV,
    UPGRADE_REVIEWS_ENRICHED_PARQUET,
    UPGRADE_THEME_MONTHLY_COUNTS_CSV,
    UPGRADE_THEME_RECENT_SUMMARY_CSV,
    UPGRADE_TIME_FILTER_OPTIONS,
)
from governance_engine import attach_governance_signals, recommend_for_record, summarize_governance_by_theme
from review_lab_analysis import build_review_level_sentiment, build_theme_router, infer_theme_hybrid
from review_store import (
    database_exists,
    ensure_human_feedback_table,
    fetch_recent_human_feedback,
    insert_human_feedback,
    query_table,
)
from time_intelligence import (
    apply_time_window,
    compute_monthly_theme_counts,
    compute_platform_risk_watch,
    compute_recent_escalation_watch,
    compute_recent_theme_summary,
)


st.set_page_config(
    page_title="Malaysian Tourism Review Intelligence System - Upgrade",
    page_icon="MY",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #102a2e;
        --muted: #557277;
        --teal: #0f766e;
        --teal-soft: #dff5ef;
        --sand: #f2c66d;
        --paper: rgba(255, 255, 255, 0.86);
        --line: rgba(15, 118, 110, 0.18);
    }
    html, body, .stApp {
        font-family: "Aptos", "Trebuchet MS", sans-serif;
        color: var(--ink);
    }
    .material-symbols-rounded, .material-symbols-outlined {
        font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
        font-weight: normal;
        font-style: normal;
        letter-spacing: normal;
        text-transform: none;
        white-space: nowrap;
        word-wrap: normal;
        direction: ltr;
    }
    .stApp {
        background:
            radial-gradient(circle at 88% 4%, rgba(242, 198, 109, 0.18), transparent 27rem),
            radial-gradient(circle at 8% 12%, rgba(15, 118, 110, 0.13), transparent 30rem),
            linear-gradient(180deg, #f8fbf8 0%, #eef6f3 100%);
    }
    [data-testid="stHeader"] {background: transparent;}
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c3538 0%, #123f42 100%);
        border-right: 1px solid rgba(255,255,255,0.12);
    }
    [data-testid="stSidebar"] * {color: #f4fbf8;}
    [data-testid="stSidebar"] [data-baseweb="radio"] label {
        border-radius: 0.65rem;
        padding: 0.2rem 0.35rem;
    }
    .block-container {
        max-width: 1480px;
        padding-top: 1.15rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 {
        font-family: Georgia, "Times New Roman", serif;
        letter-spacing: -0.025em;
        color: var(--ink);
    }
    [data-testid="stMetric"] {
        min-height: 7.2rem;
        padding: 1rem 1.05rem;
        border: 1px solid var(--line);
        border-radius: 1rem;
        background: linear-gradient(145deg, rgba(255,255,255,0.95), rgba(223,245,239,0.68));
        box-shadow: 0 10px 28px rgba(16, 42, 46, 0.07);
    }
    [data-testid="stMetricLabel"] {color: var(--muted);}
    [data-testid="stMetricLabel"] p {
        overflow: visible;
        text-overflow: clip;
        white-space: normal;
        line-height: 1.2;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-size: clamp(1.55rem, 2.2vw, 2.35rem);
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 999px;
        border: 1px solid var(--teal);
        font-weight: 700;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0f766e, #168f83);
        border: none;
        box-shadow: 0 8px 20px rgba(15, 118, 110, 0.2);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        padding: 0.35rem;
        border-radius: 0.9rem;
        background: rgba(15, 118, 110, 0.08);
        overflow-x: auto;
    }
    .stTabs [data-baseweb="tab"] {
        min-height: 2.8rem;
        padding: 0.45rem 0.9rem;
        border-radius: 0.65rem;
        font-weight: 700;
    }
    .stTabs [aria-selected="true"] {background: white;}
    .thesis-hero {
        margin: 0.35rem 0 1rem;
        padding: 1.2rem 1.35rem;
        border: 1px solid var(--line);
        border-radius: 1.15rem;
        background: linear-gradient(115deg, rgba(12,53,56,0.98), rgba(15,118,110,0.92));
        box-shadow: 0 18px 45px rgba(12,53,56,0.16);
        color: white;
    }
    .thesis-hero .eyebrow {
        margin-bottom: 0.35rem;
        color: #f2c66d;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .thesis-hero .headline {
        margin: 0;
        color: white;
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.55rem;
        line-height: 1.25;
    }
    .thesis-hero .summary {
        margin: 0.55rem 0 0;
        max-width: 72rem;
        color: rgba(255,255,255,0.84);
        font-size: 0.94rem;
    }
    .flow-arrow {
        display: flex;
        min-height: 9rem;
        align-items: center;
        justify-content: center;
        color: var(--teal);
        font-size: 1.8rem;
        font-weight: 800;
    }
    .boundary-note {
        margin: 0.8rem 0 1.1rem;
        padding: 0.75rem 0.95rem;
        border-left: 4px solid var(--sand);
        border-radius: 0.35rem;
        background: rgba(242, 198, 109, 0.14);
        color: #5c4a20;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 4rem;
        }
        .thesis-hero .headline {font-size: 1.25rem;}
        [data-testid="stMetric"] {min-height: 6.2rem;}
        .flow-arrow {min-height: 2.5rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

THEME_RULES = {
    "Booking / Refund / Reservation problems": ["booking", "reservation", "refund", "cancel", "voucher", "ticket", "退款", "tempahan", "batal"],
    "Customer support / Complaint handling problems": ["customer service", "support", "hotline", "no response", "no reply", "客服", "aduan", "sokongan"],
    "Scam / Fake listing / Trust problems": ["scam", "fake", "fraud", "misleading", "骗局", "虚假", "tipu", "penipuan"],
    "Service quality / Staff attitude problems": ["rude", "staff", "attitude", "poor service", "waiter", "服务", "态度", "layanan"],
    "Cleanliness / Environment / Facility problems": ["dirty", "filthy", "unclean", "smell", "noise", "toilet", "bathroom", "卫生", "脏", "kotor", "busuk", "bising"],
    "Food quality / Dining problems": ["food", "meal", "dish", "restaurant", "breakfast", "晚餐", "食物", "makanan", "sedap"],
    "Technical / App / Payment problems": ["app", "payment", "login", "error", "bug", "button", "支付", "扣款", "pembayaran"],
    "Pricing / Hidden charge / Overpricing problems": ["price", "pricing", "hidden fee", "overcharge", "expensive", "价格", "收费", "mahal", "caj"],
}

MODEL_DIR_CANDIDATES = (
    GROUPED_SENTIMENT_XLMR_MODEL_DIR,
    Path(__file__).resolve().parent / "models" / "mbert_main_v1",
    Path(__file__).resolve().parent / "models" / "xlmr_main_v2",
    Path(__file__).resolve().parent / "xlmr_main_v1",
)
SUPERVISED_COMPLAINT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "complaint_state_supervised_linear_svc.joblib"
SUPERVISED_THEME_MODEL_PATH = Path(__file__).resolve().parent / "models" / "theme_routing_supervised_linear_svc.joblib"
_PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_MANIFEST_PATH = _PROJECT_ROOT / "MODEL_MANIFEST.json"
DEPLOYED_TOPIC_MODEL_DIR = Path(
    os.environ.get(
        "THESIS_TOPIC_MODEL_DIR",
        str(
            _PROJECT_ROOT
            / "models"
            / "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42"
            / "seed_42"
        ),
    )
)
DEPLOYED_BACKBONE_DIR = _PROJECT_ROOT / "models" / "my_tourxlm_r"
DEPLOYED_GATE_MODEL_DIR = Path(
    os.environ.get(
        "THESIS_GATE_MODEL_DIR",
        str(
            _PROJECT_ROOT
            / "models"
            / "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42"
            / "seed_42"
        ),
    )
)
ARCHIVED_ROUND9_MODEL_DIR = (
    Path(__file__).resolve().parent
    / "models"
    / "my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42"
    / "seed_42"
)
CURRENT_MULTILABEL_ROUND_LABEL = os.environ.get(
    "THESIS_DEPLOYMENT_ROUND_LABEL",
    "Path A/B + Native Malay v2",
)
CURRENT_MULTILABEL_MODEL_LABEL = os.environ.get(
    "THESIS_DEPLOYMENT_MODEL_LABEL",
    "MY-TourXLM-R-ML v2 seed-42 deployment checkpoint",
)
RESEARCH_CLAIM_MODEL_LABEL = "v2 five-seed controlled comparison"
DEPLOYMENT_MODEL_LABEL = os.environ.get(
    "THESIS_DEPLOYMENT_PIPELINE_LABEL",
    "complete v2 gate + v2 topic pipeline",
)
V2_CONTROLLED_EVIDENCE = {
    "xlmr_macro_f1": 0.6924,
    "my_tourxlm_r_macro_f1": 0.7122,
    "delta": 0.0198,
    "ci_low": 0.0074,
    "ci_high": 0.0322,
    "seed_wins": "5/5",
    "integration_checks": "44/44",
}
LABEL_MAP = {0: "neg", 1: "neu", 2: "pos"}
COMPLAINT_LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
TOPIC_ACTIONS = {
    "food": {
        "owner": "F&B / operations team",
        "actions": [
            "Check repeated comments about taste, freshness, menu clarity, and serving temperature.",
            "Review supplier quality, kitchen preparation steps, and dish availability for the mentioned outlet.",
            "Reply with a concrete recovery action such as replacement, refund review, or menu correction.",
        ],
    },
    "service": {
        "owner": "Customer service / front-line team",
        "actions": [
            "Audit response time, queue handling, staff tone, and handover between shifts.",
            "Create a case ticket when the review mentions no reply, rude staff, or unresolved support.",
            "Coach staff with the exact review text and require a follow-up reply within the service SLA.",
        ],
    },
    "facility_condition": {
        "owner": "Maintenance / property team",
        "actions": [
            "Inspect the specific room, ride, vehicle, equipment, or public area mentioned in the review.",
            "Log broken, old, noisy, smelly, or unsafe facilities as maintenance issues with due dates.",
            "Update booking or attraction descriptions if photos or listed facilities no longer match reality.",
        ],
    },
    "cleanliness": {
        "owner": "Housekeeping / hygiene team",
        "actions": [
            "Run a hygiene check for dirt, stains, pests, mould, toilets, bedding, and dining areas.",
            "Increase spot checks for the affected location and record before/after cleaning evidence.",
            "Escalate repeated cleanliness complaints because they directly affect trust and safety.",
        ],
    },
    "value": {
        "owner": "Pricing / revenue team",
        "actions": [
            "Compare price complaints with service quality, hidden fees, refund terms, and competitor prices.",
            "Clarify what is included in the price and remove unclear fees from booking descriptions.",
            "Offer service recovery when the complaint links price with poor quality or unmet expectations.",
        ],
    },
    "location_access": {
        "owner": "Transport / visitor access team",
        "actions": [
            "Check parking, signage, entrance routing, public transport links, and wayfinding instructions.",
            "Add clearer arrival guidance to the listing when visitors mention hard-to-find locations.",
            "Coordinate with local transport or site staff if access issues repeat in the same area.",
        ],
    },
    "other": {
        "owner": "Operations manager",
        "actions": [
            "Read the review manually because the issue may involve booking rules, policy, safety, or mixed topics.",
            "Assign the case to the closest owner after checking the text and customer context.",
            "If similar 'other' cases repeat, create a new sub-category for future monitoring.",
        ],
    },
}
TOPIC_EXPLANATIONS = {
    "food": "Food, drink, taste, menu, serving size, portion, freshness, or dining quality.",
    "service": "Staff attitude, waiting time, response speed, communication, support, or complaint handling.",
    "facility_condition": "Broken, old, noisy, unsafe, missing, or poorly maintained rooms, equipment, rides, vehicles, or public areas.",
    "cleanliness": "Dirty areas, smell, pests, stains, toilet hygiene, room hygiene, table hygiene, or poor cleaning.",
    "value": "Price, overcharge, refund, hidden fee, value for money, portion-price mismatch, or unmet paid expectations.",
    "location_access": "Parking, entrance, transport, route, signage, queue access, hard-to-find places, or arrival difficulty.",
    "other": "Booking rules, policy, app/platform issue, safety, mixed issue, or a complaint that does not clearly fit the other six labels.",
}
TOPIC_CAUTION = {
    "other": "This label is broad. Read the text manually and check whether a more specific label should be used.",
    "location_access": "This label can be over-predicted when a review only mentions location positively. Check whether access is truly a complaint.",
}
TOPIC_EVIDENCE_TERMS = {
    "food": ["food", "breakfast", "meal", "dish", "menu", "taste", "portion", "cold food", "makanan"],
    "service": ["staff", "service", "queue", "waiting", "wait", "check in", "support", "reply", "rude", "slow"],
    "facility_condition": ["broken", "old", "facility", "room", "equipment", "aircond", "elevator", "maintenance"],
    "cleanliness": ["dirty", "clean", "unclean", "toilet", "smell", "stain", "dust", "pest", "mould"],
    "value": ["price", "expensive", "tax", "fee", "charge", "refund", "value", "overpriced"],
    "location_access": ["location", "entrance", "sign", "signage", "parking", "shuttle", "transport", "far", "hard to find"],
    "other": ["policy", "booking", "ticket", "rule", "safety", "photo", "app", "voucher", "information"],
}
POSITIVE_TOPIC_MENTION_PATTERNS = {
    "cleanliness": ["was clean", "very clean", "clean room", "room was clean", "clean and", "clean hotel"],
    "location_access": ["good location", "great location", "nice location", "convenient location", "near station", "easy to access"],
    "food": ["good breakfast", "nice breakfast", "good food", "food was good", "delicious"],
}
NEGATIVE_ACCESS_TERMS = ["far", "hard to find", "confusing", "no parking", "difficult", "too far", "poor signage"]
NEGATIVE_CLEANLINESS_TERMS = ["dirty", "unclean", "smell", "stain", "pest", "mould", "filthy"]
MULTILINGUAL_TOPIC_CUES = {
    "food": [
        "food was cold",
        "cold food",
        "breakfast was cold",
        "bad food",
        "makanan sejuk",
        "makanan tidak sedap",
        "食物冷",
        "早餐冷",
        "不好吃",
    ],
    "service": [
        "staff were slow",
        "staff was slow",
        "staff were rude",
        "slow service",
        "nobody replied",
        "staf lambat",
        "lambat membantu",
        "layanan lambat",
        "服务很慢",
        "服务很差",
        "员工服务很慢",
    ],
    "facility_condition": [
        "broken",
        "old room",
        "aircond not working",
        "lift rosak",
        "bilik rosak",
        "设施坏",
        "房间旧",
    ],
    "cleanliness": [
        "dirty",
        "not clean",
        "smell",
        "smelled",
        "toilet was dirty",
        "kotor",
        "bau",
        "tidak bersih",
        "不干净",
        "很脏",
        "异味",
        "厕所不干净",
        "房间有异味",
    ],
    "value": [
        "expensive",
        "overpriced",
        "not worth",
        "mahal",
        "tidak berbaloi",
        "太贵",
        "不值得",
    ],
    "location_access": [
        "parking was difficult",
        "parking was very hard",
        "parking susah",
        "hard to find",
        "difficult to find",
        "entrance was hard",
        "停车难",
        "难找",
        "入口难找",
    ],
    "other": [
        "booking problem",
        "refund pending",
        "payment failed",
        "tempahan bermasalah",
        "tiket",
        "预订问题",
        "退款",
        "付款失败",
    ],
}
POSITIVE_REVIEW_CUES = [
    "friendly",
    "helpful",
    "very helpful",
    "clean room",
    "room was clean",
    "great location",
    "good location",
    "easy parking",
    "convenient",
    "excellent",
    "很好",
    "很干净",
    "很友善",
    "很方便",
    "位置也很方便",
    "bersih",
    "mesra",
    "mudah",
    "bagus",
]
NEGATIVE_REVIEW_CUES = [
    "dirty",
    "slow",
    "rude",
    "bad",
    "cold",
    "difficult",
    "hard to find",
    "not clean",
    "smell",
    "kotor",
    "lambat",
    "susah",
    "tidak bersih",
    "不干净",
    "很慢",
    "很差",
    "异味",
    "冷",
    "难",
]
VERIFIED_DEMO_EXAMPLES = {
    "Custom review": "",
    "English complaint": "The room smelled bad, the staff were slow, and parking was very hard.",
    "Chinese complaint": "房间有异味，厕所不干净，员工服务很慢。",
    "Malay complaint": "Bilik berbau, tandas tidak bersih, dan staf sangat lambat membantu.",
    "English + Chinese": "The room was dirty，而且服务很慢，front desk did not explain anything.",
    "English + Malay": "Parking was difficult and staf lambat membantu at the counter.",
    "Chinese + Malay": "厕所不干净，bilik berbau，而且 staf lambat membantu.",
    "English + Chinese + Malay": "The staff were slow，厕所不干净，dan bilik berbau.",
    "Positive review": "Bilik bersih, staff were friendly, 房间很干净，而且 location was convenient.",
    "Complaint followed by recovery": "The toilet was dirty and service was slow, but the manager apologized and fixed it later.",
}
PAGE_OPTIONS = [
    "Home / Research Overview",
    "Place Intelligence",
    "Review Intelligence Lab",
    "Governance & Action Center",
]
TIME_MODE_OPTIONS = ["Use preset", "Use custom dates"]
REVIEW_LAB_MODE_OPTIONS = [
    "Operational theme evidence",
    "Supervised experimental theme heads",
]
NORMALIZED_NON_ACTIONABLE_THEMES = {str(item).strip().lower() for item in NON_ACTIONABLE_THEMES}
HUMAN_FEEDBACK_MODEL_VERSION = "Complete v2 gate + v2 topic feedback layer"
HUMAN_FEEDBACK_DECISIONS = [
    "accept_prediction",
    "partially_correct",
    "wrong_prediction",
    "not_sure",
]
HUMAN_FEEDBACK_ROLES = [
    "Tourism manager",
    "Hotel / restaurant operator",
    "Tourism or hospitality student",
    "Research annotator",
    "Other reviewer",
]


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def manual_review_uid(text: str) -> str:
    digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:24]
    return f"manual_review_{digest}"


def json_payload(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def topic_scores_for_feedback(topic_scores: object) -> list[dict[str, object]]:
    if not isinstance(topic_scores, pd.DataFrame) or topic_scores.empty:
        return []
    useful_columns = [
        column
        for column in ["complaint_topic", "probability", "threshold", "selected"]
        if column in topic_scores.columns
    ]
    if not useful_columns:
        useful_columns = list(topic_scores.columns)
    return topic_scores[useful_columns].to_dict(orient="records")


def _first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


@st.cache_resource
def load_sentiment_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = _first_existing(*MODEL_DIR_CANDIDATES)
    if model_dir is None:
        return None, None, None
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return model_dir, tokenizer, model


@st.cache_resource
def load_theme_router():
    return build_theme_router(THEME_RULES)


@st.cache_resource
def load_supervised_complaint_model():
    if not SUPERVISED_COMPLAINT_MODEL_PATH.exists():
        return None
    return joblib.load(SUPERVISED_COMPLAINT_MODEL_PATH)


@st.cache_resource
def load_supervised_theme_model():
    if not SUPERVISED_THEME_MODEL_PATH.exists():
        return None
    return joblib.load(SUPERVISED_THEME_MODEL_PATH)


def predict_sentiment_for_text(text: str) -> dict[str, object]:
    model_dir, tokenizer, model = load_sentiment_model()
    result = build_review_level_sentiment(
        text=text,
        tokenizer=tokenizer,
        model=model,
        label_map=LABEL_MAP,
        max_length=256,
    )
    result["prediction_source"] = str(model_dir) if model_dir is not None else result["prediction_source"]
    return result


@st.cache_data
def load_upgrade_assets():
    metadata = {}
    enriched_reviews = pd.DataFrame()
    governance_theme_summary = pd.DataFrame()
    database_error = ""

    if database_exists(DB_TARGET):
        try:
            enriched_reviews = query_table(
                DB_TARGET,
                """
            SELECT
                rr.review_uid,
                rr.review_id,
                rr.source_review_id,
                rr.text,
                rr.rating,
                rr.label,
                rr.date,
                rr.platform,
                rr.source_file,
                rr.location,
                rr.item_name,
                rr.country,
                rr.final_lang,
                tp.broad_theme,
                cp.complaint_state,
                cp.complaint_score,
                cp.unresolved_score,
                cp.escalation_score,
                cp.state_reason,
                cp.owner_reply_present,
                cp.primary_emotion,
                cp.secondary_emotion,
                cp.emotion_confidence,
                gs.priority_level,
                gs.priority_score,
                gs.recommended_action,
                gs.stakeholder,
                gs.trend_status
            FROM raw_reviews rr
            LEFT JOIN theme_predictions tp ON rr.review_uid = tp.review_uid
            LEFT JOIN complaint_state_predictions cp ON rr.review_uid = cp.review_uid
            LEFT JOIN governance_signals gs ON rr.review_uid = gs.review_uid
                """,
            )
            governance_theme_summary = query_table(DB_TARGET, "SELECT * FROM governance_theme_summary")
            meta_rows = query_table(DB_TARGET, "SELECT key, value FROM refresh_metadata")
            metadata = dict(zip(meta_rows["key"], meta_rows["value"]))
        except Exception as exc:
            enriched_reviews = pd.DataFrame()
            governance_theme_summary = pd.DataFrame()
            metadata = {}
            database_error = f"{type(exc).__name__}: {exc}"

    if enriched_reviews.empty:
        source_path = _first_existing(UPGRADE_REVIEWS_ENRICHED_PARQUET, UPGRADE_REVIEWS_ENRICHED_CSV)
        if source_path is not None:
            enriched_reviews = pd.read_parquet(source_path) if source_path.suffix == ".parquet" else pd.read_csv(source_path)
    if governance_theme_summary.empty and UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV.exists():
        governance_theme_summary = pd.read_csv(UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV)
    if not metadata and UPGRADE_EXPORT_MANIFEST_JSON.exists():
        metadata = pd.read_json(UPGRADE_EXPORT_MANIFEST_JSON, typ="series").to_dict()
    if database_error:
        metadata["database_fallback_reason"] = database_error
    metadata.setdefault("db_backend", DB_BACKEND)
    metadata.setdefault("db_target", str(DB_TARGET))

    if "date" in enriched_reviews.columns:
        enriched_reviews["date"] = pd.to_datetime(enriched_reviews["date"], errors="coerce", format="mixed")
    else:
        enriched_reviews["date"] = pd.NaT

    monthly_theme_counts = pd.read_csv(UPGRADE_THEME_MONTHLY_COUNTS_CSV) if UPGRADE_THEME_MONTHLY_COUNTS_CSV.exists() else pd.DataFrame()
    recent_theme_summary = pd.read_csv(UPGRADE_THEME_RECENT_SUMMARY_CSV) if UPGRADE_THEME_RECENT_SUMMARY_CSV.exists() else pd.DataFrame()
    place_summary = pd.read_csv(UPGRADE_PLACE_SUMMARY_CSV) if UPGRADE_PLACE_SUMMARY_CSV.exists() else pd.DataFrame()
    escalation_watch = pd.read_csv(UPGRADE_ESCALATION_WATCH_CSV) if UPGRADE_ESCALATION_WATCH_CSV.exists() else pd.DataFrame()
    platform_risk_watch = pd.read_csv(UPGRADE_PLATFORM_RISK_CSV) if UPGRADE_PLATFORM_RISK_CSV.exists() else pd.DataFrame()

    return {
        "metadata": metadata,
        "enriched_reviews": enriched_reviews,
        "monthly_theme_counts": monthly_theme_counts,
        "recent_theme_summary": recent_theme_summary,
        "place_summary": place_summary,
        "escalation_watch": escalation_watch,
        "platform_risk_watch": platform_risk_watch,
        "governance_theme_summary": governance_theme_summary,
    }


def infer_theme_for_text(text: str) -> tuple[str | None, pd.DataFrame]:
    return infer_theme_hybrid(text, THEME_RULES, load_theme_router())


def _resolve_model_classes(model) -> list[str]:
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps") and "clf" in model.named_steps:
        classes = getattr(model.named_steps["clf"], "classes_", None)
    if classes is None:
        return []
    return [str(item) for item in list(classes)]


def predict_supervised_complaint_state(text: str) -> tuple[str | None, pd.DataFrame]:
    model = load_supervised_complaint_model()
    if model is None:
        return None, pd.DataFrame()
    frame = pd.DataFrame([{"text": str(text or "")}])
    label = str(model.predict(frame)[0])
    classes = _resolve_model_classes(model)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(frame)[0]
        score_df = pd.DataFrame(
            {
                "complaint_state": classes,
                "probability": [round(float(score), 4) for score in probs],
            }
        ).sort_values("probability", ascending=False, ignore_index=True)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(frame)[0]
        score_df = pd.DataFrame(
            {
                "complaint_state": classes,
                "decision_score": [round(float(score), 4) for score in scores],
            }
        ).sort_values("decision_score", ascending=False, ignore_index=True)
    else:
        score_df = pd.DataFrame({"complaint_state": [label]})
    return label, score_df


def predict_supervised_theme(text: str) -> tuple[str | None, pd.DataFrame]:
    model = load_supervised_theme_model()
    if model is None:
        return None, pd.DataFrame()
    frame = pd.DataFrame([{"text": str(text or "")}])
    label = str(model.predict(frame)[0])
    classes = _resolve_model_classes(model)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(frame)[0]
        score_df = pd.DataFrame(
            {
                "broad_theme": classes,
                "supervised_score": [round(float(score), 4) for score in scores],
            }
        ).sort_values("supervised_score", ascending=False, ignore_index=True)
    elif hasattr(model, "predict_proba"):
        probs = model.predict_proba(frame)[0]
        score_df = pd.DataFrame(
            {
                "broad_theme": classes,
                "probability": [round(float(score), 4) for score in probs],
            }
        ).sort_values("probability", ascending=False, ignore_index=True)
    else:
        score_df = pd.DataFrame({"broad_theme": [label]})
    return label, score_df


@st.cache_resource
def load_deployed_multilabel_model() -> dict[str, object]:
    model_state = DEPLOYED_TOPIC_MODEL_DIR / "model_state.pt"
    metrics_path = DEPLOYED_TOPIC_MODEL_DIR / "metrics.json"
    tokenizer_dir = DEPLOYED_TOPIC_MODEL_DIR / "tokenizer"
    required_paths = [
        model_state,
        metrics_path,
        tokenizer_dir / "tokenizer.json",
        DEPLOYED_BACKBONE_DIR / "config.json",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"available": False, "reason": "missing files: " + "; ".join(missing)}

    try:
        import json

        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        class DeployedMultilabelClassifier(nn.Module):
            def __init__(self, backbone_config, dropout: float):
                super().__init__()
                self.encoder = AutoModel.from_config(backbone_config)
                hidden_size = self.encoder.config.hidden_size
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(hidden_size, len(COMPLAINT_LABELS))

            def forward(self, input_ids, attention_mask):
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                pooled = getattr(outputs, "pooler_output", None)
                if pooled is None:
                    pooled = outputs.last_hidden_state[:, 0]
                return self.classifier(self.dropout(pooled))

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = metrics.get("config", {})
        dropout = float(config.get("dropout", 0.20))
        max_len = int(config.get("max_len", 192))
        thresholds = metrics.get("threshold", [0.5] * len(COMPLAINT_LABELS))
        if not isinstance(thresholds, list) or len(thresholds) != len(COMPLAINT_LABELS):
            thresholds = [0.5] * len(COMPLAINT_LABELS)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        backbone_config = AutoConfig.from_pretrained(str(DEPLOYED_BACKBONE_DIR), local_files_only=True)
        # Build on the meta device and assign mmap-backed tensors to avoid a second 1 GB copy at load time.
        with torch.device("meta"):
            model = DeployedMultilabelClassifier(backbone_config, dropout=dropout)
        state = torch.load(model_state, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        sequence_length = int(backbone_config.max_position_embeddings)
        model.encoder.embeddings.position_ids = torch.arange(sequence_length).expand((1, -1))
        model.encoder.embeddings.token_type_ids = torch.zeros((1, sequence_length), dtype=torch.long)
        model.to(device)
        model.eval()

        return {
            "available": True,
            "model": model,
            "tokenizer": tokenizer,
            "device": device,
            "max_len": max_len,
            "thresholds": [float(value) for value in thresholds],
            "metrics": metrics,
            "model_dir": str(DEPLOYED_TOPIC_MODEL_DIR),
        }
    except Exception as exc:
        return {"available": False, "reason": repr(exc)}


def predict_deployed_multilabel_topics(text: str) -> dict[str, object]:
    bundle = load_deployed_multilabel_model()
    if not bundle.get("available"):
        return {
            "available": False,
            "reason": str(bundle.get("reason", "The deployed v2 topic model is not available.")),
            "labels": [],
            "scores": pd.DataFrame(),
        }

    try:
        import torch

        tokenizer = bundle["tokenizer"]
        model = bundle["model"]
        device = bundle["device"]
        max_len = int(bundle["max_len"])
        thresholds = list(bundle["thresholds"])
        clean_text = " ".join(str(text or "").split())
        encoded = tokenizer(
            clean_text,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items() if key in {"input_ids", "attention_mask"}}
        with torch.no_grad():
            logits = model(**encoded)
            probs = torch.sigmoid(logits)[0].detach().cpu().tolist()

        labels = [
            label
            for label, probability, threshold in zip(COMPLAINT_LABELS, probs, thresholds)
            if float(probability) >= float(threshold)
        ]
        scores = pd.DataFrame(
            {
                "complaint_topic": COMPLAINT_LABELS,
                "probability": [round(float(value), 4) for value in probs],
                "threshold": [round(float(value), 4) for value in thresholds],
                "selected": [label in labels for label in COMPLAINT_LABELS],
            }
        ).sort_values(["selected", "probability"], ascending=[False, False], ignore_index=True)
        return {
            "available": True,
            "labels": labels,
            "scores": scores,
            "source": CURRENT_MULTILABEL_MODEL_LABEL,
            "review_hints": strong_multilingual_topic_hints(text),
            "model_dir": str(bundle["model_dir"]),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": repr(exc),
            "labels": [],
            "scores": pd.DataFrame(),
        }


@st.cache_resource
def load_deployed_no_complaint_gate() -> dict[str, object]:
    model_state = DEPLOYED_GATE_MODEL_DIR / "model_state.pt"
    metrics_path = DEPLOYED_GATE_MODEL_DIR / "metrics.json"
    tokenizer_dir = DEPLOYED_GATE_MODEL_DIR / "tokenizer"
    required_paths = [
        model_state,
        metrics_path,
        tokenizer_dir / "tokenizer.json",
        DEPLOYED_BACKBONE_DIR / "config.json",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return {"available": False, "reason": "missing files: " + "; ".join(missing)}

    try:
        import json

        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        class DeployedComplaintGate(nn.Module):
            def __init__(self, backbone_config, dropout: float):
                super().__init__()
                self.encoder = AutoModel.from_config(backbone_config)
                hidden_size = self.encoder.config.hidden_size
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(hidden_size, 1)

            def forward(self, input_ids, attention_mask):
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                pooled = getattr(outputs, "pooler_output", None)
                if pooled is None:
                    pooled = outputs.last_hidden_state[:, 0]
                return self.classifier(self.dropout(pooled)).squeeze(-1)

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = metrics.get("config", {})
        dropout = float(config.get("dropout", 0.20))
        max_len = int(config.get("max_len", 256))
        threshold = float(metrics.get("threshold", 0.50))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        backbone_config = AutoConfig.from_pretrained(str(DEPLOYED_BACKBONE_DIR), local_files_only=True)
        # Build on the meta device and assign mmap-backed tensors to avoid a second 1 GB copy at load time.
        with torch.device("meta"):
            model = DeployedComplaintGate(backbone_config, dropout=dropout)
        state = torch.load(model_state, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        sequence_length = int(backbone_config.max_position_embeddings)
        model.encoder.embeddings.position_ids = torch.arange(sequence_length).expand((1, -1))
        model.encoder.embeddings.token_type_ids = torch.zeros((1, sequence_length), dtype=torch.long)
        model.to(device)
        model.eval()

        return {
            "available": True,
            "model": model,
            "tokenizer": tokenizer,
            "device": device,
            "max_len": max_len,
            "threshold": threshold,
            "metrics": metrics,
            "model_dir": str(DEPLOYED_GATE_MODEL_DIR),
        }
    except Exception as exc:
        return {"available": False, "reason": repr(exc)}


def predict_deployed_no_complaint_gate(text: str) -> dict[str, object]:
    bundle = load_deployed_no_complaint_gate()
    if not bundle.get("available"):
        return {
            "available": False,
            "reason": str(bundle.get("reason", "The deployed v2 gate is not available.")),
            "is_complaint": None,
            "complaint_probability": None,
            "scores": pd.DataFrame(),
        }

    try:
        import torch

        tokenizer = bundle["tokenizer"]
        model = bundle["model"]
        device = bundle["device"]
        max_len = int(bundle["max_len"])
        threshold = float(bundle["threshold"])
        clean_text = " ".join(str(text or "").split())
        encoded = tokenizer(
            clean_text,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items() if key in {"input_ids", "attention_mask"}}
        with torch.no_grad():
            logit = model(**encoded)[0]
            probability = float(torch.sigmoid(logit).detach().cpu().item())
        is_complaint = probability >= threshold
        scores = pd.DataFrame(
            [
                {
                    "gate_output": "complaint",
                    "probability": round(probability, 4),
                    "threshold": round(threshold, 4),
                    "selected": bool(is_complaint),
                },
                {
                    "gate_output": "no_complaint",
                    "probability": round(1.0 - probability, 4),
                    "threshold": round(1.0 - threshold, 4),
                    "selected": not bool(is_complaint),
                },
            ]
        )
        return {
            "available": True,
            "is_complaint": bool(is_complaint),
            "complaint_probability": round(probability, 4),
            "threshold": round(threshold, 4),
            "scores": scores,
            "source": "v2 no-complaint gate",
            "review_hints": strong_multilingual_topic_hints(text),
            "model_dir": str(bundle["model_dir"]),
            "metrics": bundle.get("metrics", {}),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": repr(exc),
            "is_complaint": None,
            "complaint_probability": None,
            "scores": pd.DataFrame(),
        }


@st.cache_data
def load_thesis_database_status() -> dict[str, object]:
    status = {
        "database_available": database_exists(DB_TARGET),
        "tables": {},
        "model_summary": pd.DataFrame(),
        "model_inventory": pd.DataFrame(),
        "round6_model_summary": pd.DataFrame(),
        "round6_model_inventory": pd.DataFrame(),
        "round7_model_summary": pd.DataFrame(),
        "round7_model_inventory": pd.DataFrame(),
        "round8_model_summary": pd.DataFrame(),
        "round8_model_inventory": pd.DataFrame(),
        "round9_model_summary": pd.DataFrame(),
        "round9_model_inventory": pd.DataFrame(),
        "p2_evidence_status": pd.DataFrame(),
        "round9_user_study_likert_summary": pd.DataFrame(),
        "round9_user_study_task_score_summary": pd.DataFrame(),
        "round10_new_audit_like_per_label": pd.DataFrame(),
        "round10_new_audit_like_by_platform": pd.DataFrame(),
        "round10_new_audit_like_by_language": pd.DataFrame(),
        "v2_deployment_status": pd.DataFrame(),
        "round11_deployment_status": pd.DataFrame(),
        "human_feedback": pd.DataFrame(),
    }
    if not status["database_available"]:
        return status
    table_names = [
        "thesis_round5_final_gold_500",
        "thesis_round5_expansion_final_gold_1000",
        "thesis_round5_train_extension_safe",
        "thesis_round5_extended_train",
        "thesis_round5_extended_test",
        "thesis_round5_expanded1500_train",
        "thesis_round5_expanded1500_test",
        "thesis_round5_clean_test",
        "thesis_round5_model_summary",
        "thesis_round5_model_inventory",
        "thesis_round6_candidate_gold",
        "thesis_round6_targeted_eval_train",
        "thesis_round6_targeted_eval_val",
        "thesis_round6_targeted_eval_test",
        "thesis_round6_targeted_eval_audit",
        "thesis_round6_model_summary",
        "thesis_round6_model_inventory",
        "thesis_round7_final_gold_300",
        "thesis_round7_targeted_eval_train",
        "thesis_round7_targeted_eval_val",
        "thesis_round7_targeted_eval_test",
        "thesis_round7_targeted_eval_audit",
        "thesis_round7_model_summary",
        "thesis_round7_model_inventory",
        "thesis_round8_final_gold_250",
        "thesis_round8_targeted_eval_train",
        "thesis_round8_targeted_eval_val",
        "thesis_round8_targeted_eval_test",
        "thesis_round8_targeted_eval_audit",
        "thesis_round8_model_summary",
        "thesis_round8_model_inventory",
        "thesis_round9_final_gold_263",
        "thesis_round9_targeted_eval_train",
        "thesis_round9_targeted_eval_val",
        "thesis_round9_targeted_eval_test",
        "thesis_round9_targeted_eval_audit",
        "thesis_round9_model_summary",
        "thesis_round9_model_inventory",
        "thesis_round9_user_study_likert_summary",
        "thesis_round9_user_study_task_score_summary",
        "thesis_round9_user_study_role_summary",
        "thesis_round10_new_audit_like_gold",
        "thesis_round10_new_audit_like_predictions",
        "thesis_round10_new_audit_like_per_label",
        "thesis_round10_new_audit_like_by_platform",
        "thesis_round10_new_audit_like_by_language",
        "thesis_p2_evidence_status",
        "thesis_v2_deployment_status",
        "thesis_round11_deployment_status",
        "human_feedback",
    ]
    for table_name in table_names:
        try:
            count_df = query_table(DB_TARGET, f"SELECT COUNT(*) AS row_count FROM {table_name}")
            status["tables"][table_name] = int(count_df["row_count"].iloc[0])
        except Exception:
            status["tables"][table_name] = None
    try:
        status["model_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round5_model_summary")
    except Exception:
        status["model_summary"] = pd.DataFrame()
    try:
        status["model_inventory"] = query_table(DB_TARGET, "SELECT * FROM thesis_round5_model_inventory")
    except Exception:
        status["model_inventory"] = pd.DataFrame()
    try:
        status["round6_model_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round6_model_summary")
    except Exception:
        status["round6_model_summary"] = pd.DataFrame()
    try:
        status["round6_model_inventory"] = query_table(DB_TARGET, "SELECT * FROM thesis_round6_model_inventory")
    except Exception:
        status["round6_model_inventory"] = pd.DataFrame()
    try:
        status["round7_model_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round7_model_summary")
    except Exception:
        status["round7_model_summary"] = pd.DataFrame()
    try:
        status["round7_model_inventory"] = query_table(DB_TARGET, "SELECT * FROM thesis_round7_model_inventory")
    except Exception:
        status["round7_model_inventory"] = pd.DataFrame()
    try:
        status["round8_model_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round8_model_summary")
    except Exception:
        status["round8_model_summary"] = pd.DataFrame()
    try:
        status["round8_model_inventory"] = query_table(DB_TARGET, "SELECT * FROM thesis_round8_model_inventory")
    except Exception:
        status["round8_model_inventory"] = pd.DataFrame()
    try:
        status["round9_model_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round9_model_summary")
    except Exception:
        status["round9_model_summary"] = pd.DataFrame()
    try:
        status["round9_model_inventory"] = query_table(DB_TARGET, "SELECT * FROM thesis_round9_model_inventory")
    except Exception:
        status["round9_model_inventory"] = pd.DataFrame()
    try:
        status["p2_evidence_status"] = query_table(DB_TARGET, "SELECT * FROM thesis_p2_evidence_status")
    except Exception:
        status["p2_evidence_status"] = pd.DataFrame()
    try:
        status["round9_user_study_likert_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round9_user_study_likert_summary")
    except Exception:
        status["round9_user_study_likert_summary"] = pd.DataFrame()
    try:
        status["round9_user_study_task_score_summary"] = query_table(DB_TARGET, "SELECT * FROM thesis_round9_user_study_task_score_summary")
    except Exception:
        status["round9_user_study_task_score_summary"] = pd.DataFrame()
    try:
        status["round10_new_audit_like_per_label"] = query_table(DB_TARGET, "SELECT * FROM thesis_round10_new_audit_like_per_label")
    except Exception:
        status["round10_new_audit_like_per_label"] = pd.DataFrame()
    try:
        status["round10_new_audit_like_by_platform"] = query_table(DB_TARGET, "SELECT * FROM thesis_round10_new_audit_like_by_platform")
    except Exception:
        status["round10_new_audit_like_by_platform"] = pd.DataFrame()
    try:
        status["round10_new_audit_like_by_language"] = query_table(DB_TARGET, "SELECT * FROM thesis_round10_new_audit_like_by_language")
    except Exception:
        status["round10_new_audit_like_by_language"] = pd.DataFrame()
    try:
        status["v2_deployment_status"] = query_table(DB_TARGET, "SELECT * FROM thesis_v2_deployment_status")
    except Exception:
        status["v2_deployment_status"] = pd.DataFrame()
    try:
        status["round11_deployment_status"] = query_table(DB_TARGET, "SELECT * FROM thesis_round11_deployment_status")
    except Exception:
        status["round11_deployment_status"] = pd.DataFrame()
    try:
        ensure_human_feedback_table(DB_TARGET)
        status["human_feedback"] = fetch_recent_human_feedback(DB_TARGET, limit=20)
    except Exception:
        status["human_feedback"] = pd.DataFrame()
    return status


@st.cache_data
def load_v2_deployment_file_status() -> dict[str, object]:
    status = {
        "gate_available": (DEPLOYED_GATE_MODEL_DIR / "metrics.json").exists(),
        "topic_available": (DEPLOYED_TOPIC_MODEL_DIR / "metrics.json").exists(),
        "gate_metrics": {},
        "topic_metrics": {},
        "gate_model_dir": str(DEPLOYED_GATE_MODEL_DIR),
        "topic_model_dir": str(DEPLOYED_TOPIC_MODEL_DIR),
        "archived_round9_model_dir": str(ARCHIVED_ROUND9_MODEL_DIR),
    }
    try:
        import json

        if status["gate_available"]:
            status["gate_metrics"] = json.loads((DEPLOYED_GATE_MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        if status["topic_available"]:
            status["topic_metrics"] = json.loads((DEPLOYED_TOPIC_MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    except Exception as exc:
        status["load_warning"] = repr(exc)
    return status


def display_topic_name(label: str) -> str:
    return str(label).replace("_", " ").title()


def prepare_topic_explanation_table(score_df: pd.DataFrame) -> pd.DataFrame:
    if score_df.empty:
        return score_df
    output = score_df.copy()
    if "complaint_topic" in output.columns:
        output["topic_meaning"] = output["complaint_topic"].map(TOPIC_EXPLANATIONS).fillna("")
        output["caution"] = output["complaint_topic"].map(TOPIC_CAUTION).fillna("")
    if {"probability", "threshold"}.issubset(output.columns):
        output["margin_vs_threshold"] = (pd.to_numeric(output["probability"], errors="coerce") - pd.to_numeric(output["threshold"], errors="coerce")).round(4)
    return output


def _matched_terms(text: str, terms: list[str]) -> list[str]:
    lowered = str(text or "").lower()
    return [term for term in terms if term.lower() in lowered]


def strong_multilingual_topic_hints(text: str) -> list[str]:
    lowered = str(text or "").lower()
    hints = []
    for label, terms in MULTILINGUAL_TOPIC_CUES.items():
        if any(term.lower() in lowered for term in terms):
            hints.append(label)
    return hints


def looks_positive_without_complaint(text: str) -> bool:
    lowered = str(text or "").lower()
    positive_hits = sum(1 for cue in POSITIVE_REVIEW_CUES if cue.lower() in lowered)
    negative_hits = sum(1 for cue in NEGATIVE_REVIEW_CUES if cue.lower() in lowered)
    return positive_hits >= 2 and negative_hits == 0


def detect_positive_mention_warning(text: str, label: str) -> str:
    lowered = str(text or "").lower()
    positive_hits = _matched_terms(lowered, POSITIVE_TOPIC_MENTION_PATTERNS.get(label, []))
    if not positive_hits:
        return ""
    if label == "location_access" and _matched_terms(lowered, NEGATIVE_ACCESS_TERMS):
        return ""
    if label == "cleanliness" and _matched_terms(lowered, NEGATIVE_CLEANLINESS_TERMS):
        return ""
    return (
        "Possible positive mention. The text contains "
        + ", ".join(positive_hits[:3])
        + ". Check whether this is praise rather than a complaint."
    )


def topic_confidence_summary(topic_result: dict[str, object]) -> dict[str, object]:
    score_df = topic_result.get("scores")
    if not isinstance(score_df, pd.DataFrame) or score_df.empty:
        return {
            "top_probability": None,
            "minimum_margin": None,
            "selected_count": len(topic_result.get("labels") or []),
        }
    selected = score_df[score_df.get("selected", False).astype(bool)].copy() if "selected" in score_df.columns else pd.DataFrame()
    if selected.empty:
        return {
            "top_probability": None,
            "minimum_margin": None,
            "selected_count": 0,
        }
    selected["margin"] = pd.to_numeric(selected["probability"], errors="coerce") - pd.to_numeric(selected["threshold"], errors="coerce")
    return {
        "top_probability": round(float(pd.to_numeric(selected["probability"], errors="coerce").max()), 4),
        "minimum_margin": round(float(selected["margin"].min()), 4),
        "selected_count": int(len(selected)),
    }


def build_human_review_support_table(text: str, topic_result: dict[str, object]) -> pd.DataFrame:
    score_df = topic_result.get("scores")
    if not isinstance(score_df, pd.DataFrame) or score_df.empty:
        return pd.DataFrame()
    rows = []
    for _, row in score_df.iterrows():
        label = str(row.get("complaint_topic", ""))
        selected = bool(row.get("selected", False))
        if not selected and float(row.get("probability", 0.0) or 0.0) < float(row.get("threshold", 1.0) or 1.0):
            continue
        evidence_terms = _matched_terms(text, TOPIC_EVIDENCE_TERMS.get(label, []))
        warning = detect_positive_mention_warning(text, label) if selected else ""
        if selected:
            if warning:
                guidance = "Do not accept automatically. Check whether the term is positive, neutral, or a real complaint."
            elif label in TOPIC_CAUTION:
                guidance = TOPIC_CAUTION[label]
            else:
                guidance = "Accept if the evidence terms describe a real negative issue in the review."
        else:
            guidance = "Below threshold. Add only if the review clearly contains this issue."
        rows.append(
            {
                "topic": display_topic_name(label),
                "selected": selected,
                "probability": row.get("probability"),
                "threshold": row.get("threshold"),
                "evidence_terms_found": ", ".join(evidence_terms) if evidence_terms else "None",
                "positive_mention_warning": warning,
                "human_review_guidance": guidance,
            }
        )
    return pd.DataFrame(rows)


def summarize_prediction_reliability(topic_result: dict[str, object], complaint_score: object, sentiment_label: object) -> tuple[str, str]:
    score_df = topic_result.get("scores")
    if not isinstance(score_df, pd.DataFrame) or score_df.empty:
        return "Unavailable", "Topic score table is not available."
    selected = score_df[score_df.get("selected", False).astype(bool)].copy() if "selected" in score_df.columns else pd.DataFrame()
    if selected.empty:
        return "Low", "No topic clearly passed its threshold, so the system used the highest probability fallback."
    selected["margin"] = pd.to_numeric(selected["probability"], errors="coerce") - pd.to_numeric(selected["threshold"], errors="coerce")
    min_margin = float(selected["margin"].min())
    max_prob = float(pd.to_numeric(selected["probability"], errors="coerce").max())
    labels = set(str(label) for label in topic_result.get("labels", []))
    complaint = safe_float(complaint_score)
    sentiment = str(sentiment_label).lower()

    if sentiment == "pos" and complaint < 0.35 and labels.issubset({"other"}):
        return "Review manually", "The review looks positive or weakly complaint-like. Check whether it is actually no complaint before using the topic output."
    if min_margin < 0.05:
        return "Borderline", "At least one selected topic is close to its threshold. Treat this as a suggested label, not a final decision."
    if labels.intersection({"other", "location_access"}):
        return "Needs checking", "`other` and `location_access` are known difficult labels. Use the score table and text evidence before acting."
    if max_prob >= 0.80 and min_margin >= 0.10:
        return "High", "The selected topics are clearly above their thresholds."
    return "Moderate", "The prediction is usable, but a human should still check the topic set for high-stakes decisions."


def format_refresh_time(metadata: dict) -> str:
    return str(metadata.get("latest_refresh_time") or metadata.get("generated_at") or "Unavailable")


def filter_actionable_themes(df: pd.DataFrame, theme_col: str = "broad_theme") -> pd.DataFrame:
    if df.empty or theme_col not in df.columns:
        return df.copy()
    output = df.copy()
    theme_series = output[theme_col].fillna("").astype(str).str.strip()
    normalized = theme_series.str.lower()
    mask = theme_series.ne("") & (~normalized.isin(NORMALIZED_NON_ACTIONABLE_THEMES))
    return output.loc[mask].reset_index(drop=True)


def query_value(name: str, default: str | None = None) -> str | None:
    try:
        value = st.query_params.get(name, default)
    except Exception:
        return default
    if isinstance(value, list):
        value = value[0] if value else default
    if value in (None, ""):
        return default
    return str(value)


def query_flag(name: str, default: bool = False) -> bool:
    value = str(query_value(name, "") or "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}


def option_index(options: list[str], desired: str | None, fallback: int = 0) -> int:
    if desired is None:
        return fallback
    try:
        return options.index(desired)
    except ValueError:
        return fallback


def query_date(name: str, default):
    value = query_value(name)
    if not value:
        return default
    try:
        return pd.Timestamp(value).date()
    except Exception:
        return default


def active_window_label(preset: str, start_date, end_date, reviews_df: pd.DataFrame) -> str:
    if preset == "custom" and start_date and end_date:
        return f"Custom: {start_date} to {end_date}"
    if preset == "all":
        if not reviews_df.empty and reviews_df["date"].notna().any():
            min_date = reviews_df["date"].min().date()
            max_date = reviews_df["date"].max().date()
            return f"All history: {min_date} to {max_date}"
        return "All history"
    labels = {
        "30d": "Last 30 days",
        "90d": "Last 90 days",
        "1y": "Last 1 year",
        "5y": "Last 5 years",
    }
    return labels.get(preset, preset)


def summarize_trend_cards(theme_summary: pd.DataFrame) -> pd.DataFrame:
    if theme_summary.empty or "trend_label" not in theme_summary.columns:
        return pd.DataFrame()
    order = [
        "Strongly Rising",
        "Rising",
        "Moderately Rising",
        "Moderately Declining",
        "Strongly Declining",
    ]
    rows = []
    for label in order:
        subset = theme_summary[theme_summary["trend_label"].astype(str) == label].copy()
        if subset.empty:
            continue
        rows.append(
            {
                "trend_label": label,
                "theme_count": int(len(subset)),
                "top_themes": ", ".join(subset["broad_theme"].astype(str).head(3).tolist()),
            }
        )
    return pd.DataFrame(rows)


def summarize_platform_availability(df: pd.DataFrame) -> str:
    if df.empty or "platform" not in df.columns:
        return "No place-based platforms are available in the current scope."
    counts = (
        df["platform"].astype(str).value_counts().sort_index()
    )
    parts = [f"{platform} ({count})" for platform, count in counts.items()]
    return "Available place-based platforms in current scope: " + ", ".join(parts)


def resolve_operational_watch_days(preset: str, start_date, end_date, default_days: int = 90) -> int:
    preset_days = {
        "30d": 30,
        "90d": 90,
    }
    if preset in preset_days:
        return preset_days[preset]
    if preset == "custom" and start_date and end_date:
        span_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 1
        return max(1, min(default_days, span_days))
    return default_days


def summarize_theme_in_scope(df: pd.DataFrame, selected_theme: str) -> dict[str, int | float | None]:
    if df.empty or "broad_theme" not in df.columns:
        return {
            "theme_count": 0,
            "complaint_count": 0,
            "unresolved_count": 0,
            "avg_rating": None,
        }

    theme_subset = df[df["broad_theme"].fillna("").astype(str).str.strip() == str(selected_theme).strip()].copy()
    complaint_count = int(
        theme_subset["complaint_state"].astype(str).isin(["complaint", "unresolved_or_escalated"]).sum()
    ) if "complaint_state" in theme_subset.columns else 0
    unresolved_count = int(
        theme_subset["complaint_state"].astype(str).eq("unresolved_or_escalated").sum()
    ) if "complaint_state" in theme_subset.columns else 0
    avg_rating = round(pd.to_numeric(theme_subset["rating"], errors="coerce").mean(), 3) if "rating" in theme_subset.columns and len(theme_subset) else None

    return {
        "theme_count": int(len(theme_subset)),
        "complaint_count": complaint_count,
        "unresolved_count": unresolved_count,
        "avg_rating": avg_rating,
    }


assets = load_upgrade_assets()
reviews = assets["enriched_reviews"].copy()
monthly_theme_counts = assets["monthly_theme_counts"].copy()
if not monthly_theme_counts.empty:
    for bucket in NON_ACTIONABLE_THEMES:
        if bucket in monthly_theme_counts.columns:
            monthly_theme_counts = monthly_theme_counts.drop(columns=[bucket])
    drop_columns = [column for column in monthly_theme_counts.columns if str(column).strip().lower() in NORMALIZED_NON_ACTIONABLE_THEMES]
    if drop_columns:
        monthly_theme_counts = monthly_theme_counts.drop(columns=drop_columns)
place_summary = assets["place_summary"].copy()
static_recent_theme_summary = assets["recent_theme_summary"].copy()
static_governance_theme_summary = assets["governance_theme_summary"].copy()

st.title("Malaysian Tourism Review Intelligence System")
st.caption(
    "Current thesis demo: database-backed sentiment, complaint state, governance support, "
    "and the final tested complete v2 gate + v2 topic pipeline. "
    "The main controlled claim is the v2 five-seed comparison."
)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Page", PAGE_OPTIONS, index=option_index(PAGE_OPTIONS, query_value("page"), fallback=0))

thesis_db_status = {}
v2_deployment_status = {}
if page == "Home / Research Overview":
    thesis_db_status = load_thesis_database_status()
    v2_deployment_status = load_v2_deployment_file_status()

st.sidebar.subheader("Global Time Filter")
time_mode = st.sidebar.radio("Time mode", TIME_MODE_OPTIONS, index=option_index(TIME_MODE_OPTIONS, query_value("time_mode", "Use preset"), fallback=0))
preset_options = [option for option in UPGRADE_TIME_FILTER_OPTIONS if option != "custom"]
time_preset = (
    st.sidebar.selectbox("Preset", preset_options, index=option_index(preset_options, query_value("preset", "90d"), fallback=1))
    if time_mode == "Use preset"
    else "custom"
)
date_min = reviews["date"].min().date() if not reviews.empty and reviews["date"].notna().any() else None
date_max = reviews["date"].max().date() if not reviews.empty and reviews["date"].notna().any() else None
custom_start = st.sidebar.date_input("Custom start", query_date("start_date", date_min)) if time_preset == "custom" and date_min else None
custom_end = st.sidebar.date_input("Custom end", query_date("end_date", date_max)) if time_preset == "custom" and date_max else None

filtered_reviews = apply_time_window(
    reviews,
    preset=time_preset,
    start_date=str(custom_start) if custom_start else None,
    end_date=str(custom_end) if custom_end else None,
)
watch_window_days = resolve_operational_watch_days(time_preset, custom_start, custom_end)
watch_window_label = f"Rolling {watch_window_days}d operational watch"
recent_theme_summary = filter_actionable_themes(compute_recent_theme_summary(filtered_reviews, recent_days=watch_window_days))
governance_signals = attach_governance_signals(filtered_reviews, recent_theme_summary)
governance_theme_summary = filter_actionable_themes(
    summarize_governance_by_theme(filtered_reviews, governance_signals, recent_theme_summary)
)
monthly_theme_counts = compute_monthly_theme_counts(filtered_reviews)
platform_risk_watch = compute_platform_risk_watch(filtered_reviews)
escalation_watch = compute_recent_escalation_watch(filtered_reviews, recent_days=watch_window_days)
trend_cards = summarize_trend_cards(recent_theme_summary)

refresh_time = format_refresh_time(assets["metadata"])
active_scope_label = active_window_label(time_preset, custom_start, custom_end, reviews)

if page == "Home / Research Overview":
    st.markdown(
        """
        <div class="thesis-hero">
            <div class="eyebrow">Final tested P2 prototype</div>
            <div class="headline">Controlled evidence first. Real-world limits shown alongside it.</div>
            <div class="summary">
                MY-TourXLM-R-ML v2 is the final research model. The deployed application uses the complete
                v2 no-complaint gate and v2 multi-label topic pipeline for English, Chinese, Malay, and
                code-mixed Malaysian tourism reviews.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Final v2 Controlled Model Claim")
    r1, r2, r3, r4, r5 = st.columns([1.0, 1.0, 1.7, 0.62, 0.72])
    r1.metric(
        "MY v2 Macro-F1",
        f"{V2_CONTROLLED_EVIDENCE['my_tourxlm_r_macro_f1']:.4f}",
        delta=f"{V2_CONTROLLED_EVIDENCE['delta']:+.4f}",
    )
    r2.metric("XLM-R-ML Macro-F1", f"{V2_CONTROLLED_EVIDENCE['xlmr_macro_f1']:.4f}")
    r3.metric(
        "95% Bootstrap CI",
        f"[{V2_CONTROLLED_EVIDENCE['ci_low']:.4f}, {V2_CONTROLLED_EVIDENCE['ci_high']:.4f}]",
    )
    r4.metric("Seed Wins", V2_CONTROLLED_EVIDENCE["seed_wins"])
    r5.metric("Checks", V2_CONTROLLED_EVIDENCE["integration_checks"])
    st.caption(
        "Matched five-seed comparison on the grouped zero-overlap v2 controlled split. The confidence interval "
        "excludes zero, so the improvement is statistically significant under the conditional paired bootstrap."
    )
    st.markdown(
        """
        <div class="boundary-note">
            <strong>Evidence boundary:</strong> external transfer remains uneven. Path B and native Malay architecture
            point estimates favour the baseline, with confidence intervals crossing zero. Round 10 macro-F1 regresses
            while micro-F1 and subset accuracy improve. The system therefore does not claim universal superiority.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Operational Review Scope")
    st.caption(f"Active scope: {active_scope_label}")
    c1, c2, c3, c4 = st.columns(4)
    total_reviews = len(filtered_reviews)
    complaints = int(filtered_reviews["complaint_state"].isin(["complaint", "unresolved_or_escalated"]).sum()) if not filtered_reviews.empty else 0
    unresolved = int(filtered_reviews["complaint_state"].eq("unresolved_or_escalated").sum()) if not filtered_reviews.empty else 0
    owner_reply_coverage = round(filtered_reviews["owner_reply_present"].fillna(False).astype(bool).mean() * 100, 2) if "owner_reply_present" in filtered_reviews.columns and len(filtered_reviews) else 0.0
    c1.metric("Reviews in Scope", total_reviews)
    c2.metric("Complaint Reviews", complaints)
    c3.metric("Unresolved / Escalated", unresolved)
    c4.metric("Owner Reply Coverage", f"{owner_reply_coverage}%")

    st.info(f"Latest refresh time: {refresh_time}")
    st.info("Research boundary note: temporal findings describe dataset-level intelligence under the selected scope, not direct industry-wide causality.")

    status_tables = thesis_db_status.get("tables", {})
    st.subheader("Complete v2 Deployment Pipeline Status")
    st.caption(
        "The deployed prototype uses the complete v2 no-complaint gate and v2 multi-label topic model. "
        "This is the same v2 model generation evaluated in the final controlled comparison."
    )
    st.caption(
        "Operational gate and topic decisions use the saved v2 checkpoint thresholds. Lexical cues are shown "
        "only as human-review evidence and never override the model output."
    )
    v2_topic_metrics = v2_deployment_status.get("topic_metrics", {})
    v2_gate_metrics = v2_deployment_status.get("gate_metrics", {})
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Gate Model", "available" if v2_deployment_status.get("gate_available") else "missing")
    d2.metric("Topic Model", "available" if v2_deployment_status.get("topic_available") else "missing")
    d3.metric("Deployed Seed-42 Macro-F1", f"{safe_float(v2_topic_metrics.get('test', {}).get('macro_f1')):.4f}")
    d4.metric("Deployed Gate F1", f"{safe_float(v2_gate_metrics.get('test', {}).get('f1')):.4f}")
    st.caption(
        "The 0.7122 headline above is the matched five-seed mean used for the thesis claim. "
        "The deployed seed-42 topic checkpoint records 0.7155 on the same controlled test."
    )
    with st.expander("v2 deployment file and database evidence"):
        st.write(f"Gate model path: `{v2_deployment_status.get('gate_model_dir')}`")
        st.write(f"Topic model path: `{v2_deployment_status.get('topic_model_dir')}`")
        st.write(f"Archived Round 9 path: `{v2_deployment_status.get('archived_round9_model_dir')}`")
        v2_db_status = thesis_db_status.get("v2_deployment_status", pd.DataFrame())
        topic_hash = ""
        gate_hash = ""
        if isinstance(v2_db_status, pd.DataFrame) and not v2_db_status.empty:
            st.markdown("**Database status record**")
            st.dataframe(v2_db_status, width="stretch")
            if {"key", "value"}.issubset(v2_db_status.columns):
                v2_db_values = dict(zip(v2_db_status["key"].astype(str), v2_db_status["value"].astype(str)))
                topic_hash = v2_db_values.get("deployed_topic_model_sha256", "")
                gate_hash = v2_db_values.get("deployed_gate_model_sha256", "")
        if (not topic_hash or not gate_hash) and MODEL_MANIFEST_PATH.exists():
            try:
                manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
                hashes = {item.get("name"): item.get("weight_sha256", "") for item in manifest.get("models", [])}
                topic_hash = topic_hash or hashes.get("v2 topic classifier", "")
                gate_hash = gate_hash or hashes.get("v2 complaint gate", "")
            except (OSError, ValueError, TypeError):
                pass
        if topic_hash and gate_hash:
            st.markdown("**Deployed weight fingerprints**")
            st.code(f"Topic SHA-256: {topic_hash}\nGate SHA-256:  {gate_hash}")
        if v2_topic_metrics:
            st.markdown("**v2 topic model seed-42 operational metrics**")
            st.json(
                {
                    "test_macro_f1": v2_topic_metrics.get("test", {}).get("macro_f1"),
                    "test_subset_accuracy": v2_topic_metrics.get("test", {}).get("subset_accuracy"),
                    "test_hamming_loss": v2_topic_metrics.get("test", {}).get("hamming_loss"),
                    "path_b_complaint_macro_f1": v2_topic_metrics.get("natural_audit", {}).get("macro_f1"),
                }
            )
        if v2_gate_metrics:
            st.markdown("**v2 no-complaint gate seed-42 operational metrics**")
            st.json(
                {
                    "test_f1": v2_gate_metrics.get("test", {}).get("f1"),
                    "test_precision": v2_gate_metrics.get("test", {}).get("precision"),
                    "test_recall": v2_gate_metrics.get("test", {}).get("recall"),
                    "path_b_f1": v2_gate_metrics.get("natural_audit", {}).get("f1"),
                }
            )

    st.subheader("P2 Evidence Package")
    p2_status = thesis_db_status.get("p2_evidence_status", pd.DataFrame())
    evidence = {}
    if isinstance(p2_status, pd.DataFrame) and not p2_status.empty and {"key", "value"}.issubset(p2_status.columns):
        evidence = dict(zip(p2_status["key"].astype(str), p2_status["value"].astype(str)))
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("User Study Records", evidence.get("round9_user_study_questionnaire_records", status_tables.get("thesis_round9_user_study_likert_summary") or 0))
    e2.metric("Task Judgements", evidence.get("round9_user_study_task_judgements", status_tables.get("thesis_round9_user_study_task_score_summary") or 0))
    e3.metric("Round 10 Rows", evidence.get("round10_external_rows", status_tables.get("thesis_round10_new_audit_like_gold") or 0))
    e4.metric("Round 10 Macro-F1", evidence.get("round10_external_macro_f1", "n/a"))
    st.caption(
        "The v2 five-seed comparison is the main statistical claim and the complete v2 pipeline is deployed. "
        "Round 9 and Round 11 remain historical development evidence. Round 10 stays frozen and was not used "
        "for training, validation, threshold tuning, or label repair."
    )
    with st.expander("User study and Round 10 diagnostics"):
        user_likert = thesis_db_status.get("round9_user_study_likert_summary", pd.DataFrame())
        user_task_scores = thesis_db_status.get("round9_user_study_task_score_summary", pd.DataFrame())
        round10_labels = thesis_db_status.get("round10_new_audit_like_per_label", pd.DataFrame())
        round10_platform = thesis_db_status.get("round10_new_audit_like_by_platform", pd.DataFrame())
        round10_language = thesis_db_status.get("round10_new_audit_like_by_language", pd.DataFrame())
        if isinstance(user_likert, pd.DataFrame) and not user_likert.empty:
            st.markdown("**Round 9 user study Likert summary**")
            st.dataframe(user_likert, width="stretch")
        if isinstance(user_task_scores, pd.DataFrame) and not user_task_scores.empty:
            st.markdown("**Round 9 task-level user study scores**")
            st.dataframe(user_task_scores, width="stretch")
        if isinstance(round10_labels, pd.DataFrame) and not round10_labels.empty:
            st.markdown("**Round 10 external audit-like per-label diagnostics**")
            st.dataframe(round10_labels, width="stretch")
        if isinstance(round10_platform, pd.DataFrame) and not round10_platform.empty:
            st.markdown("**Round 10 platform breakdown**")
            st.dataframe(round10_platform, width="stretch")
        if isinstance(round10_language, pd.DataFrame) and not round10_language.empty:
            st.markdown("**Round 10 language breakdown**")
            st.dataframe(round10_language, width="stretch")

    if not trend_cards.empty:
        st.subheader("Trend Shift Cards")
        cols = st.columns(min(3, len(trend_cards)))
        for idx, row in trend_cards.iterrows():
            col = cols[idx % len(cols)]
            col.metric(row["trend_label"], row["theme_count"])
            col.caption(row["top_themes"])

    col1, col2 = st.columns(2)
    with col1:
        if not recent_theme_summary.empty:
            st.subheader("Rising Theme Watch")
            st.caption(watch_window_label)
            rising = recent_theme_summary[recent_theme_summary["trend_status"].astype(str).isin(["Rising", "Stable"])].copy()
            st.dataframe(rising, width="stretch")
        else:
            st.info("Recent theme summary is not available.")

    with col2:
        if not platform_risk_watch.empty:
            st.subheader("Platform Risk Watch")
            st.dataframe(platform_risk_watch, width="stretch")
        else:
            st.info("Platform risk watch is not available.")

    if not monthly_theme_counts.empty and "year_month" in monthly_theme_counts.columns:
        st.subheader("Theme Evolution")
        monthly_long = monthly_theme_counts.melt(id_vars="year_month", var_name="broad_theme", value_name="count")
        fig = px.line(monthly_long, x="year_month", y="count", color="broad_theme", markers=True)
        st.plotly_chart(fig, width="stretch")

    with st.expander("Hidden buckets / diagnostics"):
        if not filtered_reviews.empty and "broad_theme" in filtered_reviews.columns:
            hidden = (
                filtered_reviews[
                    filtered_reviews["broad_theme"].fillna("").astype(str).str.strip().str.lower().isin(NORMALIZED_NON_ACTIONABLE_THEMES)
                ]
                .groupby("broad_theme")
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
            )
            st.dataframe(hidden, width="stretch")
        else:
            st.write("No hidden buckets detected.")

elif page == "Place Intelligence":
    st.header("Place Intelligence")
    st.caption(f"Active scope: {active_scope_label}")
    st.caption("Place-level intelligence currently supports place-based sources with usable location metadata: Tripadvisor and Google Reviews. Platforms without reliable place metadata are hidden here by design.")
    if filtered_reviews.empty:
        st.warning("No reviews are available under the selected time filter.")
        st.stop()

    place_base = filtered_reviews.copy()
    if "platform" in place_base.columns:
        place_base = place_base[place_base["platform"].astype(str).isin(PLACE_INTELLIGENCE_SUPPORTED_PLATFORMS)].copy()
    if "item_name" in place_base.columns:
        place_base = place_base[place_base["item_name"].notna() & (place_base["item_name"].astype(str).str.strip() != "")]
    if "location" in place_base.columns:
        place_base = place_base[place_base["location"].notna() & (place_base["location"].astype(str).str.strip() != "")]
    if place_base.empty:
        st.warning("No place-based reviews are available for the selected time window.")
        st.stop()
    st.caption(summarize_platform_availability(place_base))

    platform_options = ["All"] + sorted(place_base["platform"].dropna().astype(str).unique().tolist()) if "platform" in place_base.columns else ["All"]
    location_options = ["All"] + sorted(filtered_reviews["location"].dropna().astype(str).unique().tolist()) if "location" in filtered_reviews.columns else ["All"]
    location_options = ["All"] + sorted(place_base["location"].dropna().astype(str).unique().tolist()) if "location" in place_base.columns else ["All"]
    place_options = ["All"] + sorted(place_base["item_name"].dropna().astype(str).unique().tolist()) if "item_name" in place_base.columns else ["All"]

    f1, f2, f3 = st.columns(3)
    selected_platform = f1.selectbox("Platform", platform_options, index=option_index(platform_options, query_value("platform", "All"), fallback=0))
    selected_location = f2.selectbox("Location", location_options, index=option_index(location_options, query_value("location", "All"), fallback=0))
    selected_place = f3.selectbox("Place", place_options, index=option_index(place_options, query_value("place", "All"), fallback=0))

    subset = place_base.copy()
    if selected_platform != "All":
        subset = subset[subset["platform"].astype(str) == selected_platform]
    if selected_location != "All":
        subset = subset[subset["location"].astype(str) == selected_location]
    if selected_place != "All":
        subset = subset[subset["item_name"].astype(str) == selected_place]
    if subset.empty:
        st.warning("No place reviews match the current filters.")
        st.stop()

    m1, m2, m3, m4, m5 = st.columns(5)
    total_reviews = len(subset)
    avg_rating = round(pd.to_numeric(subset["rating"], errors="coerce").mean(), 2) if total_reviews else 0
    complaint_ratio = round(subset["complaint_state"].isin(["complaint", "unresolved_or_escalated"]).mean() * 100, 2) if total_reviews else 0
    unresolved_ratio = round(subset["complaint_state"].eq("unresolved_or_escalated").mean() * 100, 2) if total_reviews else 0
    reply_coverage = round(subset["owner_reply_present"].fillna(False).astype(bool).mean() * 100, 2) if total_reviews else 0
    m1.metric("Reviews", total_reviews)
    m2.metric("Avg Rating", avg_rating)
    m3.metric("Complaint Ratio", f"{complaint_ratio}%")
    m4.metric("Unresolved Ratio", f"{unresolved_ratio}%")
    m5.metric("Reply Coverage", f"{reply_coverage}%")

    col1, col2 = st.columns(2)
    with col1:
        if "broad_theme" in subset.columns and subset["broad_theme"].notna().any():
            theme_counts = subset["broad_theme"].dropna().astype(str)
            theme_counts = theme_counts[~theme_counts.str.strip().str.lower().isin(NORMALIZED_NON_ACTIONABLE_THEMES)].value_counts().reset_index()
            theme_counts.columns = ["broad_theme", "count"]
            theme_counts = theme_counts.sort_values("count", ascending=True)
            fig = px.bar(
                theme_counts,
                x="count",
                y="broad_theme",
                color="broad_theme",
                orientation="h",
                title="Complaint Themes in the Selected Place Scope",
                color_discrete_sequence=["#0f766e", "#0891b2", "#d97706", "#164e63", "#65a30d", "#c2410c"],
            )
            fig.update_layout(showlegend=False, xaxis_title="Reviews", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No complaint-theme evidence in current scope.")

    with col2:
        if "date" in subset.columns and subset["date"].notna().any():
            month_counts = subset.dropna(subset=["date"]).copy()
            month_counts["year_month"] = month_counts["date"].dt.to_period("M").astype(str)
            monthly = month_counts.groupby("year_month").size().reset_index(name="count")
            fig = px.line(
                monthly,
                x="year_month",
                y="count",
                markers=True,
                title="Review Volume over Time",
                color_discrete_sequence=["#0f766e"],
            )
            fig.update_layout(xaxis_title=None, yaxis_title="Reviews")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No time trend available for current scope.")

    st.subheader("Recent Escalations")
    escalations = subset[subset["complaint_state"].astype(str) == "unresolved_or_escalated"].copy()
    show_cols = [col for col in ["date", "platform", "location", "item_name", "broad_theme", "primary_emotion", "text", "state_reason"] if col in escalations.columns]
    escalation_display = escalations.sort_values("date", ascending=False)[show_cols].head(50)
    st.dataframe(escalation_display, width="stretch", hide_index=True)
    st.download_button(
        "Download selected place escalations as CSV",
        data=escalation_display.to_csv(index=False).encode("utf-8-sig"),
        file_name="v2_place_escalations.csv",
        mime="text/csv",
        use_container_width=True,
    )

elif page == "Review Intelligence Lab":
    st.header("Review Intelligence Lab")
    st.caption(f"Active scope: {active_scope_label}")
    review_lab_mode = st.radio(
        "Inference mode",
        REVIEW_LAB_MODE_OPTIONS,
        horizontal=True,
        index=option_index(REVIEW_LAB_MODE_OPTIONS, query_value("lab_mode", REVIEW_LAB_MODE_OPTIONS[0]), fallback=0),
    )
    query_demo_text = query_value("demo_text", "") or ""
    if query_demo_text and query_demo_text != st.session_state.get("_loaded_query_demo_text"):
        st.session_state["review_lab_text"] = query_demo_text
        st.session_state["_loaded_query_demo_text"] = query_demo_text
    def load_selected_demo_example() -> None:
        selected = st.session_state.get("review_lab_example", "Custom review")
        st.session_state["review_lab_text"] = VERIFIED_DEMO_EXAMPLES.get(selected, "")

    selected_example = st.selectbox(
        "Verified multilingual example",
        list(VERIFIED_DEMO_EXAMPLES),
        key="review_lab_example",
        on_change=load_selected_demo_example,
        help="These examples are deterministic deployment regression cases, not an accuracy estimate.",
    )
    if selected_example != "Custom review":
        st.caption("The selected example is loaded automatically. You may edit it before running the analysis.")
    user_text = st.text_area(
        "Input a review",
        height=180,
        key="review_lab_text",
        placeholder="Example: Booking was confirmed but the hotel said no room. Support never replied and refund is still pending.",
    )

    has_review_text = bool(user_text.strip())
    should_run_analysis = st.button(
        "Run Analysis",
        type="primary",
        disabled=not has_review_text,
        help=None if has_review_text else "Choose a verified example or enter a review first.",
    ) or (query_flag("autorun", default=False) and has_review_text)
    if not has_review_text:
        st.caption("Choose a verified multilingual example above or enter a review to enable analysis.")
    if should_run_analysis:
        try:
            with st.spinner("Running the complete v2 gate and topic pipeline..."):
                hybrid_theme_name, hybrid_theme_df = infer_theme_for_text(user_text)
                sentiment_result = predict_sentiment_for_text(user_text)
                deployed_gate_result = predict_deployed_no_complaint_gate(user_text)
                deployed_topic_result = predict_deployed_multilabel_topics(user_text)
        except Exception as exc:
            st.error(f"Analysis could not be completed: {type(exc).__name__}: {exc}")
        else:
            complaint_result = classify_complaint_state(
                user_text,
                sentiment_label=str(sentiment_result["sentiment_label"]),
                broad_theme=hybrid_theme_name,
            )
            supervised_complaint_state = None
            supervised_complaint_df = pd.DataFrame()
            supervised_theme_name = None
            supervised_theme_df = pd.DataFrame()

            use_supervised_heads = review_lab_mode == "Supervised experimental theme heads"
            if use_supervised_heads:
                supervised_theme_name, supervised_theme_df = predict_supervised_theme(user_text)
                supervised_complaint_state, supervised_complaint_df = predict_supervised_complaint_state(user_text)

            theme_name = supervised_theme_name or hybrid_theme_name
            score_df = supervised_theme_df if use_supervised_heads and not supervised_theme_df.empty else hybrid_theme_df
            display_complaint_state = supervised_complaint_state or complaint_result["complaint_state"]
            state_reason = complaint_result["state_reason"]
            if use_supervised_heads:
                state_reason = (
                    f"Supervised complaint-state head predicted {display_complaint_state}. "
                    f"Hybrid fallback reasoning: {complaint_result['state_reason']}"
                )
            if deployed_gate_result.get("available"):
                display_complaint_state = "complaint" if deployed_gate_result.get("is_complaint") else "no_complaint"
                state_reason = (
                    "The v2 no-complaint gate predicted "
                    f"{display_complaint_state} with complaint probability "
                    f"{deployed_gate_result.get('complaint_probability')} "
                    f"and threshold {deployed_gate_result.get('threshold')}. "
                    f"Fallback complaint-state reasoning: {complaint_result['state_reason']}"
                )
            governance = recommend_for_record(
                {
                    "broad_theme": theme_name,
                    "complaint_state": display_complaint_state,
                    "primary_emotion": complaint_result["primary_emotion"],
                    "unresolved_score": complaint_result["unresolved_score"],
                    "escalation_score": complaint_result["escalation_score"],
                },
                trend_status="Rising" if theme_name and not recent_theme_summary.empty and theme_name in recent_theme_summary["broad_theme"].tolist() else None,
            )
            if deployed_gate_result.get("available") and not deployed_gate_result.get("is_complaint"):
                governance = {
                    "stakeholder": "Monitoring team",
                    "priority_level": "Low",
                    "priority_score": 1.0,
                    "recommended_action": "Store as non-complaint feedback. No immediate service recovery action is required unless a human reviewer disagrees.",
                    "reasoning_snippet": "The v2 gate selected no complaint",
                }

            predicted_labels_list = [
                label for label in (deployed_topic_result.get("labels") or []) if label in COMPLAINT_LABELS
            ]
            if deployed_gate_result.get("available") and deployed_gate_result.get("is_complaint") is False:
                predicted_labels_list = []
                deployed_topic_labels = "None (the v2 gate selected no complaint)"
            else:
                deployed_topic_labels = ", ".join(predicted_labels_list or ["Unavailable"])
            topic_scores = deployed_topic_result.get("scores")
            if not isinstance(topic_scores, pd.DataFrame):
                topic_scores = pd.DataFrame()
            reliability_label, reliability_note = summarize_prediction_reliability(
                deployed_topic_result,
                complaint_result.get("complaint_score"),
                sentiment_result.get("sentiment_label"),
            )
            confidence_summary = topic_confidence_summary(deployed_topic_result)
            gate_prediction = (
                "complaint"
                if deployed_gate_result.get("is_complaint") is True
                else "no_complaint"
                if deployed_gate_result.get("is_complaint") is False
                else "unavailable"
            )
            gate_probability = safe_float(deployed_gate_result.get("complaint_probability"))
            gate_threshold = safe_float(deployed_gate_result.get("threshold"), default=0.5)
            if gate_prediction == "no_complaint":
                confidence_summary["selected_count"] = 0

            analysis_payload = {
                "review_text": user_text.strip(),
                "model_pipeline": DEPLOYMENT_MODEL_LABEL,
                "sentiment": {
                    "label": sentiment_result.get("sentiment_label"),
                    "negative_probability": sentiment_result.get("neg_prob"),
                    "neutral_probability": sentiment_result.get("neu_prob"),
                    "positive_probability": sentiment_result.get("pos_prob"),
                },
                "complaint_gate": {
                    "decision": gate_prediction,
                    "complaint_probability": deployed_gate_result.get("complaint_probability"),
                    "threshold": deployed_gate_result.get("threshold"),
                },
                "multi_label_topics": predicted_labels_list,
                "topic_scores": topic_scores_for_feedback(topic_scores),
                "broad_theme": theme_name,
                "primary_emotion": complaint_result.get("primary_emotion"),
                "reliability": reliability_label,
                "governance": governance,
            }
            export_row = pd.DataFrame(
                [
                    {
                        "review_text": user_text.strip(),
                        "sentiment": sentiment_result.get("sentiment_label"),
                        "gate_decision": gate_prediction,
                        "complaint_probability": deployed_gate_result.get("complaint_probability"),
                        "topics": ";".join(predicted_labels_list),
                        "broad_theme": theme_name or "",
                        "reliability": reliability_label,
                        "priority": governance.get("priority_level"),
                        "recommended_action": governance.get("recommended_action"),
                    }
                ]
            )

            prediction_tab, pipeline_tab, reasoning_tab, governance_tab, feedback_tab = st.tabs(
                [
                    "Prediction",
                    "Two-Stage Pipeline",
                    "Reasoning & Evidence",
                    "Governance Action",
                    "Human Review",
                ]
            )

            with prediction_tab:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Sentiment", str(sentiment_result["sentiment_label"]))
                c2.metric("v2 Gate", gate_prediction)
                c3.metric(
                    "Selected Topics",
                    f"{len(predicted_labels_list)} selected" if deployed_topic_result.get("available") else "unavailable",
                )
                c4.metric("Primary Emotion", complaint_result["primary_emotion"])
                if not deployed_gate_result.get("available") or not deployed_topic_result.get("available"):
                    st.error(
                        "The complete v2 pipeline is not available. Any fallback evidence below must not be "
                        "treated as the deployed gate or topic-model output."
                    )
                st.caption(
                    "Sentiment uses the leakage-safe grouped XLM-R seed-42 checkpoint. Complaint topics use the "
                    "complete v2 gate and v2 topic pipeline."
                )
                st.markdown(f"**Selected topics:** {deployed_topic_labels}")
                if all(sentiment_result[key] is not None for key in ["neg_prob", "neu_prob", "pos_prob"]):
                    p1, p2, p3 = st.columns(3)
                    p1.metric("Negative Probability", sentiment_result["neg_prob"])
                    p2.metric("Neutral Probability", sentiment_result["neu_prob"])
                    p3.metric("Positive Probability", sentiment_result["pos_prob"])

                left, right = st.columns([1, 1.35])
                with left:
                    st.markdown("**Broad theme**")
                    if theme_name:
                        st.warning(theme_name)
                    else:
                        st.info("No strong broad theme was inferred.")
                    st.caption(
                        "Supervised experimental routing with hybrid fallback."
                        if use_supervised_heads
                        else "Rule-based candidate recall with semantic reranking."
                    )
                with right:
                    theme_columns = [column for column in ["broad_theme", "supervised_score", "probability"] if column in score_df.columns]
                    if not theme_columns:
                        theme_columns = [
                            column
                            for column in ["broad_theme", "hybrid_score", "rule_score", "semantic_score", "clause_hit_ratio", "evidence_terms"]
                            if column in score_df.columns
                        ]
                    st.dataframe(
                        (score_df[theme_columns] if theme_columns else score_df).head(8),
                        width="stretch",
                        hide_index=True,
                    )

                clause_breakdown = sentiment_result.get("clause_breakdown")
                if isinstance(clause_breakdown, pd.DataFrame) and not clause_breakdown.empty:
                    with st.expander("Clause-level sentiment details"):
                        st.dataframe(clause_breakdown, width="stretch", hide_index=True)
                if use_supervised_heads and not hybrid_theme_df.empty:
                    with st.expander("Hybrid fallback theme evidence"):
                        hybrid_columns = [
                            column
                            for column in ["broad_theme", "hybrid_score", "rule_score", "semantic_score", "clause_hit_ratio", "evidence_terms", "matched_clauses"]
                            if column in hybrid_theme_df.columns
                        ]
                        st.dataframe(hybrid_theme_df[hybrid_columns] if hybrid_columns else hybrid_theme_df, width="stretch", hide_index=True)
                if use_supervised_heads and not supervised_complaint_df.empty:
                    with st.expander("Experimental complaint-state head"):
                        st.dataframe(supervised_complaint_df, width="stretch", hide_index=True)

            with pipeline_tab:
                st.subheader("Complete v2 Two-Stage Complaint Pipeline")
                input_col, arrow_one, gate_col, arrow_two, topic_col = st.columns([1.25, 0.18, 1.15, 0.18, 1.65])
                with input_col:
                    with st.container(border=True):
                        st.markdown("**1. Review input**")
                        preview = user_text.strip()
                        st.write(preview if len(preview) <= 320 else preview[:317] + "...")
                        st.caption(f"{len(user_text.strip())} characters")
                with arrow_one:
                    st.markdown('<div class="flow-arrow">→</div>', unsafe_allow_html=True)
                with gate_col:
                    with st.container(border=True):
                        st.markdown("**2. v2 complaint gate**")
                        if deployed_gate_result.get("available"):
                            st.metric("Decision", gate_prediction.replace("_", " "))
                            st.progress(max(0.0, min(1.0, gate_probability)))
                            st.caption(f"P(complaint) {gate_probability:.4f} · threshold {gate_threshold:.4f}")
                        else:
                            st.error("Gate unavailable")
                with arrow_two:
                    st.markdown('<div class="flow-arrow">→</div>', unsafe_allow_html=True)
                with topic_col:
                    with st.container(border=True):
                        st.markdown("**3. v2 multi-label topics**")
                        if deployed_topic_result.get("available"):
                            st.write(deployed_topic_labels)
                            if gate_prediction == "no_complaint":
                                st.caption("The scores below are audit-only. They are not operational topic outputs.")
                            score_rows = topic_scores.copy()
                            if not score_rows.empty:
                                if "selected" in score_rows.columns:
                                    selected_rows = score_rows[score_rows["selected"].astype(bool)].copy()
                                    score_rows = selected_rows if not selected_rows.empty else score_rows.nlargest(3, "probability")
                                for _, score_row in score_rows.head(4).iterrows():
                                    probability = max(0.0, min(1.0, safe_float(score_row.get("probability"))))
                                    st.caption(f"{display_topic_name(score_row.get('complaint_topic', ''))}: {probability:.4f}")
                                    st.progress(probability)
                        else:
                            st.error("Topic model unavailable")

                if deployed_gate_result.get("available") and not deployed_gate_result.get("is_complaint"):
                    st.info("The gate selected no complaint. Topic scores remain visible only for audit and manual override.")
                elif deployed_gate_result.get("available"):
                    st.success("The gate selected complaint, so the multi-label topic set is the operational output.")
                else:
                    st.warning(f"Gate loading reason: {deployed_gate_result.get('reason')}")

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Selected Topics", confidence_summary["selected_count"])
                s2.metric(
                    "Top Topic Probability",
                    "N/A" if confidence_summary["top_probability"] is None else f"{confidence_summary['top_probability']:.4f}",
                )
                s3.metric(
                    "Smallest Margin",
                    "N/A" if confidence_summary["minimum_margin"] is None else f"{confidence_summary['minimum_margin']:.4f}",
                )
                s4.metric("Reliability", reliability_label)
                st.info(reliability_note)
                if not topic_scores.empty:
                    with st.expander("Full topic score and threshold audit"):
                        st.dataframe(prepare_topic_explanation_table(topic_scores), width="stretch", hide_index=True)
                with st.expander("Model provenance"):
                    st.write(f"Gate source: `{deployed_gate_result.get('source', 'unavailable')}`")
                    st.write(f"Topic source: `{deployed_topic_result.get('source', 'unavailable')}`")
                    st.write(f"Gate path: `{deployed_gate_result.get('model_dir', 'unavailable')}`")
                    st.write(f"Topic path: `{deployed_topic_result.get('model_dir', 'unavailable')}`")

                download_json, download_csv = st.columns(2)
                download_json.download_button(
                    "Download analysis as JSON",
                    data=json.dumps(analysis_payload, ensure_ascii=False, indent=2, default=str),
                    file_name="v2_review_analysis.json",
                    mime="application/json",
                    use_container_width=True,
                )
                download_csv.download_button(
                    "Download summary as CSV",
                    data=export_row.to_csv(index=False).encode("utf-8-sig"),
                    file_name="v2_review_analysis.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with reasoning_tab:
                st.subheader("Reasoning and Evidence")
                st.write(state_reason)
                review_hints = list(
                    dict.fromkeys(
                        (deployed_gate_result.get("review_hints") or [])
                        + (deployed_topic_result.get("review_hints") or [])
                    )
                )
                if review_hints:
                    st.info(
                        "Non-operational lexical review cues: "
                        + ", ".join(display_topic_name(label) for label in review_hints)
                        + ". These cues support human inspection but do not change the v2 prediction."
                    )
                e1, e2 = st.columns(2)
                with e1:
                    st.markdown("**Complaint evidence terms**")
                    st.write(", ".join(complaint_result["evidence_terms"]) or "None")
                with e2:
                    st.markdown("**Emotion evidence terms**")
                    st.write(", ".join(complaint_result["emotion_evidence_terms"]) or "None")

                human_support = build_human_review_support_table(user_text, deployed_topic_result)
                if not human_support.empty:
                    st.markdown("**Human review support**")
                    st.caption("The table separates model scores, text cues, and known label cautions.")
                    st.dataframe(human_support, width="stretch", hide_index=True)
                    positive_warnings = [
                        row["positive_mention_warning"]
                        for _, row in human_support.iterrows()
                        if str(row.get("positive_mention_warning", "")).strip()
                    ]
                    if positive_warnings:
                        st.warning("Positive mention warning: " + " ".join(positive_warnings[:2]))
                caution_topics = [topic for topic in predicted_labels_list if topic in TOPIC_CAUTION]
                if caution_topics:
                    st.warning(
                        "Manual check recommended for "
                        + ", ".join(display_topic_name(topic) for topic in caution_topics)
                        + ". These are known difficult label boundaries."
                    )
                with st.expander("Seven-label decision guide"):
                    label_guide = pd.DataFrame(
                        [
                            {
                                "topic": display_topic_name(label),
                                "meaning": TOPIC_EXPLANATIONS[label],
                                "known_caution": TOPIC_CAUTION.get(label, ""),
                            }
                            for label in COMPLAINT_LABELS
                        ]
                    )
                    st.dataframe(label_guide, width="stretch", hide_index=True)

            with governance_tab:
                st.subheader("Governance Recommendation")
                g1, g2, g3 = st.columns(3)
                g1.metric("Priority", governance["priority_level"])
                g2.metric("Priority Score", governance["priority_score"])
                g3.metric("Stakeholder", governance["stakeholder"])
                with st.container(border=True):
                    st.markdown("**Recommended action**")
                    st.write(governance["recommended_action"])
                    st.caption(governance["reasoning_snippet"])

                if predicted_labels_list:
                    st.markdown("**Action plan by predicted topic**")
                    for topic in predicted_labels_list:
                        action = TOPIC_ACTIONS.get(topic)
                        if not action:
                            continue
                        with st.container(border=True):
                            st.markdown(f"**{display_topic_name(topic)}**")
                            st.caption(f"Owner: {action['owner']}")
                            for step in action["actions"]:
                                st.write(f"- {step}")
                else:
                    st.info("No complaint topic is active, so no topic-specific recovery plan is required.")

            with feedback_tab:
                st.subheader("Human Review Feedback")
                st.caption(
                    "This block records corrections for audit and future label repair. It does not change the current model output."
                )
                with st.expander("How to review the prediction"):
                    st.write("- Accept labels only when they describe real negative issues.")
                    st.write("- Remove labels triggered only by positive phrases such as clean room or good location.")
                    st.write("- Select no topic when the review is mainly praise or contains no actionable complaint.")
                    st.write("- Use `not_sure` for ambiguous reviews instead of forcing a label.")

                default_corrected_labels = predicted_labels_list if display_complaint_state == "complaint" else []
                feedback_ready = False
                try:
                    ensure_human_feedback_table(DB_TARGET)
                    feedback_ready = True
                except Exception as exc:
                    st.warning(f"Human feedback database table is not available: {exc!r}")

                if feedback_ready:
                    with st.form(f"human_feedback_form_{manual_review_uid(user_text)}"):
                        f1, f2 = st.columns(2)
                        user_decision = f1.selectbox(
                            "Reviewer decision",
                            HUMAN_FEEDBACK_DECISIONS,
                            format_func=lambda value: value.replace("_", " "),
                        )
                        user_role = f2.selectbox("Reviewer role", HUMAN_FEEDBACK_ROLES)
                        corrected_labels = st.multiselect(
                            "Corrected complaint topics",
                            COMPLAINT_LABELS,
                            default=default_corrected_labels,
                            format_func=display_topic_name,
                            help="Select no topic if the review is not a complaint.",
                        )
                        correction_reason = st.text_area(
                            "Reason for acceptance or correction",
                            placeholder=(
                                "Example: service is correct, but location access is only a positive mention in this review."
                            ),
                        )
                        reviewer_name = st.text_input("Reviewer name or code (optional)", value="")
                        submitted_feedback = st.form_submit_button("Save human feedback")

                    if submitted_feedback:
                        reason_text = correction_reason.strip()
                        if user_decision != "accept_prediction" and not reason_text:
                            st.error("Please add a short reason when the prediction is corrected, rejected, or uncertain.")
                        else:
                            record = {
                                "feedback_id": str(uuid.uuid4()),
                                "review_uid": manual_review_uid(user_text),
                                "review_text": user_text.strip(),
                                "model_version": HUMAN_FEEDBACK_MODEL_VERSION,
                                "gate_prediction": gate_prediction,
                                "complaint_probability": deployed_gate_result.get("complaint_probability"),
                                "predicted_labels": json_payload(predicted_labels_list),
                                "corrected_labels": json_payload(corrected_labels),
                                "topic_scores": json_payload(topic_scores_for_feedback(topic_scores)),
                                "user_decision": user_decision,
                                "correction_reason": reason_text,
                                "user_role": user_role,
                                "reviewer_name": reviewer_name.strip(),
                            }
                            try:
                                insert_human_feedback(DB_TARGET, record)
                                load_thesis_database_status.clear()
                                st.success("Human feedback saved to SQLite table: human_feedback.")
                            except Exception as exc:
                                st.error(f"Could not save human feedback: {exc!r}")

                    with st.expander("Recent saved human feedback"):
                        try:
                            recent_feedback = fetch_recent_human_feedback(DB_TARGET, limit=10)
                        except Exception:
                            recent_feedback = pd.DataFrame()
                        if recent_feedback.empty:
                            st.info("No saved human feedback yet.")
                        else:
                            st.dataframe(recent_feedback, width="stretch", hide_index=True)

elif page == "Governance & Action Center":
    st.header("Governance & Action Center")
    st.caption(f"Active scope: {active_scope_label}")
    st.caption(watch_window_label)

    if not trend_cards.empty:
        st.subheader("Trend Shift Cards")
        cols = st.columns(min(3, len(trend_cards)))
        for idx, row in trend_cards.iterrows():
            col = cols[idx % len(cols)]
            col.metric(row["trend_label"], row["theme_count"])
            col.caption(row["top_themes"])

    if not governance_theme_summary.empty:
        st.subheader("Theme Evolution Watch")
        governance_display = governance_theme_summary.rename(
            columns={
                "recent_90d_count": f"rolling_{watch_window_days}d_count",
                "recent_90d_ratio": f"rolling_{watch_window_days}d_ratio",
                "recent_unresolved_count": f"rolling_{watch_window_days}d_unresolved",
                "recent_unresolved_ratio": f"rolling_{watch_window_days}d_unresolved_ratio",
                "previous_90d_count": f"previous_{watch_window_days}d_count",
            }
        )
        if {"broad_theme", "priority_score"}.issubset(governance_display.columns):
            priority_chart = governance_display.copy()
            priority_chart["priority_score"] = pd.to_numeric(priority_chart["priority_score"], errors="coerce")
            priority_chart = priority_chart.dropna(subset=["priority_score"]).sort_values("priority_score")
            if not priority_chart.empty:
                fig = px.bar(
                    priority_chart,
                    x="priority_score",
                    y="broad_theme",
                    color="priority_level" if "priority_level" in priority_chart.columns else None,
                    orientation="h",
                    title="Governance Priority by Complaint Theme",
                    color_discrete_map={"High": "#c2410c", "Medium": "#d97706", "Low": "#0f766e"},
                )
                fig.update_layout(xaxis_title="Priority score", yaxis_title=None, legend_title_text="Priority")
                st.plotly_chart(fig, width="stretch")
        with st.expander("Detailed governance evidence table"):
            st.dataframe(governance_display, width="stretch", hide_index=True)
        governance_export = {
            "active_scope": active_scope_label,
            "watch_window": watch_window_label,
            "theme_summary": governance_display.to_dict(orient="records"),
            "recent_escalations": escalation_watch.head(100).to_dict(orient="records") if not escalation_watch.empty else [],
            "platform_risk_watch": platform_risk_watch.to_dict(orient="records") if not platform_risk_watch.empty else [],
        }
        export_csv, export_json = st.columns(2)
        export_csv.download_button(
            "Download governance summary as CSV",
            data=governance_display.to_csv(index=False).encode("utf-8-sig"),
            file_name="v2_governance_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
        export_json.download_button(
            "Download governance package as JSON",
            data=json.dumps(governance_export, ensure_ascii=False, indent=2, default=str),
            file_name="v2_governance_package.json",
            mime="application/json",
            use_container_width=True,
        )
    else:
        st.warning("Governance theme summary is not available.")

    col1, col2 = st.columns(2)
    with col1:
        if not escalation_watch.empty:
            st.subheader(f"Recent Escalation Watch ({watch_window_days}d)")
            st.dataframe(escalation_watch.head(50), width="stretch")
        else:
            st.info("Recent escalation watch is not available.")

    with col2:
        if not platform_risk_watch.empty:
            st.subheader("Platform Risk Watch")
            st.dataframe(platform_risk_watch, width="stretch")
        else:
            st.info("Platform risk watch is not available.")

    if not governance_theme_summary.empty:
        selectable = governance_theme_summary["broad_theme"].astype(str).tolist()
        selected_theme = st.selectbox("Select governance theme", selectable, index=option_index(selectable, query_value("theme"), fallback=0))
        detail = governance_theme_summary[governance_theme_summary["broad_theme"].astype(str) == selected_theme].iloc[0]
        scope_metrics = summarize_theme_in_scope(filtered_reviews, selected_theme)
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Priority Level", detail["priority_level"])
        d2.metric("Priority Score", detail["priority_score"])
        d3.metric("In-Scope Count", scope_metrics["theme_count"])
        d4.metric("In-Scope Unresolved", scope_metrics["unresolved_count"])
        st.caption(
            f"{watch_window_label} for this theme: "
            f"{int(detail['recent_90d_count'])} mentions, "
            f"{int(detail['recent_unresolved_count'])} unresolved."
        )
        st.write(f"**Stakeholder:** {detail['stakeholder']}")
        st.write(f"**Recommended Action:** {detail['recommended_action']}")
        st.write(f"**Reasoning:** {detail['reasoning_snippet']}")
