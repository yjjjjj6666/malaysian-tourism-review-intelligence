import os
import re
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# =========================================================
# Streamlit page config
# =========================================================
st.set_page_config(
    page_title="Malaysian Tourism Review Intelligence System",
    page_icon="🇲🇾",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1rem; padding-bottom: 2rem;}
    .small-note {font-size: 0.9rem; color: #666;}
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Paths
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR_CANDIDATES = [
    os.path.join(BASE_DIR, "models", "mbert_main_v1"),
    os.path.join(BASE_DIR, "models", "xlmr_main_v2"),
    os.path.join(BASE_DIR, "xlmr_main_v1"),
]
MODEL_DIR = next((path for path in MODEL_DIR_CANDIDATES if os.path.isdir(path)), MODEL_DIR_CANDIDATES[0])

# =========================================================
# Constants
# =========================================================
LABEL_MAP = {0: "neg", 1: "neu", 2: "pos"}
NON_ACTIONABLE_THEMES = {"Outlier / Mixed", "Unassigned", "outlier", "mixed", "nan", "", "None", "NoneType"}

THEME_ORDER_DEFAULT = [
    "Booking / Refund / Reservation problems",
    "Customer support / Complaint handling problems",
    "Scam / Fake listing / Trust problems",
    "Service quality / Staff attitude problems",
    "Cleanliness / Environment / Facility problems",
    "Food quality / Dining problems",
    "Technical / App / Payment problems",
    "Pricing / Hidden charge / Overpricing problems",
]

NEGATIVE_TERMS = [
    # English
    "bad", "terrible", "awful", "worst", "horrible", "dirty", "filthy", "unclean",
    "smell", "odor", "odour", "stinky", "rude", "slow", "scam", "fake", "fraud",
    "misleading", "cheated", "refund", "cancelled", "cancel", "problem", "issue",
    "broken", "noise", "noisy", "loud", "not recommend", "disappointed", "disgusting",
    "tasteless", "oily", "ghosting", "bot", "unresponsive", "not working", "glitch",
    # Chinese
    "脏", "不干净", "卫生差", "臭", "异味", "噪音", "太吵", "睡不着", "难吃", "糟糕", "失望",
    "投诉", "骗", "骗人的", "退款", "假", "环境差", "房间脏", "厕所脏", "服务差",
    # Malay / Indonesian-like
    "kotor", "busuk", "berbau", "tidak bersih", "tak bersih", "tidak kemas", "tak kemas",
    "bising", "teruk", "tipu", "mengadu", "aduan", "jelek", "merugikan",
]

POSITIVE_TERMS = [
    "good", "great", "nice", "clean", "friendly", "comfortable", "excellent", "amazing",
    "recommended", "recommend", "sedap", "bagus", "bersih", "满意", "不错", "很好", "干净",
]

COMPLAINT_TERMS = [
    "complain", "complaint", "refund", "scam", "fake", "misleading", "customer service",
    "support", "投诉", "退款", "假", "mengadu", "aduan"
]

THEME_RULES = {
    "Booking / Refund / Reservation problems": [
        "booking", "booked", "reservation", "reserve", "refund", "refundable", "voucher",
        "ticket", "flight", "cancel", "cancelled", "cancellation", "reschedule",
        "no room", "no rooms", "hotel denied check in", "check in denied", "reservation mismatch",
        "bookings", "reservations", "double booking", "not available after booking",
        "book room", "房间没了", "退款", "预订", "订房", "取消", "batal", "tempahan"
    ],
    "Customer support / Complaint handling problems": [
        "customer service", "customer care", "support", "hotline", "no response", "no reply",
        "not responding", "unresolved", "follow up", "follow-up", "bot", "ai chat",
        "contact support", "repeated answers", "human takeover", "complaint handling",
        "客服", "不回复", "机器人", "人工客服", "投诉处理", "customer support", "aduan"
    ],
    "Scam / Fake listing / Trust problems": [
        "scam", "scammed", "fraud", "fake", "fake hotel", "fake listing", "misleading",
        "false advertising", "not as advertised", "deceptive", "closed hotel", "criminal",
        "dupe", "cheated", "骗局", "假酒店", "虚假", "骗人的", "欺骗", "tipu", "penipuan"
    ],
    "Service quality / Staff attitude problems": [
        "rude", "attitude", "poor service", "bad service", "slow service", "staff",
        "waiter", "waitress", "owner attitude", "arrogant", "unfriendly", "service quality",
        "服务差", "服务态度", "态度差", "店员", "老板态度", "teruk service", "layanan buruk"
    ],
    "Cleanliness / Environment / Facility problems": [
        "dirty", "filthy", "unclean", "not clean", "hygiene", "smell", "odor", "odour",
        "stinky", "bad smell", "toilet", "bathroom", "dirty room", "room dirty",
        "facility", "broken", "noise", "noisy", "loud", "couldn't sleep", "could not sleep",
        "cannot sleep", "dusty", "mold", "stain", "cockroach", "insects", "roaches",
        "leaking", "leak", "aircond not working",
        "脏", "不干净", "卫生", "卫生差", "臭", "异味", "噪音", "太吵", "睡不着", "设施差",
        "房间脏", "厕所脏", "环境差", "肮脏", "恶臭",
        "kotor", "busuk", "berbau", "tidak bersih", "tak bersih", "kebersihan", "bising",
        "bilik kotor", "tandas kotor", "tidak kemas", "tak kemas", "persekitaran", "kucar-kacir",
    ],
    "Food quality / Dining problems": [
        "food", "dish", "dishes", "meal", "dining", "breakfast", "lunch", "dinner",
        "restaurant", "tasteless", "oily", "bad taste", "cold food", "menu", "dish issue",
        "食物", "难吃", "味道", "餐", "不好吃", "早餐", "午餐", "晚餐",
        "makanan", "rasa", "tak sedap", "tidak sedap"
    ],
    "Technical / App / Payment problems": [
        "app", "payment", "pay", "unable to pay", "can't pay", "cannot pay", "button",
        "popup", "page", "ui", "ux", "gateway", "deducted", "virtual account",
        "error", "bug", "crash", "login", "not working", "unresponsive", "glitch",
        "系统", "支付", "扣款", "按钮", "页面", "app", "error", "pembayaran", "tak boleh bayar"
    ],
    "Pricing / Hidden charge / Overpricing problems": [
        "price", "pricing", "hidden charge", "hidden fee", "expensive", "overpricing",
        "overcharge", "fee", "fare", "final price", "total amount", "higher price",
        "cheaper elsewhere", "best price guarantee", "价格", "收费", "加价", "隐藏费用",
        "harga", "mahal", "caj tersembunyi"
    ],
}

# =========================================================
# Utilities
# =========================================================
def pct(x):
    try:
        return round(float(x) * 100, 2)
    except Exception:
        return 0.0


def safe_mean(series, default=None):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.mean()) if len(s) else default


def choose_first_existing(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            return c
    return None


def normalize_theme(x):
    if pd.isna(x):
        return None
    x = str(x).strip()
    if x in NON_ACTIONABLE_THEMES or x == "":
        return None
    return x


def safe_read_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame()


def safe_read_parquet(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def safe_read_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def safe_read_txt(path):
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def contains_term(text_lower: str, original_text: str, term: str) -> bool:
    term_l = term.lower().strip()
    if not term_l:
        return False
    if re.fullmatch(r"[a-z0-9\-\s'\/]+", term_l):
        pattern = r"(?<!\w)" + re.escape(term_l) + r"(?!\w)"
        return re.search(pattern, text_lower) is not None
    return term_l in text_lower or term in original_text


# =========================================================
# Load data
# =========================================================
@st.cache_data
def load_data():
    paths = {
        "model_summary": os.path.join(RESULTS_DIR, "final_model_summary.csv"),
        "model_summary_fallback": os.path.join(RESULTS_DIR, "model_comparison_summary.csv"),
        "model_by_lang": os.path.join(RESULTS_DIR, "model_comparison_by_language.csv"),
        "theme_summary": os.path.join(RESULTS_DIR, "final_theme_summary.csv"),
        "case_examples": os.path.join(RESULTS_DIR, "final_case_examples.csv"),
        "recs": os.path.join(RESULTS_DIR, "management_recommendations_priority_table.csv"),
        "recs_trend": os.path.join(RESULTS_DIR, "management_recommendations_with_trend.csv"),
        "governance": os.path.join(RESULTS_DIR, "final_governance_summary_table.csv"),
        "recent90": os.path.join(RESULTS_DIR, "theme_recent_90d_summary.csv"),
        "monthly_wide": os.path.join(RESULTS_DIR, "theme_monthly_trend_counts.csv"),
        "neg_reviews_csv": os.path.join(RESULTS_DIR, "negative_reviews_with_broad_themes_fixed.csv"),
        "neg_reviews_parquet": os.path.join(RESULTS_DIR, "negative_reviews_with_broad_themes_fixed.parquet"),
        "all_reviews": os.path.join(RESULTS_DIR, "app_reviews_master.csv"),
        "topic_lookup": os.path.join(RESULTS_DIR, "bertopic_topic_lookup.json"),
        "embedding_model_name": os.path.join(RESULTS_DIR, "embedding_model_name.txt"),
        "neg_embeddings": os.path.join(RESULTS_DIR, "negative_embeddings.npy"),
    }

    model_summary = safe_read_csv(paths["model_summary"])
    if model_summary.empty:
        model_summary = safe_read_csv(paths["model_summary_fallback"])

    neg_reviews = safe_read_csv(paths["neg_reviews_csv"])
    if neg_reviews.empty:
        neg_reviews = safe_read_parquet(paths["neg_reviews_parquet"])

    monthly_wide = safe_read_csv(paths["monthly_wide"])
    if not monthly_wide.empty:
        first_col = monthly_wide.columns[0]
        if first_col.startswith("Unnamed"):
            monthly_wide = monthly_wide.rename(columns={first_col: "year_month"})

    data = {
        "model_summary": model_summary,
        "model_by_lang": safe_read_csv(paths["model_by_lang"]),
        "theme_summary": safe_read_csv(paths["theme_summary"]),
        "case_examples": safe_read_csv(paths["case_examples"]),
        "recs": safe_read_csv(paths["recs"]),
        "recs_trend": safe_read_csv(paths["recs_trend"]),
        "governance": safe_read_csv(paths["governance"]),
        "recent90": safe_read_csv(paths["recent90"]),
        "monthly_wide": monthly_wide,
        "neg_reviews": neg_reviews,
        "all_reviews": safe_read_csv(paths["all_reviews"]),
        "topic_lookup": safe_read_json(paths["topic_lookup"]),
        "embedding_model_name": safe_read_txt(paths["embedding_model_name"]),
        "neg_embeddings": np.load(paths["neg_embeddings"]) if os.path.exists(paths["neg_embeddings"]) else None,
    }

    for key in ["neg_reviews", "all_reviews", "case_examples"]:
        if not data[key].empty and "date" in data[key].columns:
            data[key]["date"] = pd.to_datetime(data[key]["date"], errors="coerce")

    if not data["neg_reviews"].empty and "broad_theme" in data["neg_reviews"].columns:
        data["neg_reviews"]["broad_theme"] = data["neg_reviews"]["broad_theme"].apply(normalize_theme)

    if not data["case_examples"].empty and "broad_theme" in data["case_examples"].columns:
        data["case_examples"]["broad_theme"] = data["case_examples"]["broad_theme"].apply(normalize_theme)

    if not data["theme_summary"].empty and "broad_theme" in data["theme_summary"].columns:
        data["theme_summary"]["broad_theme"] = data["theme_summary"]["broad_theme"].apply(normalize_theme)
        data["theme_summary"] = data["theme_summary"].dropna(subset=["broad_theme"])

    return data


data = load_data()


def get_theme_order():
    if not data["recs"].empty and {"priority_rank", "broad_theme"}.issubset(data["recs"].columns):
        tmp = data["recs"].copy().dropna(subset=["broad_theme"]).sort_values("priority_rank")
        return tmp["broad_theme"].astype(str).tolist()
    if not data["theme_summary"].empty and {"broad_theme", "count"}.issubset(data["theme_summary"].columns):
        tmp = data["theme_summary"].copy().sort_values("count", ascending=False)
        return tmp["broad_theme"].astype(str).tolist()
    return THEME_ORDER_DEFAULT


THEME_ORDER = get_theme_order()


# =========================================================
# Load model
# =========================================================
@st.cache_resource
def load_xlmr_model():
    if not os.path.isdir(MODEL_DIR):
        return None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


@st.cache_resource
def load_sentence_model(model_name: str):
    if not model_name:
        return None
    try:
        return SentenceTransformer(model_name)
    except Exception:
        return None


@st.cache_resource
def build_neg_tfidf_index(texts):
    texts = [str(x) for x in texts]
    if len(texts) == 0:
        return None, None
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)
    mat = vec.fit_transform(texts)
    return vec, mat


tokenizer, clf_model = load_xlmr_model()
sentence_model = load_sentence_model(data["embedding_model_name"])

tfidf_vectorizer, tfidf_matrix = build_neg_tfidf_index(
    data["neg_reviews"]["text"].astype(str).tolist() if not data["neg_reviews"].empty and "text" in data["neg_reviews"].columns else []
)


# =========================================================
# Governance helpers
# =========================================================
def get_governance_row(theme_name: str):
    for df in [data["recs_trend"], data["recs"]]:
        if df.empty:
            continue
        if "broad_theme" in df.columns:
            row = df[df["broad_theme"].astype(str) == str(theme_name)]
            if not row.empty:
                return row.iloc[0].to_dict()

    gov = data["governance"]
    if not gov.empty and "Complaint Theme" in gov.columns:
        row = gov[gov["Complaint Theme"].astype(str) == str(theme_name)]
        if not row.empty:
            r = row.iloc[0].to_dict()
            return {
                "broad_theme": r.get("Complaint Theme"),
                "likely_cause": r.get("Likely Cause"),
                "stakeholder": r.get("Responsible Stakeholder"),
                "recommended_action": r.get("Recommended Action"),
                "priority_level": r.get("Priority Level"),
                "priority_score": r.get("Priority Score"),
                "recent_90d_count": r.get("Recent 90-Day Count"),
                "recent_90d_ratio": (r.get("Recent 90-Day Share (%)", 0) / 100.0) if pd.notna(r.get("Recent 90-Day Share (%)")) else None,
                "trend_status": r.get("Trend Status"),
                "count": r.get("Total Complaints"),
                "percentage": r.get("Share (%)"),
                "avg_rating": r.get("Average Rating"),
            }
    return None


def get_theme_counts(df):
    if df.empty or "broad_theme" not in df.columns:
        return pd.Series(dtype="int64")
    tmp = df.copy()
    tmp["broad_theme"] = tmp["broad_theme"].apply(normalize_theme)
    tmp = tmp.dropna(subset=["broad_theme"])
    return tmp["broad_theme"].astype(str).value_counts()


# =========================================================
# Language and rule-based analysis
# =========================================================
def detect_language_simple(text: str) -> str:
    text = str(text).strip()
    if not text:
        return "unknown"

    has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    has_latin = any(ch.isalpha() and ch.isascii() for ch in text)

    malay_keywords = {
        "yang", "dan", "untuk", "tidak", "tak", "ini", "itu", "saya", "kami", "anda",
        "dengan", "ada", "sudah", "belum", "sangat", "baik", "harga", "makanan", "layanan",
        "boleh", "bersih", "bagus", "teruk", "kotor", "busuk", "berbau", "aduan", "mengadu"
    }
    text_lower = f" {text.lower()} "
    malay_hits = sum(1 for w in malay_keywords if f" {w} " in text_lower)

    if has_zh and has_latin:
        return "mixed"
    if has_zh:
        return "zh"
    if malay_hits >= 2:
        return "ms"
    if has_latin:
        return "en"
    return "unknown"


def extract_issue_hits(text: str):
    original = str(text)
    lower = original.lower()

    theme_hits = {}
    for theme_name, terms in THEME_RULES.items():
        hits = [t for t in terms if contains_term(lower, original, t)]
        theme_hits[theme_name] = sorted(set(hits))

    neg_hits = [t for t in NEGATIVE_TERMS if contains_term(lower, original, t)]
    pos_hits = [t for t in POSITIVE_TERMS if contains_term(lower, original, t)]
    complaint_hits = [t for t in COMPLAINT_TERMS if contains_term(lower, original, t)]

    return {
        "theme_hits": theme_hits,
        "negative_hits": sorted(set(neg_hits)),
        "positive_hits": sorted(set(pos_hits)),
        "complaint_hits": sorted(set(complaint_hits)),
    }


def theme_rule_scores(issue_hits: dict):
    scores = defaultdict(float)
    for theme_name, hits in issue_hits["theme_hits"].items():
        scores[theme_name] += len(hits)

    if len(issue_hits["theme_hits"]["Cleanliness / Environment / Facility problems"]) >= 2:
        scores["Cleanliness / Environment / Facility problems"] += 2.5
    if len(issue_hits["theme_hits"]["Booking / Refund / Reservation problems"]) >= 2:
        scores["Booking / Refund / Reservation problems"] += 2.2
    if len(issue_hits["theme_hits"]["Customer support / Complaint handling problems"]) >= 2:
        scores["Customer support / Complaint handling problems"] += 2.0
    if len(issue_hits["theme_hits"]["Technical / App / Payment problems"]) >= 2:
        scores["Technical / App / Payment problems"] += 2.0
    if len(issue_hits["theme_hits"]["Scam / Fake listing / Trust problems"]) >= 2:
        scores["Scam / Fake listing / Trust problems"] += 2.2
    if len(issue_hits["theme_hits"]["Pricing / Hidden charge / Overpricing problems"]) >= 2:
        scores["Pricing / Hidden charge / Overpricing problems"] += 1.8
    if len(issue_hits["theme_hits"]["Food quality / Dining problems"]) >= 2:
        scores["Food quality / Dining problems"] += 1.6
    if len(issue_hits["theme_hits"]["Service quality / Staff attitude problems"]) >= 2:
        scores["Service quality / Staff attitude problems"] += 1.4
    return scores


def predict_sentiment_probs(text: str):
    if tokenizer is None or clf_model is None:
        hits = extract_issue_hits(text)
        neg = min(0.85, 0.15 + 0.06 * len(hits["negative_hits"]) + 0.08 * len(hits["complaint_hits"]))
        pos = min(0.70, 0.10 + 0.05 * len(hits["positive_hits"]))
        neu = max(0.05, 1 - neg - pos)
        total = neg + neu + pos
        neg, neu, pos = neg / total, neu / total, pos / total
        return {"pred_label": "neg" if neg >= max(neu, pos) else "neu", "neg": neg, "neu": neu, "pos": pos}

    inputs = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        logits = clf_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    return {"pred_label": LABEL_MAP[pred], "neg": float(probs[0]), "neu": float(probs[1]), "pos": float(probs[2])}


def apply_sentiment_rule_boost(base_probs: dict, issue_hits: dict):
    neg = base_probs["neg"]
    neu = base_probs["neu"]
    pos = base_probs["pos"]

    neg += min(0.28, 0.03 * len(issue_hits["negative_hits"]) + 0.08 * len(issue_hits["complaint_hits"]))
    if len(issue_hits["theme_hits"]["Cleanliness / Environment / Facility problems"]) >= 2:
        neg += 0.10
    if len(issue_hits["theme_hits"]["Scam / Fake listing / Trust problems"]) >= 1:
        neg += 0.08
    if len(issue_hits["theme_hits"]["Booking / Refund / Reservation problems"]) >= 2:
        neg += 0.06

    pos += min(0.12, 0.03 * len(issue_hits["positive_hits"]))

    if len(issue_hits["negative_hits"]) > 0:
        pos *= 0.82
    if len(issue_hits["complaint_hits"]) > 0:
        pos *= 0.72
        neu *= 0.92

    total = neg + neu + pos
    if total <= 0:
        total = 1.0
    return {"neg": neg / total, "neu": neu / total, "pos": pos / total}


def split_review_into_clauses(text: str):
    text = str(text).strip()
    if not text:
        return []
    text = re.sub(r"\s+", " ", text)
    for conn in ["但是", "可是", "不过", "但", "but", "however", "though", "tetapi", "namun", "tapi"]:
        text = re.sub(fr"\s*{conn}\s*", " || ", text, flags=re.IGNORECASE)
    parts = re.split(r"\s*\|\|\s*|[。！？!?；;，,]+", text)
    parts = [p.strip(" -–—") for p in parts if len(p.strip(" -–—")) >= 3]
    merged = []
    for p in parts:
        if merged and len(p) < 8:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged[:15]


def decide_clause_label(probs: dict, issue_hits: dict):
    if len(issue_hits["complaint_hits"]) > 0 and probs["neg"] >= 0.18:
        return "neg"
    if len(issue_hits["negative_hits"]) >= 2 and probs["neg"] >= 0.20:
        return "neg"
    if probs["neg"] >= max(probs["neu"], probs["pos"]) + 0.02:
        return "neg"
    if probs["pos"] >= max(probs["neu"], probs["neg"]) + 0.04:
        return "pos"
    return "neu"


def compute_negative_evidence_score(avg_neg, max_neg, neg_clause_count, complaint_hit_count, neg_hit_count, cleanliness_hits):
    score = (
        42 * avg_neg + 24 * max_neg + 8 * neg_clause_count + 10 * int(complaint_hit_count > 0) +
        6 * int(neg_hit_count > 0) + 8 * int(cleanliness_hits > 0)
    )
    return round(min(100, score), 1)


def analyze_review_multiclause(text: str):
    whole_base = predict_sentiment_probs(text)
    whole_issues = extract_issue_hits(text)
    whole_adj = apply_sentiment_rule_boost(whole_base, whole_issues)

    clauses = split_review_into_clauses(text)
    rows = []
    total_neg_hits = 0
    total_pos_hits = 0
    total_complaint_hits = 0

    for clause in clauses if clauses else [text]:
        clause_issues = extract_issue_hits(clause)
        base = predict_sentiment_probs(clause)
        adj = apply_sentiment_rule_boost(base, clause_issues)
        label = decide_clause_label(adj, clause_issues)

        total_neg_hits += len(clause_issues["negative_hits"])
        total_pos_hits += len(clause_issues["positive_hits"])
        total_complaint_hits += len(clause_issues["complaint_hits"])

        rows.append({
            "segment": clause,
            "language": detect_language_simple(clause),
            "pred_label": label,
            "neg_prob": round(adj["neg"], 4),
            "neu_prob": round(adj["neu"], 4),
            "pos_prob": round(adj["pos"], 4),
            "negative_terms": ", ".join(clause_issues["negative_hits"]) if clause_issues["negative_hits"] else "",
            "positive_terms": ", ".join(clause_issues["positive_hits"]) if clause_issues["positive_hits"] else "",
            "complaint_terms": ", ".join(clause_issues["complaint_hits"]) if clause_issues["complaint_hits"] else "",
        })

    clause_df = pd.DataFrame(rows)
    avg_neg = float(clause_df["neg_prob"].mean()) if not clause_df.empty else whole_adj["neg"]
    avg_neu = float(clause_df["neu_prob"].mean()) if not clause_df.empty else whole_adj["neu"]
    avg_pos = float(clause_df["pos_prob"].mean()) if not clause_df.empty else whole_adj["pos"]
    max_neg = float(clause_df["neg_prob"].max()) if not clause_df.empty else whole_adj["neg"]
    neg_clause_count = int((clause_df["pred_label"] == "neg").sum()) if not clause_df.empty else 0
    pos_clause_count = int((clause_df["pred_label"] == "pos").sum()) if not clause_df.empty else 0
    mixed_flag = (neg_clause_count > 0 and pos_clause_count > 0) or (total_neg_hits > 0 and total_pos_hits > 0)
    cleanliness_hit_count = len(whole_issues["theme_hits"]["Cleanliness / Environment / Facility problems"])

    negative_evidence_score = compute_negative_evidence_score(
        avg_neg=avg_neg,
        max_neg=max_neg,
        neg_clause_count=neg_clause_count,
        complaint_hit_count=total_complaint_hits,
        neg_hit_count=total_neg_hits,
        cleanliness_hits=cleanliness_hit_count,
    )

    if neg_clause_count >= 2 or negative_evidence_score >= 55:
        overall_label = "neg"
    elif mixed_flag and (neg_clause_count >= 1 or total_neg_hits > 0):
        overall_label = "mixed (negative-leaning)"
    elif avg_neu >= max(avg_neg, avg_pos):
        overall_label = "neu"
    elif avg_pos > avg_neg:
        overall_label = "pos"
    else:
        overall_label = "neg"

    escalate_negative = (
        overall_label == "neg" or overall_label.startswith("mixed") or negative_evidence_score >= 28 or
        total_complaint_hits > 0 or total_neg_hits > 0
    )

    issue_df = pd.DataFrame([
        {"Theme Family": k, "Matched Terms": ", ".join(v), "Hit Count": len(v)}
        for k, v in whole_issues["theme_hits"].items() if len(v) > 0
    ]).sort_values("Hit Count", ascending=False) if any(len(v) > 0 for v in whole_issues["theme_hits"].values()) else pd.DataFrame(columns=["Theme Family", "Matched Terms", "Hit Count"])

    return {
        "whole_review_base": whole_base,
        "whole_review_adjusted": whole_adj,
        "whole_issues": whole_issues,
        "clause_df": clause_df,
        "avg_neg": round(avg_neg, 4),
        "avg_neu": round(avg_neu, 4),
        "avg_pos": round(avg_pos, 4),
        "max_neg": round(max_neg, 4),
        "neg_clause_count": neg_clause_count,
        "mixed_flag": mixed_flag,
        "overall_label": overall_label,
        "escalate_negative": escalate_negative,
        "detected_language": detect_language_simple(text),
        "negative_evidence_score": negative_evidence_score,
        "issue_df": issue_df,
        "cleanliness_rule_hit": cleanliness_hit_count > 0,
        "theme_rule_scores": theme_rule_scores(whole_issues),
    }


# =========================================================
# Retrieval and theme inference
# =========================================================
def retrieve_similar_reviews(text: str, topk: int = 6):
    df = data["neg_reviews"]
    emb = data["neg_embeddings"]

    if df.empty or "text" not in df.columns:
        return pd.DataFrame(), "none"

    if sentence_model is not None and emb is not None and len(df) == len(emb):
        try:
            q_emb = sentence_model.encode([text], normalize_embeddings=True)
            sims = np.dot(emb, q_emb[0])
            idx = np.argsort(-sims)[:topk]
            out = df.iloc[idx].copy().reset_index(drop=True)
            out.insert(0, "similarity", sims[idx].round(4))
            return out, "embedding"
        except Exception:
            pass

    if tfidf_vectorizer is not None and tfidf_matrix is not None:
        q = tfidf_vectorizer.transform([text])
        sims = cosine_similarity(q, tfidf_matrix)[0]
        idx = np.argsort(-sims)[:topk]
        out = df.iloc[idx].copy().reset_index(drop=True)
        out.insert(0, "similarity", sims[idx].round(4))
        return out, "tfidf"

    return pd.DataFrame(), "none"


def infer_theme_for_negative(text: str):
    issue_hits = extract_issue_hits(text)
    rule_scores = theme_rule_scores(issue_hits)
    similar_df, method = retrieve_similar_reviews(text, topk=8)

    similarity_scores = defaultdict(float)
    if not similar_df.empty and "broad_theme" in similar_df.columns:
        for _, row in similar_df.iterrows():
            theme = normalize_theme(row.get("broad_theme"))
            sim = float(row.get("similarity", 0))
            if theme:
                similarity_scores[theme] += max(sim, 0)

    combined_scores = {}
    for theme in THEME_ORDER:
        combined_scores[theme] = float(similarity_scores.get(theme, 0)) + 0.60 * float(rule_scores.get(theme, 0))

    if len(issue_hits["theme_hits"]["Cleanliness / Environment / Facility problems"]) >= 2:
        combined_scores["Cleanliness / Environment / Facility problems"] += 1.2
    if len(issue_hits["theme_hits"]["Scam / Fake listing / Trust problems"]) >= 2:
        combined_scores["Scam / Fake listing / Trust problems"] += 1.0
    if len(issue_hits["theme_hits"]["Booking / Refund / Reservation problems"]) >= 2:
        combined_scores["Booking / Refund / Reservation problems"] += 1.0
    if len(issue_hits["theme_hits"]["Customer support / Complaint handling problems"]) >= 2:
        combined_scores["Customer support / Complaint handling problems"] += 0.8

    predicted_theme = max(combined_scores.items(), key=lambda x: x[1])[0] if combined_scores else None
    return predicted_theme, similar_df, method, combined_scores


# =========================================================
# Place intelligence helpers
# =========================================================
def filter_reviews(df: pd.DataFrame, place_col=None, selected_place="All", location_col=None, selected_location="All", keyword="", platform_col=None, selected_platform="All", start_date=None, end_date=None):
    temp = df.copy()
    if keyword and "text" in temp.columns:
        temp = temp[temp["text"].astype(str).str.contains(keyword, case=False, na=False)]
    if place_col and selected_place != "All":
        temp = temp[temp[place_col].astype(str) == selected_place]
    if location_col and selected_location != "All":
        temp = temp[temp[location_col].astype(str) == selected_location]
    if platform_col and selected_platform != "All":
        temp = temp[temp[platform_col].astype(str) == selected_platform]
    if start_date is not None and "date" in temp.columns:
        temp = temp[temp["date"] >= pd.to_datetime(start_date)]
    if end_date is not None and "date" in temp.columns:
        temp = temp[temp["date"] <= pd.to_datetime(end_date)]
    return temp


def get_dependent_place_options(all_reviews, place_col, location_col=None, selected_location="All", platform_col=None, selected_platform="All", keyword=""):
    temp = all_reviews.copy()
    if location_col and selected_location != "All":
        temp = temp[temp[location_col].astype(str) == selected_location]
    if platform_col and selected_platform != "All":
        temp = temp[temp[platform_col].astype(str) == selected_platform]
    if keyword and "text" in temp.columns:
        temp = temp[temp["text"].astype(str).str.contains(keyword, case=False, na=False)]
    if temp.empty:
        return ["All"]
    places = sorted([x for x in temp[place_col].dropna().astype(str).unique().tolist() if x.strip()])
    return ["All"] + places[:500]


def compute_place_metrics(full_df: pd.DataFrame, neg_df: pd.DataFrame):
    metrics = {
        "total_reviews": len(full_df) if full_df is not None else 0,
        "avg_rating": safe_mean(full_df["rating"], default=None) if full_df is not None and "rating" in full_df.columns else None,
        "negative_reviews": len(neg_df) if neg_df is not None else 0,
        "negative_ratio": 0.0,
        "top_theme": "-",
        "top_theme_share": 0.0,
        "recent_negative_count": 0,
        "recent_negative_ratio": 0.0,
        "dominant_sentiment": "-",
    }

    if metrics["total_reviews"] > 0:
        metrics["negative_ratio"] = metrics["negative_reviews"] / metrics["total_reviews"]

    if full_df is not None and not full_df.empty and "label" in full_df.columns:
        label_counts = full_df["label"].astype(str).value_counts()
        if len(label_counts):
            metrics["dominant_sentiment"] = label_counts.idxmax()

    if neg_df is not None and not neg_df.empty and "broad_theme" in neg_df.columns:
        theme_counts = get_theme_counts(neg_df)
        if len(theme_counts):
            metrics["top_theme"] = theme_counts.index[0]
            metrics["top_theme_share"] = theme_counts.iloc[0] / max(len(neg_df), 1)
        if "date" in neg_df.columns:
            recent = neg_df.dropna(subset=["date"]).copy()
            if not recent.empty:
                max_date = recent["date"].max()
                recent90 = recent[recent["date"] >= max_date - pd.Timedelta(days=90)]
                metrics["recent_negative_count"] = len(recent90)
                metrics["recent_negative_ratio"] = len(recent90) / len(recent)
    return metrics


def calculate_risk_score(metrics: dict):
    neg_ratio = metrics["negative_ratio"]
    avg_rating = metrics["avg_rating"] if metrics["avg_rating"] is not None else 3.0
    rating_risk = (5 - avg_rating) / 4
    recent_ratio = metrics["recent_negative_ratio"]
    concentration = metrics["top_theme_share"]
    score = (0.40 * neg_ratio + 0.25 * rating_risk + 0.20 * recent_ratio + 0.15 * concentration) * 100
    return round(score, 1)


def risk_level(score):
    if score >= 55:
        return "High"
    if score >= 25:
        return "Medium"
    return "Low"


def evidence_strength(total_reviews, negative_reviews):
    if total_reviews >= 50 and negative_reviews >= 10:
        return "High"
    if total_reviews >= 15 and negative_reviews >= 3:
        return "Medium"
    return "Low"


def build_filter_summary_dict(keyword, platform, place, location, start_date, end_date):
    return {
        "Keyword": keyword if keyword else "All",
        "Platform": platform if platform else "All",
        "Location": location if location else "All",
        "Place": place if place else "All",
        "Start Date": str(start_date) if start_date is not None else "All",
        "End Date": str(end_date) if end_date is not None else "All",
    }


def render_filter_summary_cards(summary_dict):
    st.markdown("#### Current Scope")
    cols = st.columns(len(summary_dict))
    for col, (k, v) in zip(cols, summary_dict.items()):
        with col:
            st.markdown(f"**{k}**")
            st.caption(str(v))


def build_place_specific_summary(scope_name, metrics, score, level, evidence_level):
    if metrics["total_reviews"] == 0:
        return "No review evidence was found for the current selection."
    if metrics["negative_reviews"] == 0:
        return (
            f"**{scope_name}** currently has **{metrics['total_reviews']} reviews** in the filtered scope "
            f"with an average rating of **{round(metrics['avg_rating'], 2) if metrics['avg_rating'] is not None else '-'}**. "
            f"No negative complaint records were identified in the current subset, so the operational risk is interpreted as "
            f"**{level}** with **{evidence_level}** evidence strength."
        )
    return (
        f"**{scope_name}** currently has **{metrics['total_reviews']} reviews** in the filtered scope with an "
        f"average rating of **{round(metrics['avg_rating'], 2) if metrics['avg_rating'] is not None else '-'}**. "
        f"It contains **{metrics['negative_reviews']} negative reviews** "
        f"({pct(metrics['negative_ratio'])}% of the filtered set), producing a current operational risk of **{level}** "
        f"with a risk score of **{score}/100**. The dominant actionable complaint theme is **{metrics['top_theme']}**, "
        f"and the evidence strength for this diagnosis is **{evidence_level}**."
    )


def build_key_findings(metrics):
    findings = []
    if metrics["total_reviews"] > 0:
        findings.append(f"Negative-share intensity is **{pct(metrics['negative_ratio'])}%** across **{metrics['total_reviews']}** filtered reviews.")
    if metrics["avg_rating"] is not None:
        findings.append(f"Average rating is **{round(metrics['avg_rating'], 2)}**, indicating the overall perceived service quality for this scope.")
    if metrics["top_theme"] != "-":
        findings.append(f"The strongest complaint driver is **{metrics['top_theme']}**, accounting for **{pct(metrics['top_theme_share'])}%** of filtered negative complaints.")
    if metrics["recent_negative_count"] > 0:
        findings.append(f"There are **{metrics['recent_negative_count']} negative reviews in the latest 90 days**, indicating continuing complaint activity.")
    return findings


def compute_local_priority_table(neg_df: pd.DataFrame):
    if neg_df.empty or "broad_theme" not in neg_df.columns:
        return pd.DataFrame()
    tmp = neg_df.copy()
    tmp["broad_theme"] = tmp["broad_theme"].apply(normalize_theme)
    tmp = tmp.dropna(subset=["broad_theme"])
    if tmp.empty:
        return pd.DataFrame()
    total_neg = len(tmp)
    max_date = tmp["date"].max() if "date" in tmp.columns and tmp["date"].notna().any() else None
    rows = []
    for theme_name, sub in tmp.groupby("broad_theme"):
        count = len(sub)
        share = count / total_neg if total_neg else 0
        avg_rating = safe_mean(sub["rating"], default=3.0) if "rating" in sub.columns else 3.0
        severity = (5 - avg_rating) / 4 if avg_rating is not None else 0.5
        recent_count = 0
        recent_ratio = 0
        if max_date is not None and "date" in sub.columns:
            recent_sub = sub.dropna(subset=["date"])
            recent_90 = recent_sub[recent_sub["date"] >= max_date - pd.Timedelta(days=90)]
            recent_count = len(recent_90)
            recent_ratio = recent_count / count if count else 0
        priority_score = round((0.45 * share + 0.30 * recent_ratio + 0.25 * severity) * 100, 1)
        if priority_score >= 55:
            priority_level = "High"
        elif priority_score >= 30:
            priority_level = "Medium"
        else:
            priority_level = "Low"
        gov = get_governance_row(theme_name) or {}
        rows.append({
            "Priority Rank": 0,
            "Theme": theme_name,
            "Count": count,
            "Share (%)": round(share * 100, 2),
            "Recent 90-Day Count": recent_count,
            "Average Rating": round(avg_rating, 2) if avg_rating is not None else None,
            "Priority Score": priority_score,
            "Priority Level": priority_level,
            "Likely Cause": gov.get("likely_cause", "Not available"),
            "Owner": gov.get("stakeholder", "Relevant operations team"),
            "Recommended Action": gov.get("recommended_action", "Investigate and define a targeted mitigation workflow."),
        })
    out = pd.DataFrame(rows).sort_values(["Priority Score", "Count"], ascending=[False, False]).reset_index(drop=True)
    out["Priority Rank"] = range(1, len(out) + 1)
    return out


def build_comparative_intelligence(all_reviews, neg_reviews, place_col, location_col=None, selected_location="All", platform_col=None, selected_platform="All", keyword=""):
    if all_reviews.empty or place_col is None:
        return pd.DataFrame()
    tmp_all = all_reviews.copy()
    tmp_neg = neg_reviews.copy()
    if location_col and selected_location != "All":
        tmp_all = tmp_all[tmp_all[location_col].astype(str) == selected_location]
        if location_col in tmp_neg.columns:
            tmp_neg = tmp_neg[tmp_neg[location_col].astype(str) == selected_location]
    if platform_col and selected_platform != "All":
        tmp_all = tmp_all[tmp_all[platform_col].astype(str) == selected_platform]
        if platform_col in tmp_neg.columns:
            tmp_neg = tmp_neg[tmp_neg[platform_col].astype(str) == selected_platform]
    if keyword:
        if "text" in tmp_all.columns:
            tmp_all = tmp_all[tmp_all["text"].astype(str).str.contains(keyword, case=False, na=False)]
        if "text" in tmp_neg.columns:
            tmp_neg = tmp_neg[tmp_neg["text"].astype(str).str.contains(keyword, case=False, na=False)]
    rows = []
    for place_name, sub_all in tmp_all.groupby(place_col):
        if len(sub_all) < 5:
            continue
        sub_neg = tmp_neg[tmp_neg[place_col].astype(str) == str(place_name)] if place_col in tmp_neg.columns else pd.DataFrame()
        metrics = compute_place_metrics(sub_all, sub_neg)
        score = calculate_risk_score(metrics)
        why = []
        if metrics["avg_rating"] is not None and metrics["avg_rating"] < 3.0:
            why.append("low rating")
        if metrics["negative_ratio"] >= 0.30:
            why.append("high negative share")
        if metrics["recent_negative_ratio"] >= 0.25:
            why.append("recent complaint activity")
        if metrics["top_theme"] != "-":
            why.append(f"theme led by {metrics['top_theme']}")
        rows.append({
            "Place": place_name,
            "Reviews": metrics["total_reviews"],
            "Average Rating": round(metrics["avg_rating"], 2) if metrics["avg_rating"] is not None else None,
            "Negative Reviews": metrics["negative_reviews"],
            "Negative Share (%)": pct(metrics["negative_ratio"]),
            "Top Complaint Theme": metrics["top_theme"],
            "Risk Score": score,
            "Risk Level": risk_level(score),
            "Why High Risk": ", ".join(why) if why else "general complaint pressure",
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Risk Score", "Negative Reviews"], ascending=False).head(10).reset_index(drop=True)


# =========================================================
# App header and sidebar
# =========================================================
st.title("Malaysian Tourism Review Intelligence System")
st.caption(
    "A multilingual AI-driven prototype for tourism review sentiment analysis, complaint-theme identification, "
    "place-level public opinion intelligence, and governance-oriented action planning for Malaysian tourism."
)

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "",
    [
        "Home / Research Overview",
        "Place Intelligence",
        "Review Intelligence Lab",
        "Theme Observatory",
        "Governance & Action Center",
    ],
)

# =========================================================
# Home / Research Overview
# =========================================================
if page == "Home / Research Overview":
    st.header("Research Overview")
    st.info(
        "This prototype integrates multilingual sentiment classification, complaint-theme discovery, "
        "trend analysis, and governance-oriented action planning into one decision-support dashboard."
    )

    total_reviews = len(data["all_reviews"]) if not data["all_reviews"].empty else 0
    total_neg = len(data["neg_reviews"]) if not data["neg_reviews"].empty else 0
    actionable_themes = len(data["theme_summary"]) if not data["theme_summary"].empty else 0
    top_theme = data["theme_summary"].iloc[0]["broad_theme"] if not data["theme_summary"].empty else "-"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("All Reviews", total_reviews)
    c2.metric("Negative Reviews", total_neg)
    c3.metric("Actionable Themes", actionable_themes)
    c4.metric("Top Complaint Theme", top_theme)

    st.markdown("---")
    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("Model Performance")
        if not data["model_summary"].empty:
            st.dataframe(data["model_summary"], use_container_width=True)
            if {"Model", "Test_Macro_F1"}.issubset(data["model_summary"].columns):
                fig = px.bar(data["model_summary"], x="Model", y="Test_Macro_F1", color="Model", title="Test Macro-F1 Across Models")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Model summary file was not found.")

    with right:
        st.subheader("Research Contributions")
        st.markdown(
            """
- Multilingual sentiment analysis for English, Chinese, Malay, and code-mixed tourism reviews
- Complaint-theme identification from negative review subsets
- Rule-enhanced detection for hygiene / environment / facility issues
- Place-level public opinion intelligence and governance-oriented prioritization
            """
        )
        if not data["recent90"].empty:
            st.subheader("Recent 90-Day Theme Activity")
            st.dataframe(data["recent90"], use_container_width=True)

    st.subheader("Actionable Complaint Theme Distribution")
    theme_df = data["theme_summary"]
    if not theme_df.empty:
        fig2 = px.bar(theme_df, x="broad_theme", y="count", title="Actionable Complaint Theme Counts")
        st.plotly_chart(fig2, use_container_width=True)

    if not data["monthly_wide"].empty and "year_month" in data["monthly_wide"].columns:
        st.subheader("Monthly Complaint Trend")
        monthly_long = data["monthly_wide"].melt(id_vars="year_month", var_name="broad_theme", value_name="count")
        monthly_long["broad_theme"] = monthly_long["broad_theme"].astype(str)
        monthly_long = monthly_long[monthly_long["broad_theme"].isin(THEME_ORDER)]
        fig3 = px.line(monthly_long, x="year_month", y="count", color="broad_theme", markers=True, title="Monthly Complaint Theme Trend")
        st.plotly_chart(fig3, use_container_width=True)

# =========================================================
# Place Intelligence
# =========================================================
elif page == "Place Intelligence":
    st.header("Place Intelligence")
    st.write(
        "This page turns review data into place-level operational insight, including risk scoring, "
        "complaint-theme prioritization, trend evidence, and action recommendations for hotels, restaurants, or attractions."
    )

    all_reviews = data["all_reviews"].copy()
    neg_reviews = data["neg_reviews"].copy()
    if all_reviews.empty:
        st.error("`results/app_reviews_master.csv` is required for Place Intelligence.")
        st.stop()

    place_col = choose_first_existing(all_reviews, ["item_name", "place_name"])
    location_col = choose_first_existing(all_reviews, ["location", "state", "country"])
    platform_col = choose_first_existing(all_reviews, ["platform"])
    neg_place_col = choose_first_existing(neg_reviews, ["item_name", "place_name"])
    neg_location_col = choose_first_existing(neg_reviews, ["location", "state", "country"])
    neg_platform_col = choose_first_existing(neg_reviews, ["platform"])

    if place_col is None:
        st.error("No place-level column (`item_name` or `place_name`) exists in the review dataset.")
        st.stop()

    c1, c2 = st.columns(2)
    keyword = c1.text_input("Keyword search", value="")
    platform_options = ["All"]
    if platform_col is not None:
        platform_options += sorted([x for x in all_reviews[platform_col].dropna().astype(str).unique().tolist() if x.strip()])
    selected_platform = c2.selectbox("Platform", platform_options)

    c3, c4 = st.columns(2)
    location_options = ["All"]
    if location_col is not None:
        tmp_loc = all_reviews.copy()
        if platform_col is not None and selected_platform != "All":
            tmp_loc = tmp_loc[tmp_loc[platform_col].astype(str) == selected_platform]
        if keyword and "text" in tmp_loc.columns:
            tmp_loc = tmp_loc[tmp_loc["text"].astype(str).str.contains(keyword, case=False, na=False)]
        location_options += sorted([x for x in tmp_loc[location_col].dropna().astype(str).unique().tolist() if x.strip()])

    selected_location = c3.selectbox("Location", location_options)
    place_options = get_dependent_place_options(all_reviews, place_col, location_col, selected_location, platform_col, selected_platform, keyword)
    selected_place = c4.selectbox("Place", place_options)

    c5, c6 = st.columns(2)
    if "date" in all_reviews.columns and all_reviews["date"].notna().any():
        min_d = all_reviews["date"].min().date()
        max_d = all_reviews["date"].max().date()
        start_date = c5.date_input("Start date", min_d)
        end_date = c6.date_input("End date", max_d)
    else:
        start_date = None
        end_date = None

    filt_all = filter_reviews(all_reviews, place_col, selected_place, location_col, selected_location, keyword, platform_col, selected_platform, start_date, end_date)
    filt_neg = filter_reviews(neg_reviews, neg_place_col, selected_place, neg_location_col, selected_location, keyword, neg_platform_col, selected_platform, start_date, end_date)

    scope_name = selected_place if selected_place != "All" else (selected_location if selected_location != "All" else (keyword if keyword.strip() else "current filtered selection"))
    metrics = compute_place_metrics(filt_all, filt_neg)
    score = calculate_risk_score(metrics)
    level = risk_level(score)
    evidence_level = evidence_strength(metrics["total_reviews"], metrics["negative_reviews"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Reviews", metrics["total_reviews"])
    m2.metric("Average Rating", round(metrics["avg_rating"], 2) if metrics["avg_rating"] is not None else "-")
    m3.metric("Negative Reviews", metrics["negative_reviews"])
    m4.metric("Negative Share", f"{pct(metrics['negative_ratio'])}%")
    m5.metric("Risk Score", f"{score}/100")
    m6.metric("Evidence Strength", evidence_level)

    if level == "High":
        st.error(f"Risk Level: {level}")
    elif level == "Medium":
        st.warning(f"Risk Level: {level}")
    else:
        st.success(f"Risk Level: {level}")

    render_filter_summary_cards(build_filter_summary_dict(keyword, selected_platform, selected_place, selected_location, start_date, end_date))

    st.subheader("Executive Summary")
    st.write(build_place_specific_summary(scope_name, metrics, score, level, evidence_level))

    st.subheader("Key Findings")
    findings = build_key_findings(metrics)
    if findings:
        for i, item in enumerate(findings, start=1):
            st.write(f"{i}. {item}")
    else:
        st.info("No sufficient review evidence was found to generate key findings.")

    st.subheader("Operational Priority")
    local_priority_df = compute_local_priority_table(filt_neg)
    if local_priority_df.empty:
        st.info("No actionable complaint priority was found for the current filter.")
    else:
        if selected_place != "All":
            st.write("The following priorities are calculated specifically for the selected place.")
        else:
            st.write("The following priorities represent the current filtered region / platform / keyword scope.")
        st.dataframe(local_priority_df, use_container_width=True)
        top_row = local_priority_df.iloc[0]
        st.info(
            f"Top current priority: **{top_row['Theme']}** | "
            f"Priority Level: **{top_row['Priority Level']}** | "
            f"Recommended Action: **{top_row['Recommended Action']}**"
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sentiment Distribution")
        if len(filt_all) > 0 and "label" in filt_all.columns:
            sent_df = filt_all["label"].astype(str).value_counts().reset_index()
            sent_df.columns = ["label", "count"]
            fig_sent = px.pie(sent_df, names="label", values="count", title="Review Sentiment Distribution")
            st.plotly_chart(fig_sent, use_container_width=True)
        else:
            st.info("No sentiment labels are available for this filter.")

    with col2:
        st.subheader("Complaint Theme Distribution")
        theme_counts = get_theme_counts(filt_neg)
        if len(theme_counts):
            theme_df = theme_counts.rename_axis("broad_theme").reset_index(name="count")
            fig_theme = px.bar(theme_df, x="broad_theme", y="count", title="Negative Complaint Theme Distribution")
            st.plotly_chart(fig_theme, use_container_width=True)
        else:
            st.info("No actionable complaint-theme data is available for this filter.")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Review Volume Over Time")
        if len(filt_all) > 0 and "date" in filt_all.columns and filt_all["date"].notna().any():
            tmp = filt_all.dropna(subset=["date"]).copy()
            tmp["year_month"] = tmp["date"].dt.to_period("M").astype(str)
            line_df = tmp.groupby("year_month").size().reset_index(name="count")
            fig_line = px.line(line_df, x="year_month", y="count", markers=True, title="Review Volume Trend")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("No time-series data is available.")

    with col4:
        st.subheader("Rating Distribution")
        if len(filt_all) > 0 and "rating" in filt_all.columns:
            rate_df = filt_all["rating"].dropna().astype(str).value_counts().sort_index().reset_index()
            rate_df.columns = ["rating", "count"]
            fig_rate = px.bar(rate_df, x="rating", y="count", title="Rating Distribution")
            st.plotly_chart(fig_rate, use_container_width=True)
        else:
            st.info("No rating data is available.")

    st.subheader("Comparative Intelligence")
    if selected_place == "All":
        comp_df = build_comparative_intelligence(all_reviews, neg_reviews, place_col, location_col, selected_location, platform_col, selected_platform, keyword)
        if not comp_df.empty:
            st.dataframe(comp_df, use_container_width=True)
        else:
            st.info("Comparative intelligence is not available under the current filter.")
    else:
        st.caption("Comparative intelligence is hidden when a specific place is selected because the analysis is already focused on a single place.")

    st.subheader("Evidence Reviews")
    display_cols = [c for c in ["date", "item_name", "location", "label", "rating", "broad_theme", "text"] if c in filt_all.columns]
    st.dataframe(filt_all[display_cols].head(100), use_container_width=True)

# =========================================================
# Review Intelligence Lab
# =========================================================
elif page == "Review Intelligence Lab":
    st.header("Review Intelligence Lab")
    st.write(
        "This page performs rule-enhanced multilingual review reasoning: clause-level sentiment analysis, "
        "theme evidence extraction, cross-review retrieval, and governance-oriented recommendation routing."
    )

    user_text = st.text_area(
        "Input a review",
        height=180,
        placeholder="Example: The hotel location was good, but the room was dirty, smelly, and too noisy to sleep. Refund support was also very slow."
    )

    if st.button("Run Analysis", type="primary"):
        if not user_text.strip():
            st.warning("Please enter a review first.")
        else:
            result = analyze_review_multiclause(user_text)

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Detected Language", result["detected_language"])
            c2.metric("Overall Sentiment", result["overall_label"])
            c3.metric("Negative Clauses", result["neg_clause_count"])
            c4.metric("Mixed Opinion", "Yes" if result["mixed_flag"] else "No")
            c5.metric("Negative Evidence Score", result["negative_evidence_score"])
            c6.metric("Cleanliness Rule", "Hit" if result["cleanliness_rule_hit"] else "No")

            st.subheader("Whole-Review Sentiment Probability")
            prob_df = pd.DataFrame({
                "Sentiment": ["neg", "neu", "pos"],
                "Probability": [
                    result["whole_review_adjusted"]["neg"],
                    result["whole_review_adjusted"]["neu"],
                    result["whole_review_adjusted"]["pos"]
                ]
            })
            fig_prob = px.bar(prob_df, x="Sentiment", y="Probability", color="Sentiment", title="Rule-Enhanced Sentiment Probability")
            st.plotly_chart(fig_prob, use_container_width=True)

            st.subheader("Clause-Level Breakdown")
            if not result["clause_df"].empty:
                st.dataframe(result["clause_df"], use_container_width=True)
            else:
                st.info("The review could not be split into smaller clauses, so only whole-review prediction is shown.")

            st.subheader("Detected Issue Signals")
            if not result["issue_df"].empty:
                st.dataframe(result["issue_df"], use_container_width=True)
            else:
                st.info("No strong business-issue signals were extracted from the text.")

            st.subheader("Interpretation")
            st.write(f"- Average clause probabilities -> neg: **{result['avg_neg']}**, neu: **{result['avg_neu']}**, pos: **{result['avg_pos']}**.")
            st.write(f"- Negative evidence score = **{result['negative_evidence_score']}**. This score is based on clause-level negativity, complaint language, and issue-specific cues.")
            if result["cleanliness_rule_hit"]:
                st.write("- The system detected **rule-enhanced cleanliness / environment / facility evidence** in the input review.")
            if result["mixed_flag"]:
                st.write("- The review contains both positive and negative signals, so it is treated as a **mixed but negative-leaning** review.")
            if result["escalate_negative"]:
                st.write("- Negative evidence is strong enough to trigger **complaint-theme routing and governance recommendation retrieval**.")
            else:
                st.write("- Negative evidence is currently not strong enough to trigger complaint-theme routing.")

            if result["escalate_negative"]:
                theme_name, evidence_df, method, combined_scores = infer_theme_for_negative(user_text)
                st.subheader("Complaint Theme Inference")
                st.warning(f"Predicted complaint theme: **{theme_name}** | Inference method: **{method} + rules**")

                score_df = pd.DataFrame({"Theme": list(combined_scores.keys()), "Combined Score": list(combined_scores.values())}).sort_values("Combined Score", ascending=False)
                fig_scores = px.bar(score_df, x="Theme", y="Combined Score", title="Theme Routing Scores")
                st.plotly_chart(fig_scores, use_container_width=True)

                gov = get_governance_row(theme_name)
                if gov:
                    st.subheader("Action-Oriented Interpretation")
                    st.write("**Likely Cause**")
                    st.write(gov.get("likely_cause", "Not available"))
                    st.write("**Responsible Stakeholder**")
                    st.write(gov.get("stakeholder", "Not available"))
                    st.write("**Recommended Action**")
                    st.write(gov.get("recommended_action", "Not available"))

                    extra_cols = st.columns(3)
                    extra_cols[0].metric("Priority Level", gov.get("priority_level", "-"))
                    extra_cols[1].metric("Priority Score", gov.get("priority_score", "-"))
                    extra_cols[2].metric("Trend Status", gov.get("trend_status", "-"))

                st.subheader("Similar Historical Negative Reviews")
                if isinstance(evidence_df, pd.DataFrame) and not evidence_df.empty:
                    show_cols = [c for c in ["similarity", "broad_theme", "rating", "location", "date", "text"] if c in evidence_df.columns]
                    st.dataframe(evidence_df[show_cols], use_container_width=True)
                else:
                    st.info("No similar negative-review evidence was found.")
            else:
                st.success("This review is not escalated into complaint-theme analysis under the current decision rule.")

# =========================================================
# Complaint Theme Observatory
# =========================================================
elif page == "Complaint Theme Observatory":
    st.header("Complaint Theme Observatory")
    st.write(
        "This page explains the structure of dissatisfaction in the tourism review ecosystem, "
        "including theme prevalence, recent activity, monthly evolution, and representative evidence."
    )

    theme_summary = data["theme_summary"]
    if theme_summary.empty:
        st.warning("Theme summary files are not available.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(theme_summary, x="broad_theme", y="count", title="Actionable Complaint Theme Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        if not data["recent90"].empty:
            fig2 = px.bar(data["recent90"], x="broad_theme", y="recent_90d_ratio", color="trend_status", title="Recent 90-Day Activity Ratio")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Recent 90-day summary file is not available.")

    selected_theme = st.selectbox("Select complaint theme", theme_summary["broad_theme"].tolist())
    theme_row = theme_summary[theme_summary["broad_theme"] == selected_theme].iloc[0].to_dict()
    gov = get_governance_row(selected_theme) or {}
    recent_row = {}
    if not data["recent90"].empty and "broad_theme" in data["recent90"].columns:
        tmp = data["recent90"][data["recent90"]["broad_theme"].astype(str) == selected_theme]
        if not tmp.empty:
            recent_row = tmp.iloc[0].to_dict()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Complaints", int(theme_row.get("count", 0)))
    m2.metric("Share (%)", round(float(theme_row.get("percentage", 0)), 2))
    m3.metric("Recent 90-Day Count", int(recent_row.get("recent_90d_count", 0)) if recent_row else 0)
    m4.metric("Trend Status", recent_row.get("trend_status", "-") if recent_row else "-")

    st.subheader("Diagnostic Narrative")
    st.write("**Likely Cause**")
    st.write(gov.get("likely_cause", "Not available"))
    st.write("**Responsible Stakeholder**")
    st.write(gov.get("stakeholder", "Not available"))
    st.write("**Recommended Action**")
    st.write(gov.get("recommended_action", "Not available"))

    st.subheader("Monthly Trend")
    if not data["monthly_wide"].empty and "year_month" in data["monthly_wide"].columns and selected_theme in data["monthly_wide"].columns:
        line_df = data["monthly_wide"][["year_month", selected_theme]].copy()
        line_df.columns = ["year_month", "count"]
        fig3 = px.line(line_df, x="year_month", y="count", markers=True, title=f"Monthly Trend: {selected_theme}")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Monthly trend file is not available for this theme.")

    st.subheader("Representative Evidence")
    case_df = data["case_examples"]
    if not case_df.empty and "broad_theme" in case_df.columns:
        sub = case_df[case_df["broad_theme"].astype(str) == selected_theme]
        st.dataframe(sub, use_container_width=True)
    else:
        st.info("Case example file is not available.")

    st.subheader("Theme Evidence from Negative Review Pool")
    neg_df = data["neg_reviews"]
    if not neg_df.empty and "broad_theme" in neg_df.columns:
        sub2 = neg_df[neg_df["broad_theme"].astype(str) == selected_theme]
        show_cols = [c for c in ["date", "rating", "location", "text"] if c in sub2.columns]
        st.dataframe(sub2[show_cols].head(20), use_container_width=True)

# =========================================================
# Governance & Action Center
# =========================================================
elif page == "Governance & Action Center":
    st.header("Governance & Action Center")
    st.write(
        "This page converts complaint intelligence into management priorities. "
        "It highlights which issues should be addressed first, why they matter, and what action should follow."
    )

    recs_trend = data["recs_trend"].copy()
    recs = data["recs"].copy()
    gov = data["governance"].copy()
    if recs.empty and gov.empty:
        st.warning("Governance summary files are not available.")
        st.stop()

    if not recs_trend.empty:
        st.subheader("Priority Overview")
        show_cols = [c for c in [
            "priority_rank", "broad_theme", "count", "percentage", "avg_rating",
            "priority_level", "priority_score", "recent_90d_count", "recent_90d_ratio",
            "trend_status", "likely_cause", "stakeholder", "recommended_action"
        ] if c in recs_trend.columns]
        st.dataframe(recs_trend[show_cols], use_container_width=True)

        st.subheader("Top Action Priorities")
        top3 = recs_trend.sort_values("priority_rank").head(3)
        for _, row in top3.iterrows():
            with st.container(border=True):
                st.write(f"**{row['broad_theme']}**")
                st.write(f"Priority Level: **{row['priority_level']}** | Priority Score: **{row['priority_score']}**")
                st.write(f"Recent 90-Day Count: **{row.get('recent_90d_count', 0)}** | Trend: **{row.get('trend_status', '-')}**")
                st.write(f"Likely Cause: {row['likely_cause']}")
                st.write(f"Recommended Action: {row['recommended_action']}")

    st.subheader("Theme Detail")
    selectable = recs["broad_theme"].astype(str).tolist() if not recs.empty and "broad_theme" in recs.columns else gov["Complaint Theme"].astype(str).tolist()
    theme_name = st.selectbox("Select a governance theme", selectable)

    detail = get_governance_row(theme_name) or {}
    if detail:
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"**Priority Level:** {detail.get('priority_level', '-')}")
            st.write(f"**Priority Score:** {detail.get('priority_score', '-')}")
            st.write(f"**Total Complaints:** {detail.get('count', detail.get('Total Complaints', '-'))}")
            st.write(f"**Average Rating:** {detail.get('avg_rating', detail.get('Average Rating', '-'))}")
        with c2:
            st.write(f"**Recent 90-Day Count:** {detail.get('recent_90d_count', '-')}")
            ratio = detail.get("recent_90d_ratio", None)
            ratio_text = f"{round(float(ratio) * 100, 2)}%" if ratio is not None and pd.notna(ratio) else "-"
            st.write(f"**Recent 90-Day Share:** {ratio_text}")
            st.write(f"**Trend Status:** {detail.get('trend_status', '-')}")
            st.write(f"**Responsible Stakeholder:** {detail.get('stakeholder', detail.get('Responsible Stakeholder', '-'))}")

        st.write("**Likely Cause**")
        st.write(detail.get("likely_cause", detail.get("Likely Cause", "Not available")))
        st.write("**Recommended Action**")
        st.write(detail.get("recommended_action", detail.get("Recommended Action", "Not available")))
    else:
        st.info("No detailed governance row was found for this theme.")
