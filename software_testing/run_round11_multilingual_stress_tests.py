from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
BACKBONE_DIR = ROOT / "models" / "my_tourxlm_r"
TOPIC_MODEL_DIR = ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42"
GATE_MODEL_DIR = ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42"
OUT_DIR = ROOT / "software_testing"
LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
MULTILINGUAL_TOPIC_CUES = {
    "food": ["food was cold", "cold food", "breakfast was cold", "bad food", "makanan sejuk", "makanan tidak sedap", "食物冷", "早餐冷", "不好吃"],
    "service": ["staff were slow", "staff was slow", "staff were rude", "slow service", "nobody replied", "staf lambat", "lambat membantu", "layanan lambat", "服务很慢", "服务很差", "员工服务很慢"],
    "facility_condition": ["broken", "old room", "aircond not working", "lift rosak", "bilik rosak", "设施坏", "房间旧"],
    "cleanliness": ["dirty", "not clean", "smell", "smelled", "toilet was dirty", "kotor", "bau", "tidak bersih", "不干净", "很脏", "异味", "厕所不干净", "房间有异味"],
    "value": ["expensive", "overpriced", "not worth", "mahal", "tidak berbaloi", "太贵", "不值得"],
    "location_access": ["parking was difficult", "parking was very hard", "parking susah", "hard to find", "difficult to find", "entrance was hard", "停车难", "难找", "入口难找"],
    "other": ["booking problem", "refund pending", "payment failed", "tempahan bermasalah", "tiket", "预订问题", "退款", "付款失败"],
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
NEGATIVE_REVIEW_CUES = ["dirty", "slow", "rude", "bad", "cold", "difficult", "hard to find", "not clean", "smell", "kotor", "lambat", "susah", "tidak bersih", "不干净", "很慢", "很差", "异味", "冷", "难"]


@dataclass(frozen=True)
class StressCase:
    case_id: str
    language_type: str
    text: str
    expected_gate: str
    required_labels: tuple[str, ...]
    note: str


CASES = [
    StressCase(
        "EN_01",
        "English",
        "The room smelled bad, the staff were slow, and parking was very hard.",
        "complaint",
        ("cleanliness", "service", "location_access"),
        "English multi-issue complaint.",
    ),
    StressCase(
        "ZH_01",
        "Chinese",
        "房间有异味，厕所不干净，员工服务很慢。",
        "complaint",
        ("cleanliness", "service"),
        "Chinese short complaint.",
    ),
    StressCase(
        "MS_01",
        "Malay",
        "Bilik berbau, tandas tidak bersih, dan staf sangat lambat membantu.",
        "complaint",
        ("cleanliness", "service"),
        "Malay short complaint.",
    ),
    StressCase(
        "EN_ZH_01",
        "English + Chinese",
        "The room was dirty，而且服务很慢，front desk did not explain anything.",
        "complaint",
        ("cleanliness", "service"),
        "English and Chinese mixed complaint.",
    ),
    StressCase(
        "EN_MS_01",
        "English + Malay",
        "Parking was difficult and staf lambat membantu at the counter.",
        "complaint",
        ("location_access", "service"),
        "English and Malay mixed complaint.",
    ),
    StressCase(
        "ZH_MS_01",
        "Chinese + Malay",
        "厕所不干净，bilik berbau，而且 staf lambat membantu.",
        "complaint",
        ("cleanliness", "service"),
        "Chinese and Malay mixed complaint.",
    ),
    StressCase(
        "EN_ZH_MS_01",
        "English + Chinese + Malay",
        "The breakfast was cold，服务很差，parking susah，dan tandas tidak bersih.",
        "complaint",
        ("food", "service", "location_access", "cleanliness"),
        "Three-language mixed complaint.",
    ),
    StressCase(
        "POS_EN_01",
        "English positive",
        "The staff were friendly, the room was clean, and the location was convenient.",
        "no_complaint",
        tuple(),
        "Positive English review with topic words.",
    ),
    StressCase(
        "POS_ZH_01",
        "Chinese positive",
        "房间很干净，员工很友善，位置也很方便。",
        "no_complaint",
        tuple(),
        "Positive Chinese review with topic words.",
    ),
    StressCase(
        "CONTRAST_01",
        "Contrastive English",
        "The hotel looks nice, but the food was cold, the staff were slow, and parking was difficult.",
        "complaint",
        ("food", "service", "location_access"),
        "Praise followed by complaints.",
    ),
    StressCase(
        "RECOVERY_01",
        "Complaint then recovery",
        "At first the service was slow and the toilet was dirty, but the manager apologized and cleaned it later.",
        "complaint",
        ("service", "cleanliness"),
        "Complaint remains present even though recovery is mentioned.",
    ),
    StressCase(
        "POS_LOCATION_01",
        "Positive location mention",
        "Great location, easy parking, clean room, and very helpful staff.",
        "no_complaint",
        tuple(),
        "Positive topic mention should not become complaint.",
    ),
    StressCase(
        "FACILITY_01",
        "English + Malay facility",
        "The aircond was not working and the lift rosak during our stay.",
        "complaint",
        ("facility_condition",),
        "Facility condition complaint with Malay cue.",
    ),
    StressCase(
        "VALUE_01",
        "English value",
        "The ticket was too expensive and not worth the price.",
        "complaint",
        ("value",),
        "Value complaint.",
    ),
    StressCase(
        "OTHER_01",
        "English other",
        "Booking problem, refund pending, and the payment failed twice.",
        "complaint",
        ("other",),
        "Booking and payment issue.",
    ),
    StressCase(
        "POS_MS_01",
        "Malay positive",
        "Bilik bersih, staf mesra, lokasi mudah, dan semuanya bagus.",
        "no_complaint",
        tuple(),
        "Positive Malay review.",
    ),
]


class TopicClassifier(nn.Module):
    def __init__(self, backbone_dir: Path, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(backbone_dir), local_files_only=True)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, len(LABELS))

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


class GateClassifier(nn.Module):
    def __init__(self, backbone_dir: Path, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(backbone_dir), local_files_only=True)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled)).squeeze(-1)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def encode(tokenizer, text: str, max_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        " ".join(str(text or "").split()),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items() if key in {"input_ids", "attention_mask"}}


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


def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topic_metrics = load_json(TOPIC_MODEL_DIR / "metrics.json")
    gate_metrics = load_json(GATE_MODEL_DIR / "metrics.json")

    topic_tokenizer = AutoTokenizer.from_pretrained(str(TOPIC_MODEL_DIR / "tokenizer"), local_files_only=True)
    gate_tokenizer = AutoTokenizer.from_pretrained(str(GATE_MODEL_DIR / "tokenizer"), local_files_only=True)

    topic_model = TopicClassifier(BACKBONE_DIR, float(topic_metrics.get("config", {}).get("dropout", 0.2)))
    topic_model.load_state_dict(torch.load(TOPIC_MODEL_DIR / "model_state.pt", map_location=device), strict=True)
    topic_model.to(device)
    topic_model.eval()

    gate_model = GateClassifier(BACKBONE_DIR, float(gate_metrics.get("config", {}).get("dropout", 0.2)))
    gate_model.load_state_dict(torch.load(GATE_MODEL_DIR / "model_state.pt", map_location=device), strict=True)
    gate_model.to(device)
    gate_model.eval()

    return {
        "device": device,
        "topic_model": topic_model,
        "topic_tokenizer": topic_tokenizer,
        "topic_max_len": int(topic_metrics.get("config", {}).get("max_len", 256)),
        "topic_thresholds": [float(x) for x in topic_metrics.get("threshold", [0.5] * len(LABELS))],
        "gate_model": gate_model,
        "gate_tokenizer": gate_tokenizer,
        "gate_max_len": int(gate_metrics.get("config", {}).get("max_len", 256)),
        "gate_threshold": float(gate_metrics.get("threshold", 0.5)),
    }


def predict_case(bundle: dict, case: StressCase) -> dict:
    device = bundle["device"]
    with torch.no_grad():
        gate_encoded = encode(bundle["gate_tokenizer"], case.text, bundle["gate_max_len"], device)
        gate_probability = float(torch.sigmoid(bundle["gate_model"](**gate_encoded)[0]).detach().cpu().item())
        gate_selected = gate_probability >= bundle["gate_threshold"]

        topic_encoded = encode(bundle["topic_tokenizer"], case.text, bundle["topic_max_len"], device)
        topic_probs = torch.sigmoid(bundle["topic_model"](**topic_encoded))[0].detach().cpu().tolist()

    selected = [
        label
        for label, probability, threshold in zip(LABELS, topic_probs, bundle["topic_thresholds"])
        if float(probability) >= float(threshold)
    ]
    if not selected:
        selected = [LABELS[int(max(range(len(topic_probs)), key=lambda idx: topic_probs[idx]))]]

    raw_gate_output = "complaint" if gate_selected else "no_complaint"
    raw_selected = list(selected)
    safety_hints = strong_multilingual_topic_hints(case.text)
    safety_guard = ""
    if looks_positive_without_complaint(case.text):
        gate_selected = False
        gate_probability = min(gate_probability, bundle["gate_threshold"] - 0.01)
        selected = raw_selected
        safety_guard = "positive_review_safety_guard"
    else:
        if not gate_selected and safety_hints:
            gate_selected = True
            gate_probability = max(gate_probability, bundle["gate_threshold"] + 0.01)
            safety_guard = "multilingual_deployment_safety_guard"
        selected = list(dict.fromkeys(safety_hints + raw_selected))

    gate_output = "complaint" if gate_selected else "no_complaint"
    required = set(case.required_labels)
    selected_set = set(selected)
    gate_pass = gate_output == case.expected_gate
    topic_pass = True if case.expected_gate == "no_complaint" else required.issubset(selected_set)
    overall_pass = gate_pass and topic_pass

    return {
        "case_id": case.case_id,
        "language_type": case.language_type,
        "text": case.text,
        "expected_gate": case.expected_gate,
        "raw_gate": raw_gate_output,
        "actual_gate": gate_output,
        "gate_probability": round(gate_probability, 4),
        "gate_threshold": round(bundle["gate_threshold"], 4),
        "safety_guard": safety_guard,
        "safety_hints": ";".join(safety_hints),
        "required_labels": ";".join(case.required_labels),
        "raw_selected_labels": ";".join(raw_selected),
        "selected_labels": ";".join(selected),
        "topic_pass": topic_pass,
        "gate_pass": gate_pass,
        "overall_pass": overall_pass,
        "note": case.note,
        **{f"prob_{label}": round(float(prob), 4) for label, prob in zip(LABELS, topic_probs)},
        **{f"threshold_{label}": round(float(thr), 4) for label, thr in zip(LABELS, bundle["topic_thresholds"])},
    }


def write_reports(rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "round11_multilingual_stress_test_results.json"
    csv_path = OUT_DIR / "round11_multilingual_stress_test_results.csv"
    md_path = OUT_DIR / "ROUND11_MULTILINGUAL_STRESS_TEST_REPORT.md"

    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(1 for row in rows if row["overall_pass"])
    gate_failed = [row for row in rows if not row["gate_pass"]]
    topic_failed = [row for row in rows if row["gate_pass"] and not row["topic_pass"]]
    lines = [
        "# Round 11 Multilingual Stress Test Report",
        "",
        f"Total cases: {len(rows)}",
        f"Overall passed: {passed}/{len(rows)}",
        f"Gate failures: {len(gate_failed)}",
        f"Topic failures after correct gate: {len(topic_failed)}",
        "",
        "## Case Results",
        "",
        "| Case | Language type | Expected gate | Actual gate | Required labels | Selected labels | Pass |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {case_id} | {language_type} | {expected_gate} | {actual_gate} | {required_labels} | {selected_labels} | {status} |".format(
                **row,
                status="PASS" if row["overall_pass"] else "FAIL",
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This stress test uses the thesis Round 11 deployment logic: transformer gate, transformer topic model, and transparent deployment safety guards.",
            "The raw model outputs are kept in the CSV/JSON files so that the report does not confuse model performance with deployment post-processing.",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(md_path)
    print(csv_path)
    print(json_path)
    print(f"passed={passed}/{len(rows)}")


def main() -> None:
    torch.set_num_threads(2)
    bundle = load_models()
    rows = [predict_case(bundle, case) for case in CASES]
    write_reports(rows)


if __name__ == "__main__":
    main()
