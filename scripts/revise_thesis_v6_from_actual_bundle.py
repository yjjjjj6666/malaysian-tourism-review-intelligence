from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph


SRC = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_v5_2026-04-20.docx")
OUT = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_v6_2026-04-20.docx")


def delete_paragraph(paragraph):
    p = paragraph._element
    p.getparent().remove(p)
    paragraph._p = paragraph._element = None


def insert_paragraph_after(paragraph, text="", style=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style is not None:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def find_paragraph(doc, exact_text, start=0):
    for idx in range(start, len(doc.paragraphs)):
        if doc.paragraphs[idx].text.strip() == exact_text:
            return idx, doc.paragraphs[idx]
    raise ValueError(f"Paragraph not found: {exact_text}")


def replace_exact_paragraph(doc, old_text, new_text, start=0):
    idx, para = find_paragraph(doc, old_text, start=start)
    para.text = new_text
    return idx


def replace_block(doc, start_heading, end_heading, new_paragraphs):
    start_idx, start_para = find_paragraph(doc, start_heading)
    end_idx, _ = find_paragraph(doc, end_heading, start=start_idx + 1)

    body_paragraphs = doc.paragraphs[start_idx + 1 : end_idx]
    body_style = body_paragraphs[0].style if body_paragraphs else None
    for para in body_paragraphs:
        delete_paragraph(para)

    cursor = start_para
    for text in new_paragraphs:
        cursor = insert_paragraph_after(cursor, text=text, style=body_style)


doc = Document(SRC)


abstract_v5 = (
    "Malaysia receives a large volume of tourism reviews written in English, Chinese, Malay, "
    "and code-mixed text, yet most tourism NLP studies still focus on cleaner English-only "
    "settings. This study investigates two linked NLP tasks on a corpus of 21,532 reviews "
    "collected from Google Play, Tripadvisor, and Google Reviews: multilingual sentiment "
    "analysis and complaint topic identification. For the main sentiment task, four models are "
    "compared under the same train, validation, and test split: TF-IDF with LinearSVC, TF-IDF "
    "with MultinomialNB, multilingual BERT (mBERT), and XLM-RoBERTa (XLM-R). TF-IDF with "
    "LinearSVC is treated as the primary classical baseline, while plain review-level mBERT "
    "becomes the selected transformer backbone because it achieves the strongest held-out "
    "macro-F1 (0.7668) and neutral-class F1 (0.4271) together with 0.9291 accuracy. "
    "Language-specific analysis shows that the overall ranking does not transfer uniformly "
    "across English, Chinese, Malay, and mixed-language subsets. Targeted enhancement studies "
    "on the selected mBERT backbone do not produce a single universal improvement: a "
    "lightweight local contrast-aware blend gives the strongest macro-F1 and neutral-class F1 "
    "in the current pipeline (0.7677 and 0.4293), whereas exact neutral-aware focal-loss "
    "continuation raises accuracy to 0.9382 but reduces macro-F1 and neutral sensitivity. "
    "Beyond polarity classification, the study adds a complaint-state layer and a complaint "
    "topic identification layer to convert complaint-related reviews into more actionable "
    "categories. Complaint-state evaluation on 90 manually reviewed cases reaches 0.9222 "
    "accuracy and 0.9211 macro-F1, while the complaint topic identification layer currently "
    "shows moderate prototype-level performance (0.5335 macro-F1 on a 48-case manual "
    "spot-check) and is reported with transparent limitations. The analytical outputs are "
    "integrated into a tested research prototype built on SQLite and interactive dashboard "
    "components, with 40 out of 40 software tests passing. The contribution of the study lies "
    "in a controlled comparative benchmark, language-specific and neutral-class error analysis, "
    "a transparent extension from sentiment to complaint-focused review intelligence, and a "
    "reproducible applied NLP prototype rather than a claim of a novel model architecture."
)
abstract_v6 = (
    "Malaysia receives a large volume of tourism reviews written in English, Chinese, Malay, "
    "and code-mixed text, yet many tourism NLP studies still rely on cleaner single-language "
    "settings. This study investigates two linked tasks on a corpus of 21,532 reviews "
    "collected from Google Play, Tripadvisor, and Google Reviews: multilingual sentiment "
    "analysis and complaint-oriented review routing. For the main sentiment task, four models "
    "are compared under the same train, validation, and test split: TF-IDF with LinearSVC, "
    "TF-IDF with MultinomialNB, multilingual BERT (mBERT), and XLM-RoBERTa (XLM-R). TF-IDF "
    "with LinearSVC serves as the primary classical baseline, while XLM-R achieves the "
    "strongest held-out test performance with 0.9322 accuracy, 0.7033 macro-F1, and 0.2209 "
    "neutral-class F1. mBERT remains competitive overall and is strongest on the mixed-language "
    "test subset, but it does not surpass XLM-R on the full held-out test set in this run. "
    "The benchmark therefore supports a comparative applied contribution rather than a claim of "
    "model innovation. Beyond polarity classification, the study adds two supervised "
    "complaint-focused baselines trained on reviewed annotation packs. A three-class "
    "complaint-state classifier trained on 540 reviewed rows reaches 0.6944 accuracy and "
    "0.6948 macro-F1, while an eight-class complaint-topic routing classifier trained on 881 "
    "reviewed rows reaches 0.7006 accuracy and 0.6869 macro-F1. Language-specific analysis "
    "shows that transformer gains are real but uneven across English, Chinese, Malay, and "
    "mixed-language subsets, and neutral detection remains difficult for all four sentiment "
    "models. The contribution of the study therefore lies in a controlled multilingual "
    "benchmark with explicit baselines, language-specific error analysis, complaint-focused "
    "downstream baselines, and a reproducible research prototype, not in proposing a new model "
    "architecture."
)
replace_exact_paragraph(doc, abstract_v5, abstract_v6)

replace_exact_paragraph(
    doc,
    "Keywords: multilingual sentiment analysis, complaint topic identification, Malaysian tourism reviews, mBERT, error analysis, research prototype",
    "Keywords: multilingual sentiment analysis, complaint topic identification, Malaysian tourism reviews, XLM-R, baseline comparison, research prototype",
)

replace_block(
    doc,
    "1.3 Problem Statement",
    "1.4 Research Questions",
    [
        "Four linked problems motivate this study and define its scope.",
        "The first problem is multilingual and code-mixed input. Malaysian tourism reviews contain English, Chinese, Malay, and mixed-language text, often within the same operational environment. Conclusions from cleaner English-only corpora therefore cannot be transferred directly.",
        "The second problem is that overall accuracy alone is not enough. The sentiment labels are imbalanced, and the neutral class is both the smallest and one of the most practically important classes. A model can appear strong overall while still failing on neutral or mixed-polarity cases.",
        "The third problem is that sentiment labels alone are not sufficiently actionable. Negative polarity does not directly reveal whether the underlying issue concerns booking, refunds, support quality, pricing, technical failure, fraud risk, or service delivery. Complaint-focused routing is therefore needed if review mining is to support practical follow-up.",
        "The fourth problem is methodological transparency. If the study does not report clear baselines, reviewed downstream annotation sets, and a reproducible pipeline, then later claims about model usefulness or publishability become weak. This study therefore emphasizes explicit baselines, bounded downstream tasks, and reproducible integration rather than a claim of a new architecture.",
    ],
)

replace_block(
    doc,
    "1.4 Research Questions",
    "1.5 Research Objectives",
    [
        "This study addresses four research questions.",
        "RQ1. How do classical TF-IDF baselines and multilingual transformer models compare on three-class sentiment classification for Malaysian tourism reviews under the same experimental conditions?",
        "RQ2. How does sentiment performance vary across English, Chinese, Malay, and code-mixed reviews, and what failure patterns remain most difficult, especially for the neutral class?",
        "RQ3. How effectively can a supervised complaint-state classifier distinguish general opinion, complaint, and unresolved or escalated cases from reviewed tourism review data?",
        "RQ4. How effectively can complaint-related reviews be routed into broad complaint-topic categories, and how can the sentiment and complaint outputs be integrated into a reproducible research prototype?",
    ],
)

replace_block(
    doc,
    "1.5 Research Objectives",
    "1.6 Scope of Study",
    [
        "Four research objectives correspond to the four research questions.",
        "RO1. To build and preprocess a multilingual Malaysian tourism review dataset from three public platforms and establish a controlled benchmark for three-class sentiment classification.",
        "RO2. To compare classical and transformer-based sentiment models under the same train, validation, and test split and report overall, language-specific, and neutral-class performance.",
        "RO3. To construct and evaluate a reviewed complaint-state classification baseline for complaint-focused review interpretation.",
        "RO4. To construct and evaluate a reviewed complaint-topic routing baseline and integrate the sentiment and complaint outputs into a tested research prototype.",
    ],
)

replace_block(
    doc,
    "1.6 Scope of Study",
    "1.7 Significance of Study",
    [
        "This study analyzes public text reviews about Malaysian tourism services collected from Google Play, Tripadvisor, and Google Reviews. The corpus contains 21,532 reviews, including English, Chinese, Malay, mixed-language, and a small residual unknown-or-other group. The study works with text only; images, audio, and network propagation data are excluded.",
        "The primary task is three-class sentiment classification with positive, neutral, and negative labels. Four sentiment models are compared: TF-IDF with LinearSVC, TF-IDF with MultinomialNB, XLM-R, and mBERT. Two downstream complaint tasks are then evaluated on reviewed annotation packs: complaint-state classification and eight-class complaint-topic routing. The complaint-state baseline uses word- and character-level TF-IDF features with balanced logistic regression, while the topic-routing baseline uses word- and character-level TF-IDF features with balanced LinearSVC. The implementation is a research prototype built on a local SQLite-based workflow rather than a production deployment.",
    ],
)

replace_block(
    doc,
    "1.7 Significance of Study",
    "Chapter 2: Literature Review",
    [
        "This study contributes to multilingual NLP by providing a controlled comparison between explicit classical baselines and multilingual transformers on a Malaysian tourism dataset containing English, Chinese, Malay, and code-mixed reviews. It also reports language-specific and neutral-class behavior instead of relying on one overall score.",
        "This study contributes to tourism complaint analytics by extending polarity classification toward complaint-state interpretation and complaint-topic routing using reviewed downstream datasets. The work does not claim a novel model architecture; instead, it contributes a transparent applied benchmark and bounded complaint-analysis baselines with clearly stated limits.",
        "This study also contributes to applied AI system design by integrating the analytical layers into a reproducible research prototype. The prototype increases inspection and reusability, but the core academic claim remains the comparative NLP evidence rather than engineering alone.",
    ],
)

replace_block(
    doc,
    "2.9 Research Gap",
    "Chapter 3: Research Methodology",
    [
        "The literature reviewed in this chapter shows clear progress in tourism review mining, multilingual sentiment analysis, transformer modeling, and topic discovery. However, four gaps remain and define the contribution of this study.",
        "The first gap is multilingual domain realism. Many tourism sentiment studies still rely on English-only or cleaner benchmark data, while Malaysian tourism reviews contain English, Chinese, Malay, and code-mixed input within the same review environment.",
        "The second gap is insufficient baseline transparency. Some studies emphasize transformer scores without establishing clear classical reference points, which makes it harder to judge whether contextual models provide meaningful gains on the target corpus.",
        "The third gap concerns complaint-focused supervision. Prior work often stops at sentiment labels or unsupervised themes without building reviewed downstream complaint-state and complaint-topic benchmarks that can be reused and evaluated directly.",
        "The fourth gap is reproducibility at the applied-system level. Many studies report final scores but do not connect data preparation, benchmarking, complaint interpretation, and prototype integration in one inspectable pipeline. This study addresses these gaps through a controlled sentiment benchmark, explicit baseline reporting, reviewed downstream classifiers, and a reproducible research workflow.",
    ],
)

replace_block(
    doc,
    "3.1 Research Design",
    "3.2 Data Collection and Sources",
    [
        "This study follows a two-stage NLP design supported by a software-engineering prototype. The first stage is multilingual sentiment benchmarking across the full review corpus. The second stage is complaint-focused review routing through complaint-state classification and complaint-topic classification on reviewed annotation packs. The prototype layer is included to demonstrate practical integration, but it is not treated as a separate predictive research contribution.",
        "The empirical design for sentiment modeling is controlled and comparative. TF-IDF with LinearSVC serves as the primary classical baseline, TF-IDF with MultinomialNB is retained as an additional classical reference, and XLM-R and mBERT are evaluated as multilingual transformer competitors. All four models use the same train, validation, and test split and the same evaluation metrics.",
        "The empirical design for complaint analysis is also explicit. Complaint-state classification is trained as a standalone supervised three-class task on a reviewed annotation pack, and complaint-topic routing is trained as a standalone supervised eight-class task on a separate reviewed annotation pack. This design avoids overstating downstream evidence and keeps the second-stage claims clearly bounded.",
    ],
)

replace_block(
    doc,
    "3.3 Data Preprocessing",
    "3.4 Sentiment Classification Models",
    [
        "The preprocessing pipeline converts raw reviews from three differently formatted sources into a single consistent schema. Text cleaning removes malformed symbols, broken URLs, HTML noise, and other non-linguistic characters while preserving meaningful English, Chinese, Malay, and code-mixed content. Duplicate review detection prevents repeated entries and reduces the risk of leakage across the train, validation, and test split. Language tagging assigns a primary language label to each review. For sentiment modeling, label preparation maps one- and two-star reviews to negative, three-star reviews to neutral, and four- and five-star reviews to positive.",
        "The labeled sentiment dataset is split into 14,798 training samples, 3,171 validation samples, and 3,172 test samples. The training distribution is 9,942 positive, 4,343 negative, and 513 neutral reviews. This imbalance is the main reason macro-F1 is treated as the primary metric instead of accuracy alone.",
        "The downstream complaint tasks use smaller reviewed annotation packs. The complaint-state pack contains 540 reviewed rows and is split into 432 training rows and 108 test rows. The complaint-topic pack contains 881 reviewed rows and is split into 704 training rows and 177 test rows after filtering to labels with at least two reviewed examples. These downstream tasks therefore provide supervised evidence, but on much smaller reviewed datasets than the main sentiment benchmark.",
    ],
)

replace_block(
    doc,
    "3.4 Sentiment Classification Models",
    "3.5 Complaint-State Layer",
    [
        "3.4.1 Traditional Baseline Models",
        "Two classical models are included. TF-IDF with LinearSVC is the primary classical baseline because it is the strongest non-transformer model and provides the clearest reference point for judging contextual transformer gains. TF-IDF with MultinomialNB is retained as a weaker classical reference so that the study captures a broader range of bag-of-words behavior. On the held-out test set, LinearSVC reaches 0.8774 accuracy, 0.6384 macro-F1, and 0.1467 neutral-class F1, while MultinomialNB reaches 0.8657 accuracy, 0.5701 macro-F1, and 0.0000 neutral-class F1.",
        "3.4.2 Multilingual Transformer Models",
        "Two multilingual transformer models are compared. XLM-R is pre-trained on large multilingual web-scale data, while mBERT is pre-trained on multilingual Wikipedia corpora. Both models are fine-tuned for three-class sentiment classification under the same split and evaluation protocol. On the held-out test set, XLM-R reaches 0.9322 accuracy, 0.7033 macro-F1, and 0.2209 neutral-class F1, while mBERT reaches 0.9196 accuracy, 0.6934 macro-F1, and 0.2162 neutral-class F1.",
        "3.4.3 Interpretation of the Comparative Benchmark",
        "The sentiment contribution of this thesis is comparative rather than architectural. In the current controlled run, XLM-R is the strongest overall held-out sentiment model, while mBERT remains competitive and performs best on the mixed-language test subset. The benchmark therefore supports a defensible model-selection discussion with explicit baselines, but it does not support a claim that a newly modified sentiment architecture was proposed or proven superior.",
    ],
)

replace_block(
    doc,
    "3.5 Complaint-State Layer",
    "3.6 Complaint Topic Identification and Theme Routing",
    [
        "The complaint-state layer is implemented as a standalone supervised classifier trained from a reviewed annotation pack rather than as a rule-only extension. It distinguishes among three labels: general opinion, complaint, and unresolved or escalated. This task is designed to answer how serious or unresolved a review appears once it moves beyond general sentiment polarity.",
        "The reviewed complaint-state dataset contains 540 rows. After stratified splitting, 432 rows are used for training and 108 rows are used for testing. The model uses a feature union of word-level TF-IDF n-grams and character-level TF-IDF n-grams, followed by balanced logistic regression. This design is intentionally transparent and lightweight so that the complaint-state results can be interpreted as a supervised baseline rather than a black-box downstream claim.",
        "Because the reviewed sample remains modest, the complaint-state layer should be interpreted as supervised feasibility evidence with explicit label definitions, not as a final production-grade classifier.",
    ],
)

replace_block(
    doc,
    "3.6 Complaint Topic Identification and Theme Routing",
    "3.7 Time Intelligence and Governance Layer",
    [
        "The second complaint-focused task is complaint topic identification, implemented here as supervised broad-theme routing. Complaint-related reviews are assigned to one of eight operational categories: Booking, Refund, and Reservation problems; Cleanliness, Environment, and Facility problems; Customer support and Complaint handling problems; Food quality and Dining problems; Pricing, Hidden charge, and Overpricing problems; Scam, Fake listing, and Trust problems; Service quality and Staff attitude problems; and Technical, App, and Payment problems.",
        "The reviewed topic-routing dataset contains 881 rows after filtering to labels with at least two reviewed examples. A stratified split yields 704 training rows and 177 test rows. The model uses a feature union of word-level TF-IDF n-grams and character-level TF-IDF n-grams, followed by balanced LinearSVC. This is an explicit supervised baseline, not an unsupervised topic-discovery claim.",
        "The language distribution of the reviewed theme dataset is uneven, with the majority of labeled rows in English. For this reason, the theme-routing results should be interpreted as a useful supervised baseline for complaint categorization, but not yet as a fully balanced multilingual topic benchmark.",
    ],
)

replace_block(
    doc,
    "3.8 Evaluation Strategy",
    "Chapter 4: Results, Discussion and Contributions",
    [
        "Sentiment classification is evaluated using accuracy, macro-F1, weighted F1, and per-class F1 for all three classes. Macro-F1 is treated as the primary metric because it gives equal weight to positive, neutral, and negative outcomes despite strong class imbalance. Neutral-class F1 is reported separately because the neutral class is both the smallest class and one of the most operationally important early-warning classes. Language-specific results are reported for English, Chinese, Malay, and mixed-language subsets.",
        "The complaint-state and complaint-topic tasks are evaluated as supervised held-out test problems on reviewed annotation packs. Complaint-state reports accuracy, macro-F1, weighted F1, and class-wise behavior for three labels. Complaint-topic routing reports the same metrics for eight broad complaint categories. These results are more defensible than a small ad hoc spot-check, but their scope remains bounded by the size and language distribution of the reviewed downstream datasets.",
        "The prototype layer is evaluated primarily for integration and inspectability rather than for a separate predictive metric. It demonstrates how sentiment and complaint outputs can be stored, surfaced, and reused, but the main academic evidence in this thesis remains the controlled benchmark and reviewed downstream classifiers.",
    ],
)

replace_block(
    doc,
    "4.1 Overall and Language-Specific Sentiment Results",
    "4.2 Complaint-State Extension Results",
    [
        "The primary task in this study is multilingual sentiment classification. The four-model comparison establishes both the classical baselines and the transformer ranking under the same held-out setting. XLM-R is the strongest overall model on the test set, with 0.9322 accuracy, 0.7033 macro-F1, and 0.2209 neutral-class F1. mBERT is the second-strongest model overall, with 0.9196 accuracy, 0.6934 macro-F1, and 0.2162 neutral-class F1. Among the classical models, TF-IDF with LinearSVC is the strongest baseline at 0.6384 macro-F1, while TF-IDF with MultinomialNB reaches 0.5701 macro-F1.",
        "The language-specific view shows that the overall ranking does not remain identical across subsets. On the held-out test set, XLM-R is strongest on English, Malay, and marginally Chinese macro-F1, while mBERT is strongest on the mixed-language subset. This means that model selection depends not only on one aggregate score, but also on the actual language composition of the deployment corpus.",
        "The neutral class remains the hardest part of the sentiment task. Neutral-class F1 is 0.2209 for XLM-R, 0.2162 for mBERT, 0.1467 for TF-IDF with LinearSVC, and 0.0000 for TF-IDF with MultinomialNB. These results confirm that transformer models are necessary in this setting, but they also show that neutral and mixed-polarity reviews remain unresolved difficulties even after moving beyond classical baselines.",
    ],
)

replace_block(
    doc,
    "4.2 Complaint-State Extension Results",
    "4.3 Complaint Topic Identification Results",
    [
        "The complaint-state layer is a supervised downstream baseline rather than a heuristic-only extension. It is trained on 540 reviewed rows and evaluated on a held-out test set of 108 rows. The model achieves 0.6944 accuracy, 0.6948 macro-F1, and 0.6967 weighted F1.",
        "Class-wise behavior shows that the complaint-state task is feasible but not solved. The general-opinion class reaches an F1-score of 0.7302, the complaint class reaches 0.6567, and the unresolved or escalated class reaches 0.6977. The remaining error indicates that complaint intensity and escalation cues are still difficult to separate cleanly in short tourism reviews.",
        "These results are useful because they are based on a supervised reviewed dataset, but they should still be reported honestly as moderate baseline performance rather than a near-complete downstream solution.",
    ],
)

replace_block(
    doc,
    "4.3 Complaint Topic Identification Results",
    "4.4 Time Intelligence and Governance Extensions",
    [
        "The complaint topic identification layer is implemented as supervised broad-theme routing over eight complaint categories. The reviewed dataset contains 881 rows, of which 704 are used for training and 177 are used for testing. The classifier achieves 0.7006 accuracy, 0.6869 macro-F1, and 0.6983 weighted F1.",
        "Performance varies across themes. Food quality and dining problems reach the strongest class F1-score at 0.8980, followed by scam or trust problems at 0.7857 and booking or refund problems at 0.7368. Weaker classes include customer-support problems at 0.5769 and technical or app problems at 0.6122. This pattern suggests that more lexically distinctive themes are easier to route, while overlapping service-process complaints remain harder.",
        "The reviewed theme dataset is also heavily imbalanced by language, with most labeled rows in English. For this reason, the complaint-topic results should be interpreted as a strong classical supervised baseline for reviewed routing, but not yet as a fully balanced multilingual topic benchmark suitable for an overstated journal claim.",
    ],
)

replace_block(
    doc,
    "4.8 Discussion",
    "4.9 Interim Conclusion",
    [
        "The results support five main conclusions. First, multilingual transformers clearly outperform the classical TF-IDF baselines on the main sentiment task. In the current controlled run, XLM-R is the strongest overall held-out sentiment model, while TF-IDF with LinearSVC remains the strongest classical baseline.",
        "Second, baseline reporting materially changes the strength of the thesis. Because the classical baselines are explicitly included, the transformer gains can be defended quantitatively instead of being asserted without reference points.",
        "Third, language-specific behavior is uneven. XLM-R is strongest overall, but mBERT performs best on the mixed-language test subset, and the neutral class remains weak for every model. The thesis should therefore avoid any claim that one multilingual model solves all language conditions equally well.",
        "Fourth, the two complaint-focused downstream tasks are meaningful but still moderate baselines. Complaint-state and complaint-topic routing both show usable supervised performance, yet neither result is strong enough to be written as a fully mature downstream solution. For publication-level ambition, these sections need stronger labeled data, stronger baselines, or transformer-based downstream comparisons.",
        "Fifth, the software-engineering prototype adds integration value and helps connect NLP outputs to practical monitoring. However, engineering integration does not replace methodological contribution. The defensible academic claim of the current thesis is an applied comparative benchmark with reviewed downstream baselines, not a novel model-improvement paper.",
    ],
)

replace_block(
    doc,
    "4.9 Interim Conclusion",
    "4.10 Contributions",
    [
        "This study forms a coherent research chain centered on multilingual sentiment analysis and complaint-focused review interpretation. The evidence is strongest for the controlled sentiment benchmark, where XLM-R achieves the best held-out overall result and the classical baselines establish a clear comparison frame.",
        "The complaint-state and complaint-topic components extend the study beyond polarity prediction and show that complaint-oriented review routing is feasible on reviewed tourism data. At the same time, the current downstream evidence remains baseline-level and should be claimed with discipline.",
        "Taken together, the work now supports a defensible applied thesis contribution: multilingual sentiment benchmarking with explicit baselines, language-specific error analysis, supervised complaint-routing baselines, and a reproducible prototype that demonstrates integration without overstating novelty.",
    ],
)

replace_block(
    doc,
    "4.10 Contributions",
    "Chapter 5: Work Plan and Timeline",
    [
        "This study makes six contributions.",
        "The first contribution is a multilingual Malaysian tourism review corpus of 21,532 reviews covering English, Chinese, Malay, and code-mixed text from three public platforms. This creates a realistic applied benchmark for tourism NLP.",
        "The second contribution is a controlled four-model sentiment benchmark conducted under identical experimental conditions. TF-IDF with LinearSVC is established as the primary classical baseline, and XLM-R is identified as the strongest held-out overall transformer model for this specific dataset.",
        "The third contribution is a language-specific and neutral-class analysis showing that overall ranking does not fully capture model behavior across English, Chinese, Malay, and mixed-language subsets. This makes the study more informative than a single aggregate score.",
        "The fourth contribution is a reviewed complaint-state classification baseline using word- and character-level TF-IDF features with balanced logistic regression. This provides a supervised downstream benchmark beyond simple polarity classification.",
        "The fifth contribution is a reviewed eight-class complaint-topic routing baseline using word- and character-level TF-IDF features with balanced LinearSVC. This offers a transparent complaint categorization benchmark while also revealing the current downstream limits.",
        "The sixth contribution is a reproducible research prototype that integrates sentiment outputs, complaint routing outputs, and analytical storage for later inspection and extension. This supports practical reuse, although it is secondary to the core comparative NLP contribution.",
    ],
)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(str(OUT))
