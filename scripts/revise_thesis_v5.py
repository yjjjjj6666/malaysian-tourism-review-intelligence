from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph


SRC = Path(r"D:\tmp\thesis_review\YANG_JIONG_P1_sentiment_first_v4_2026-04-19.docx")
OUT = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_v5_2026-04-20.docx")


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


title_old = (
    "Multilingual Sentiment Analysis of Malaysian Tourism Reviews: Model Comparison, "
    "Language-Specific Evaluation, and Downstream Review Intelligence Extensions"
)
title_new = (
    "Multilingual Sentiment Analysis and Complaint Topic Identification in Malaysian "
    "Tourism Reviews: Comparative Modeling, Error Analysis, and Research Prototype"
)
replace_exact_paragraph(doc, title_old, title_new)

abstract_old = (
    "Malaysia receives a large volume of tourism reviews on public platforms, and these "
    "reviews are written in English, Chinese, Malay, and mixed-language text. This proposal "
    "takes multilingual sentiment analysis as the main task and studies how it can support "
    "later review intelligence layers. The dataset contains 21,532 reviews from Google Play, "
    "Tripadvisor, and Google Reviews. The study compares four sentiment models under the same "
    "train, validation, and test split: TF-IDF with LinearSVC, TF-IDF with MultinomialNB, "
    "multilingual BERT (mBERT), and XLM-RoBERTa (XLM-R). The four-model comparison identifies "
    "plain review-level mBERT as the strongest sentiment backbone, with a held-out test "
    "accuracy of 0.9291, a macro-F1 of 0.7668, and a neutral-class F1 of 0.4271. The "
    "language-specific results are more mixed. mBERT is strongest on the dominant English "
    "subset, while XLM-R remains competitive on some smaller Chinese, Malay, and mixed-language "
    "subsets. The later enhancement program adds four more findings. First, simple "
    "language-balanced retraining does not materially improve the traditional baselines. "
    "Second, direct clause-level replacement weakens mBERT instead of improving it. Third, a "
    "lightweight local contrast-aware blend gives the strongest macro-F1 and neutral-class F1 "
    "in the current pipeline, reaching 0.7677 and 0.4293 on the held-out test set. Fourth, an "
    "exact neutral-aware focal-loss continuation on the selected backbone raises overall test "
    "accuracy to 0.9382, but lowers macro-F1 to 0.7545 and neutral-class F1 to 0.3704. These "
    "results show that the sentiment layer now has a real enhancement study, but different "
    "enhancements favor different targets. The proposal then extends the sentiment pipeline "
    "through complaint-state analysis, theme routing, time-aware monitoring, and "
    "governance-oriented support. The complaint-state layer reaches an accuracy of 0.9222 and "
    "a macro-F1 of 0.9211 on a manually reviewed sample of 90 cases. The prototype also "
    "includes a SQLite database, interactive dashboard pages, and a software testing package "
    "with 40 tests run and 40 passed. These current results show that multilingual sentiment "
    "analysis is the core task in this study, while the downstream layers increase its "
    "practical value for tourism review monitoring and service follow-up."
)
abstract_new = (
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
replace_exact_paragraph(doc, abstract_old, abstract_new)
replace_exact_paragraph(
    doc,
    "Keywords: multilingual sentiment analysis, Malaysian tourism reviews, mBERT, neutral-class analysis, complaint-state extension",
    "Keywords: multilingual sentiment analysis, complaint topic identification, Malaysian tourism reviews, mBERT, error analysis, research prototype",
)

replace_block(
    doc,
    "1.3 Problem Statement",
    "1.4 Research Questions",
    [
        "Four linked problems motivate this study and explain why Malaysian tourism reviews remain difficult to analyze with standard NLP workflows.",
        "The first problem is multilingual and code-mixed input. Malaysian tourism reviews are written in English, Chinese, Malay, and mixed-language text, sometimes within the same review. Methods designed for single-language settings lose contextual information in this environment, and benchmark conclusions from English-only corpora cannot be assumed to transfer directly.",
        "The second problem is that overall sentiment accuracy alone is not enough. Tourism review data are strongly imbalanced, with neutral reviews forming the smallest but often most operationally important class. A model can achieve high overall accuracy while still missing mixed-polarity and early-warning reviews, which makes language-specific evaluation and neutral-class analysis necessary.",
        "The third problem is the gap between sentiment labels and actionable complaint understanding. A negative review does not by itself reveal whether the underlying issue concerns booking, refunds, service quality, technical failures, or trust problems. Complaint topic identification is therefore needed if review mining is to support practical follow-up rather than stop at polarity labels.",
        "The fourth problem is that many studies end at model scores and do not provide a reproducible applied pipeline. For this domain, the analytical value of sentiment and complaint outputs increases when they are connected to a transparent research prototype that can be tested, inspected, and extended. This study addresses the first three problems as NLP research tasks and treats the prototype as the engineering layer that verifies practical integration."
    ],
)

replace_block(
    doc,
    "1.4 Research Questions",
    "1.5 Research Objectives",
    [
        "This study addresses four research questions.",
        "RQ1. How do classical TF-IDF baselines and multilingual transformer models compare on three-class sentiment classification for Malaysian tourism reviews when all models are evaluated under the same experimental conditions?",
        "RQ2. How does sentiment performance vary across English, Chinese, Malay, and code-mixed reviews, and what error patterns remain most difficult, especially for neutral and mixed-polarity cases?",
        "RQ3. Can targeted interventions on the selected mBERT backbone improve multilingual sentiment performance, or do they mainly create trade-offs between accuracy, macro-F1, and neutral sensitivity?",
        "RQ4. How effectively can complaint-related reviews be transformed into actionable complaint-state and complaint topic outputs, and how can these outputs be integrated into a reproducible research prototype for tourism review monitoring?",
    ],
)

replace_block(
    doc,
    "1.5 Research Objectives",
    "1.6 Scope of Study",
    [
        "Four research objectives correspond to the four research questions.",
        "RO1. To build and preprocess a multilingual Malaysian tourism review dataset from three public platforms and to establish a controlled benchmark for sentiment classification.",
        "RO2. To compare classical and transformer-based sentiment models under the same train, validation, and test split, and to report overall, language-specific, and neutral-class performance.",
        "RO3. To analyze key multilingual sentiment error patterns and to evaluate targeted enhancement strategies on the selected mBERT backbone.",
        "RO4. To design and evaluate complaint-state interpretation and complaint topic identification layers, and to integrate these outputs into a tested research prototype for practical review analysis.",
    ],
)

replace_block(
    doc,
    "1.6 Scope of Study",
    "1.7 Significance of Study",
    [
        "This study analyzes public text reviews about Malaysian tourism services collected from Google Play, Tripadvisor, and Google Reviews. The corpus contains 21,532 reviews, including English, Chinese, Malay, mixed-language, and a small residual unknown-or-other group. The study works with text only; images, audio, and social-network propagation data are excluded.",
        "The primary task is three-class sentiment classification with positive, neutral, and negative labels. The second task is complaint-focused interpretation, consisting of complaint-state labeling and complaint topic identification for complaint-related reviews. Four sentiment models are compared: TF-IDF with LinearSVC, TF-IDF with MultinomialNB, XLM-R, and mBERT. The complaint topic layer uses a hybrid routing design informed by BERTopic-based discovery and semantic reranking, and its current evaluation should be interpreted as prototype-level evidence rather than a full supervised benchmark. The implementation is a research prototype built on a local SQLite database rather than a production deployment.",
    ],
)

replace_block(
    doc,
    "1.7 Significance of Study",
    "Chapter 2: Literature Review",
    [
        "This study contributes to multilingual NLP by providing a controlled comparison between classical baselines and multilingual transformers on a real Malaysian tourism dataset containing English, Chinese, Malay, and code-mixed reviews. It also reports language-specific and neutral-class behavior instead of relying only on a single overall score.",
        "This study contributes to tourism complaint analytics by showing how sentiment outputs can be extended into complaint-state interpretation and complaint topic identification. The work does not claim a novel model architecture; instead, it contributes a transparent applied benchmark, targeted enhancement analysis, and a bounded complaint-analysis pipeline with explicit limitations.",
        "This study also contributes to applied AI system design by integrating the analytical layers into a tested research prototype. The prototype includes a SQLite data layer, dashboard pages, manual evaluation evidence, and a software testing package, which together improve reproducibility and practical verification.",
    ],
)

replace_block(
    doc,
    "2.9 Research Gap",
    "Chapter 3: Research Methodology",
    [
        "The literature reviewed in this chapter shows clear progress in tourism review mining, multilingual sentiment analysis, transformer modeling, and topic discovery. However, four gaps remain and define the contribution of this study.",
        "The first gap is domain-specific multilingual realism. Much of the published tourism sentiment literature still relies on English-only or cleaner benchmark data, while Malaysian tourism reviews contain English, Chinese, Malay, and code-mixed text in the same operational environment.",
        "The second gap is evaluation depth. Many studies emphasize overall accuracy or broad sentiment scores without analyzing neutral-class weakness, language-specific variation, and mixed-polarity errors in detail. For real review monitoring, these failure modes matter more than a single headline score.",
        "The third gap concerns complaint understanding. Prior work often stops at sentiment prediction or performs unsupervised topic discovery without building stable complaint categories that can be manually inspected and reused for monitoring. Complaint topic identification in multilingual tourism reviews therefore remains under-validated.",
        "The fourth gap is reproducibility at the applied-system level. Many academic studies report model scores but do not expose a tested pipeline that connects data preparation, prediction, complaint interpretation, and user-facing verification. This study addresses these gaps through a controlled sentiment benchmark, targeted error analysis, a bounded complaint topic layer, and a reproducible research prototype.",
    ],
)

replace_block(
    doc,
    "3.1 Research Design",
    "3.2 Data Collection and Sources",
    [
        "This study follows a two-task NLP design supported by a software-engineering prototype. The primary task is multilingual sentiment classification across all reviews. The second task is complaint-focused interpretation, where complaint-related reviews are mapped to complaint states and complaint topics. Time monitoring and governance pages are included as bounded prototype layers that demonstrate downstream use, but they are not presented as standalone predictive research tasks.",
        "The empirical design for sentiment modeling is controlled and comparative. TF-IDF with LinearSVC serves as the primary classical baseline, TF-IDF with MultinomialNB is retained as an additional classical reference, and XLM-R and mBERT are evaluated as multilingual transformer competitors. All four models use the same train, validation, and test split and the same evaluation metrics. The best held-out transformer model is then selected as the backbone for targeted enhancement studies.",
        "Figure 3.1 summarizes the methodological architecture. Raw multilingual tourism reviews move through preprocessing, sentiment modeling, complaint-state interpretation, complaint topic identification, and finally prototype-level monitoring, governance support, and validation. This structure allows the study to separate the main NLP claims from the engineering layers that demonstrate practical integration.",
    ],
)

replace_block(
    doc,
    "3.3 Data Preprocessing",
    "3.4 Sentiment Classification Models",
    [
        "The preprocessing pipeline converts raw reviews from three differently formatted sources into a single consistent schema. Text cleaning removes malformed symbols, broken URLs, HTML noise, and other non-linguistic characters while preserving meaningful English, Chinese, Malay, and code-mixed content. Duplicate review detection prevents repeated entries and reduces the risk of leakage across the train, validation, and test split. Language tagging assigns a primary language label to each review. For sentiment modeling, label preparation maps one- and two-star reviews to negative, three-star reviews to neutral, and four- and five-star reviews to positive.",
        "The labeled dataset is split into 14,798 training samples, 3,171 validation samples, and 3,172 test samples. The training distribution is 9,942 positive, 4,343 negative, and 513 neutral reviews. This imbalance is the main reason why macro-F1 is treated as the primary metric instead of accuracy alone.",
        "The sentiment benchmark should be interpreted transparently. The main sentiment labels are derived from prepared public review data and curated splits rather than from a newly created large fully manual Malaysian gold corpus. Manual annotation is reserved for downstream evaluation stages, especially the complaint-state review set of 90 cases and the complaint-topic spot-check of 48 cases. This design is suitable for an applied benchmark study, but it also sets a clear boundary on how far the current results can be generalized.",
    ],
)

replace_block(
    doc,
    "3.4 Sentiment Classification Models",
    "3.5 Complaint-State Layer",
    [
        "3.4.1 Traditional Baseline Models",
        "Two classical models are included. TF-IDF with LinearSVC is the primary classical baseline because it is the strongest non-transformer model and provides the clearest reference point for judging contextual transformer gains. TF-IDF with MultinomialNB is retained as a weaker classical reference so that the study captures a broader range of bag-of-words behavior. The LinearSVC model achieves a test macro-F1 of 0.6605 and a neutral-class F1 of 0.1449. The MultinomialNB model reaches a macro-F1 of 0.6018 and a neutral-class F1 of 0.0000, showing that neutral detection is extremely weak under this simpler assumption set.",
        "3.4.2 Multilingual Transformer Models",
        "Two multilingual transformer models are compared. XLM-R is pre-trained on more than two terabytes of text covering 100 languages (Conneau et al., 2020), while mBERT is pre-trained on Wikipedia data from 104 languages (Devlin et al., 2019). Both models are fine-tuned for three-class sentiment classification with weighted cross-entropy, early stopping based on validation macro-F1, and otherwise consistent experimental settings. The comparison is designed to answer which transformer backbone is strongest on this specific dataset rather than to assume that published benchmark rankings will transfer unchanged.",
        "After backbone selection, the study tests targeted interventions on the same plain review-level mBERT checkpoint. The first intervention changes training by replacing weighted cross-entropy with neutral-aware focal loss so that hard neutral cases keep more influence during optimization. The second intervention changes inference by blending clause-level and whole-review logits only when explicit contrastive markers are detected in English, Malay, or Chinese.",
        "3.4.3 Sentiment Enhancement Studies and Final Configuration",
        "The enhancement studies are not presented as new model architectures. They are bounded interventions on the selected mBERT backbone and are evaluated to determine whether they improve the main task or merely change metric trade-offs. The neutral-aware focal-loss setting keeps the same optimizer family, split, and early-stopping logic while changing only the loss design. The exact contrast-aware blend uses explicit contrast markers and a fixed blending rule to compare clause-level and review-level evidence under controlled conditions.",
        "These settings produce four selected-backbone variants: plain review-level mBERT, exact ContrastBlend, exact FocalLoss, and exact FocalLoss plus exact ContrastBlend. The classical TF-IDF models remain reference baselines and XLM-R remains the transformer comparison model. Plain mBERT therefore serves as the enhancement-study baseline. In the current prototype, the lightweight local contrast-aware blend remains the operational sentiment strategy because it gives the strongest macro-F1 and neutral-class F1, while exact FocalLoss gives the strongest overall accuracy.",
    ],
)

replace_block(
    doc,
    "3.5 Complaint-State Layer",
    "3.6 Theme Routing and Topic Mining",
    [
        "The complaint-state layer adds interpretation on top of the sentiment classifier. It answers a different question from sentiment classification. The sentiment model predicts positive, neutral, or negative polarity, while the complaint-state layer distinguishes between general opinion, complaint, and unresolved or escalated cases.",
        "General opinion covers reviews that express a view without reporting a specific open problem. Complaint covers reviews that describe a concrete service failure. Unresolved or escalated covers reviews where the user reports that the problem was not fixed despite attempts to obtain help. The layer combines signals from the sentiment label, star rating, complaint-indicating keywords, escalation language, support-related terms, and the presence or absence of an owner reply. These signals are merged into complaint, unresolved, and escalation scores, and the final label is assigned to the strongest score.",
        "This layer should be interpreted as an auxiliary complaint-understanding task rather than as a replacement for complaint topic identification. It tells the system how serious or unresolved a case appears, while the topic layer determines which operational area the complaint belongs to.",
    ],
)

replace_exact_paragraph(doc, "3.6 Theme Routing and Topic Mining", "3.6 Complaint Topic Identification and Theme Routing")
replace_block(
    doc,
    "3.6 Complaint Topic Identification and Theme Routing",
    "3.7 Time Intelligence and Governance Layer",
    [
        "The second NLP task in this study is complaint topic identification. Complaint-classified reviews are assigned to one of eight operational categories: Booking, Refund, and Reservation problems; Customer support and Complaint handling problems; Service quality and Staff attitude problems; Technical, App, and Payment problems; Scam, Fake listing, and Trust problems; Pricing, Hidden charge, and Overpricing problems; Food quality and Dining problems; and Cleanliness, Environment, and Facility problems. These categories cover both the digital service journey and the physical on-site experience.",
        "The operational layer uses a hybrid routing strategy. During design, BERTopic is used as an unsupervised discovery tool to surface fine-grained complaint themes from negative reviews. Those fine-grained clusters are then reviewed manually and merged into eight broader categories. During batch inference, keyword recall proposes candidate categories and semantic reranking compares the review text with representative examples from each category. This design is chosen because complaint reviews are short, noisy, and often contain more than one issue at the same time.",
        "The current topic-identification layer is intentionally bounded in how it is claimed. It is designed as an interpretable complaint-analysis component for monitoring and prototype use, not as a fully supervised state-of-the-art topic classifier. The present study reports transparent manual spot-check results for this layer and treats a larger gold-standard benchmark as future work.",
    ],
)

replace_block(
    doc,
    "3.8 Evaluation Strategy",
    "Chapter 4: Current Sentiment Results, Downstream Extensions and Expected Contributions",
    [
        "Sentiment classification is evaluated using accuracy, macro-F1, weighted F1, and per-class F1 for all three classes. Macro-F1 is the primary metric because it gives equal weight to positive, neutral, and negative outcomes despite strong class imbalance. Neutral-class F1 is reported separately because the neutral class is both the smallest class and the most operationally important early-warning class. Language-specific results are also reported for English, Chinese, Malay, and mixed-language subsets.",
        "For the complaint-focused extensions, manual annotation is used because a large fully labeled gold set is not yet available. The complaint-state layer is evaluated on a manually reviewed sample of 90 cases with accuracy and macro-F1. The complaint topic identification layer is evaluated on a manual spot-check of 48 cases, reporting acceptable prediction rate, strict theme accuracy, and macro-F1. These figures are reported as feasibility evidence for the second task rather than as definitive benchmark numbers.",
        "The software testing package covers black-box tests of external behavior, white-box tests of internal logic, integration tests, regression tests, data-quality tests, performance tests, compatibility tests, and supervised-model sanity tests. All 40 tests pass.",
        "The scope of evaluation should therefore be interpreted carefully. The sentiment comparison supports a controlled benchmark claim. Complaint-state has stronger manual validation. Complaint topic identification is currently a bounded prototype layer with moderate evidence, and the monitoring and governance outputs should be read as decision-support signals rather than automatic decisions or causal claims.",
    ],
)

replace_exact_paragraph(
    doc,
    "Chapter 4: Current Sentiment Results, Downstream Extensions and Expected Contributions",
    "Chapter 4: Results, Discussion and Contributions",
)

replace_block(
    doc,
    "4.1 Overall and Language-Specific Sentiment Results",
    "4.2 Complaint-State Extension Results",
    [
        "The primary task in this study is multilingual sentiment classification. The four-model comparison establishes both the classical baseline and the selected transformer backbone. Among the classical models, TF-IDF with LinearSVC is the strongest baseline. Among the transformers, plain review-level mBERT is the strongest overall model on the held-out test set, with 0.9291 accuracy, 0.7668 macro-F1, and 0.4271 neutral-class F1. For this reason, plain mBERT becomes the baseline for the later enhancement studies.",
        "The language-specific view shows that the overall ranking does not remain identical across subsets. mBERT is clearly strongest on the dominant English subset, while XLM-R remains competitive and is slightly stronger on some smaller Malay and mixed-language subsets. This means that model selection in real multilingual tourism data depends on both overall performance and language distribution, not only on published benchmark reputation.",
        "The neutral class remains the hardest part of the sentiment task. On the held-out test set, neutral-class F1 is 0.4271 for mBERT, 0.2988 for XLM-R, 0.1449 for TF-IDF with LinearSVC, and 0.0000 for TF-IDF with MultinomialNB. These results confirm two points: transformer models are necessary in this setting, and neutral and mixed-polarity reviews remain unresolved difficulties even after backbone selection.",
    ],
)

replace_block(
    doc,
    "4.2 Complaint-State Extension Results",
    "4.3 Theme-Routing Extension Results",
    [
        "The complaint-state layer is the strongest validated downstream extension in the current study. It asks a different question from sentiment classification by separating general opinions, direct complaints, and unresolved or escalated cases. Manual evaluation on 90 sampled reviews gives an accuracy of 0.9222 and a macro-F1 of 0.9211.",
        "Figure 4.2 presents the complaint-state confusion matrix from the manual evaluation sample. Most remaining error comes from the boundary between direct complaints and unresolved or escalated cases, while the general-opinion class is separated more cleanly.",
        "Across the full review warehouse of 21,532 reviews, the state distribution is 15,119 general opinions, 5,251 direct complaints, and 1,162 unresolved or escalated cases. These unresolved cases matter because they identify reviews where the user still reports an open service problem. The complaint-state layer therefore adds operational interpretation without replacing the main sentiment task.",
    ],
)

replace_exact_paragraph(doc, "4.3 Theme-Routing Extension Results", "4.3 Complaint Topic Identification Results")
replace_block(
    doc,
    "4.3 Complaint Topic Identification Results",
    "4.4 Time Intelligence and Governance Extensions",
    [
        "The complaint topic identification layer organizes complaint-related reviews into eight operational categories so that managers can connect negative or unresolved review evidence to a clearer type of service problem. Table 4.2 shows the current category distribution.",
        "The category distribution reveals a useful pattern. Booking, refund, and reservation problems are the largest category at 37.78%. Technical, app, and payment problems add 18.60%, and customer-support problems add 13.09%. Together, these three digital and transactional categories account for more than 69% of all complaints, indicating that the dominant dissatisfaction pattern in this corpus lies in the digital service journey rather than only in the on-site experience.",
        "The manual spot-check for complaint topic identification gives an acceptable rate of 0.5208, a strict theme accuracy of 0.5208, and a macro-F1 of 0.5335 across 48 cases. These results are moderate and should be interpreted carefully. Real complaint reviews often mention more than one issue at the same time, and the current manual sample is small. At this stage, the layer works best as a monitoring and discovery component rather than as a high-precision standalone classifier. Its value lies in making complaint evidence more interpretable, while a larger manually labeled benchmark remains necessary for stronger journal-level claims.",
    ],
)

replace_block(
    doc,
    "4.8 Discussion",
    "4.9 Interim Conclusion",
    [
        "The results support five main conclusions. First, multilingual transformers clearly outperform the classical TF-IDF baselines on this task, especially on the neutral class. TF-IDF with LinearSVC is the strongest classical baseline, but mBERT is the strongest overall backbone and therefore the appropriate reference point for later enhancement work.",
        "Second, overall model ranking and language-specific behavior are not identical. mBERT is the best overall operational model on the held-out test set, but XLM-R remains competitive on some smaller subsets. This confirms that model choice should be tested on the target corpus rather than copied from external benchmarks.",
        "Third, the enhancement studies should be interpreted as targeted interventions, not as a claim of a new architecture. No single intervention improves every metric at the same time. Exact neutral-aware focal loss gives the strongest overall accuracy, while the lightweight local contrast-aware blend gives the strongest macro-F1 and neutral-class F1. The sentiment contribution of the study is therefore a comparative and error-analysis contribution with bounded enhancement evidence, not a universal model-improvement claim.",
        "Fourth, complaint-focused extensions add practical value at different confidence levels. Complaint-state is supported by strong manual evaluation and is the strongest validated downstream layer. Complaint topic identification is useful and interpretable, but the present evidence is moderate and should be read as prototype-level support rather than a definitive benchmark.",
        "Fifth, the software-engineering prototype increases reproducibility and practical verification. However, engineering completeness does not remove the remaining research limitations. The current sentiment labels are not from a fully manual large gold corpus, the smaller language subsets still need more coverage, and complaint topic identification still lacks a larger supervised evaluation set and stronger baseline comparisons.",
        "These limitations define the next research steps. Future work should expand manually reviewed sentiment and complaint-topic data, test stronger supervised or reranking baselines for complaint topic identification, examine statistical stability across repeated runs, and use GPU resources to evaluate more targeted multilingual enhancements under the same controlled setup.",
    ],
)

replace_block(
    doc,
    "4.9 Interim Conclusion",
    "4.10 Current and Expected Contributions",
    [
        "This study centers on multilingual sentiment analysis as the primary task and complaint-focused review understanding as the second task. The controlled four-model comparison identifies plain review-level mBERT as the strongest backbone for this specific dataset, while the later enhancement studies show bounded trade-offs rather than a single universally improved model.",
        "The study also shows that extending sentiment outputs toward complaint-state interpretation and complaint topic identification increases practical usefulness, but these extensions should be claimed at different strengths. Complaint-state is strongly supported by manual evaluation, whereas complaint topic identification currently remains a bounded monitoring layer with transparent limitations.",
        "Taken together, the work now forms a coherent research chain: multilingual sentiment benchmarking, language-specific and neutral-class error analysis, bounded complaint-focused extensions, and a tested research prototype that demonstrates integration without overstating the strength of every downstream component.",
    ],
)

replace_exact_paragraph(doc, "4.10 Current and Expected Contributions", "4.10 Contributions")
replace_block(
    doc,
    "4.10 Contributions",
    "Chapter 5: Work Plan and Timeline",
    [
        "This study makes six contributions.",
        "The first contribution is a multilingual Malaysian tourism review corpus of 21,532 reviews covering English, Chinese, Malay, and code-mixed text from three public platforms. This creates a more realistic applied benchmark than many cleaner single-language tourism datasets.",
        "The second contribution is a controlled four-model sentiment benchmark conducted under identical experimental conditions. TF-IDF with LinearSVC is established as the primary classical baseline, and plain review-level mBERT is identified as the strongest overall transformer backbone for this dataset.",
        "The third contribution is a language-specific and neutral-class analysis showing that overall ranking does not fully capture model behavior across English, Chinese, Malay, and mixed-language subsets. This makes the study more informative than a single aggregate score.",
        "The fourth contribution is a targeted enhancement analysis on the selected mBERT backbone. The study shows that bounded training and inference interventions produce metric trade-offs rather than a single universal gain, which is an important empirical finding for this task.",
        "The fifth contribution is a complaint-focused extension layer combining complaint-state interpretation and complaint topic identification with transparent manual evaluation. Complaint-state is strongly supported, while complaint topic identification is reported honestly as a bounded prototype-level component.",
        "The sixth contribution is a tested research prototype with a SQLite data store, interactive application pages, manual evaluation artifacts, and 40 out of 40 passing software tests. This gives the work practical verification value in addition to its comparative NLP findings.",
    ],
)

replace_exact_paragraph(
    doc,
    "A substantial part of the technical work has already been completed through the development of a working prototype. The dataset has been collected and cleaned, the main model comparison has been completed, and the downstream analytical layers are operational. However, the remaining work is still important. It does not focus on rebuilding the system from scratch. Instead, it focuses on figure integration, proposal refinement, final thesis writing, presentation preparation, final validation, and final documentation consistency. The work plan below therefore reflects the transition from prototype completion to final academic delivery.",
    "A substantial part of the technical work has already been completed through the development of a working prototype. The dataset has been collected and cleaned, the main model comparison has been completed, and the downstream analytical layers are operational. However, the remaining work is still important. It does not focus on rebuilding the system from scratch. Instead, it focuses on figure integration, document refinement, final thesis writing, presentation preparation, final validation, and final documentation consistency. The work plan below therefore reflects the transition from prototype completion to final academic delivery.",
)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(str(OUT))
