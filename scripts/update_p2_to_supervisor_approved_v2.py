from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "P2" / "reports" / "YANG_JIONG_FINAL_P2.docx"
OUTPUT = ROOT / "P2" / "reports" / "YANG_JIONG_FINAL_P2_V2_APPROVED_2026-08-07.docx"
FIGURE_DIR = ROOT / "P2" / "software_engineering_materials" / "v2_final_20260807" / "figures"
SCREENSHOT = (
    ROOT
    / "P2"
    / "software_engineering_materials"
    / "v2_final_20260807"
    / "screenshots"
    / "v2_review_intelligence_lab.png"
)


ABSTRACT = (
    "Online tourism reviews are an important source of service feedback for Malaysia. This study examines how "
    "multilingual natural language processing can turn Malaysian tourism reviews into sentiment and complaint signals "
    "for service monitoring. The review warehouse contains 21,532 public reviews from Google Play, Tripadvisor, and "
    "Google Reviews. The first task is three-class sentiment classification. A leakage-safe grouped benchmark removes "
    "cross-split duplicate texts and conflicting duplicate labels. XLM-R reaches a five-seed mean test macro-F1 of "
    "0.7019, compared with 0.6841 for mBERT. XLM-R is higher in all five matched seeds, but the paired bootstrap "
    "confidence interval crosses zero, so this difference is reported as a stable numerical advantage rather than a "
    "statistically significant improvement. The main task is multi-label complaint topic identification across food, "
    "service, facility_condition, cleanliness, value, location_access, and other. The expanded benchmark work adds "
    "2,086 adjudicated Path A records, a locked 789-record public-source Path B stream, and 697 native Malay records. "
    "A separate blind pilot with 400 items and four annotators reaches a multi-label MASI Krippendorff alpha of 0.7553, "
    "95% CI [0.7246, 0.7856]. This is pilot evidence and is not presented as corpus-wide agreement. The final v2 "
    "controlled comparison uses the same leakage-safe split, tokenizer, output head, training protocol, and "
    "validation-tuned thresholds for both models. MY-TourXLM-R-ML v2 reaches macro-F1 0.7122, compared with 0.6924 "
    "for XLM-R-ML. The difference is +0.0198, the paired bootstrap 95% confidence interval is [0.0074, 0.0322], and "
    "all five seeds favour MY-TourXLM-R-ML v2. This is the final main model claim. Robustness results are mixed. The "
    "complete v2 gate and topic pipeline performs strongly on the locked Path B mixed stream and native Malay held-out "
    "data, while the Round 10 complaint-only set still shows domain shift and label-specific transfer limits. The final "
    "Streamlit prototype therefore uses the complete v2 gate and v2 topic pipeline, but it does not claim universal "
    "external improvement. The prototype is backed by SQLite, passes 44 final integration checks, and is supported by "
    "34 user questionnaire records and 160 task judgements. The study contributes a Malaysian multilingual benchmark "
    "workflow, a domain-adapted encoder, a statistically validated multi-label model, public and external robustness "
    "evidence, and a tested applied AI prototype."
)


ABSTRAK = (
    "Ulasan pelancongan dalam talian ialah sumber maklum balas perkhidmatan yang penting untuk Malaysia. Kajian ini "
    "menguji cara pemprosesan bahasa semula jadi pelbagai bahasa boleh menukar ulasan pelancongan Malaysia kepada "
    "isyarat sentimen dan aduan. Gudang data mengandungi 21,532 ulasan awam daripada Google Play, Tripadvisor, dan "
    "Google Reviews. Tugas pertama ialah klasifikasi sentimen tiga kelas. Penanda aras berkumpulan tanpa kebocoran "
    "membuang teks pendua antara set dan label pendua yang bercanggah. XLM-R mencapai purata macro-F1 ujian lima benih "
    "sebanyak 0.7019, berbanding 0.6841 untuk mBERT. XLM-R lebih tinggi dalam semua lima benih, tetapi selang keyakinan "
    "bootstrap berpasangan merentasi sifar. Oleh itu, perbezaan ini dilaporkan sebagai kelebihan angka yang stabil, "
    "bukan peningkatan yang signifikan. Tugas utama ialah pengenalpastian topik aduan pelbagai label bagi makanan, "
    "perkhidmatan, keadaan kemudahan, kebersihan, nilai, akses lokasi, dan lain-lain. Kerja pengembangan data menambah "
    "2,086 rekod Path A yang diadili, aliran Path B awam yang dikunci dengan 789 rekod, dan 697 rekod bahasa Melayu asli. "
    "Satu kajian rintis buta yang berasingan dengan 400 item dan empat penanda mencapai Krippendorff alpha MASI 0.7553, "
    "dengan selang keyakinan 95% [0.7246, 0.7856]. Nilai ini ialah bukti kajian rintis dan bukan ukuran seluruh korpus. "
    "Dalam perbandingan terkawal v2, kedua-dua model menggunakan pembahagian data, tokenizer, kepala output, protokol "
    "latihan, dan ambang yang sama. MY-TourXLM-R-ML v2 mencapai macro-F1 0.7122, berbanding 0.6924 untuk XLM-R-ML. "
    "Perbezaannya ialah +0.0198, selang keyakinan bootstrap berpasangan 95% ialah [0.0074, 0.0322], dan model v2 menang "
    "dalam semua lima benih. Ini ialah dapatan model utama yang terakhir. Keputusan keteguhan adalah bercampur. Pipeline "
    "gate dan topik v2 memberi hasil yang kuat pada aliran Path B dan set bahasa Melayu asli, tetapi set Round 10 masih "
    "menunjukkan peralihan domain. Prototaip Streamlit akhir menggunakan gate v2 dan model topik v2 yang lengkap. "
    "Prototaip ini disokong oleh SQLite, lulus 44 semakan integrasi akhir, dan disokong oleh 34 rekod soal selidik serta "
    "160 penilaian tugasan. Kajian ini menyumbang aliran penanda aras pelbagai bahasa Malaysia, pengekod yang disesuaikan "
    "kepada domain, model pelbagai label yang disahkan secara statistik, bukti keteguhan awam dan luaran, serta prototaip "
    "AI gunaan yang telah diuji."
)


PARAGRAPH_UPDATES: dict[int, tuple[str, str]] = {
    28: ("Online tourism reviews", ABSTRACT),
    29: ("Keywords:", "Keywords: multilingual text mining, multi-label complaint classification, Malaysian tourism reviews, domain-adapted XLM-R, paired bootstrap confidence intervals"),
    32: ("Ulasan pelancongan", ABSTRAK),
    33: ("Kata kunci:", "Kata kunci: perlombongan teks pelbagai bahasa, klasifikasi aduan pelbagai label, ulasan pelancongan Malaysia, XLM-R tersuai domain, selang keyakinan bootstrap berpasangan"),
    42: ("Figure 3.1:", "Figure 3.1: Final v2 controlled multi-label comparison design. 57"),
    44: ("Figure 4.1:", "Figure 4.1: Final v2 research and deployment architecture. 69"),
    45: ("Figure 4.2:", "Figure 4.2: Representative final v2 review intelligence lab output. 74"),
    47: ("Table 1.1:", "Table 1.1: Work schedule and study phases. 26"),
    48: ("Table 2.1:", "Table 2.1: Public dataset and study comparison. 40"),
    49: ("Table 3.1:", "Table 3.1: Round 4 verified complaint topic data distribution. 47"),
    50: ("Table 3.2:", "Table 3.2: Expanded v2 benchmark and leakage-safe splits. 50"),
    51: ("Table 4.1:", "Table 4.1: Leakage-safe grouped sentiment data audit. 65"),
    52: ("Table 4.2:", "Table 4.2: Leakage-safe grouped sentiment model results. 65"),
    53: ("Table 4.3:", "Table 4.3: Paired bootstrap comparison between XLM-R and mBERT. 66"),
    54: ("Table 4.4:", "Table 4.4: Model and data development stages leading to final v2. 67"),
    55: ("Table 4.5:", "Table 4.5: Final v2 research and deployment roles. 68"),
    56: ("Table 4.6:", "Table 4.6: Final v2 controlled test result. 70"),
    57: ("Table 4.7:", "Table 4.7: Final v2 robustness evidence. 71"),
    58: ("Table 4.8:", "Table 4.8: Round 10 external transfer result for v2. 72"),
    59: ("Table 4.9:", "Table 4.9: Complete v2 deployment result. 73"),
    60: ("Table 4.10:", "Table 4.10: User study summary. 75"),
    61: ("Table 4.11:", "Table 4.11: Final v2 integration test summary. 76"),
    62: ("Table 4.12:", "Table 4.12: Ablation and negative findings. 77"),
    63: ("Table 5.1:", "Table 5.1: Final contribution summary. 81"),
    64: ("Table 5.2:", "Table 5.2: Future work. 82"),
    82: ("Appendix A:", "Appendix A: Annotation Codebook (7-label complaint topics + 3-class sentiment) 95"),
    83: ("Appendix B:", "Appendix B: LLM Zero-Shot Prompt Template 98"),
    84: ("Appendix C:", "Appendix C: Prototype, Database, and Demo Paths 99"),
    85: ("Appendix D:", "Appendix D: Model, User Study, and Deployment Evidence 100"),
    101: ("The third problem", "The third problem is that single-label complaint modelling is too narrow for many real reviews. One review can complain about food quality, staff attitude, room cleanliness, and price at the same time. A single-label classifier must force this review into only one topic. This can turn a reasonable secondary topic prediction into a counted error. This problem motivates the expanded multi-label benchmark and final v2 comparison in RQ3 and RO3."),
    106: ("RQ2.", "RQ2. Does task-adaptive pretraining on a language-balanced Malaysian tourism corpus, producing the MY-TourXLM-R encoder, improve seven-topic complaint identification over a vanilla XLM-R encoder under a matched classification setup?"),
    111: ("RO2.", "RO2. To construct a 150,000-sentence language-balanced Malaysian tourism corpus, train MY-TourXLM-R through task-adaptive masked language model pretraining, and evaluate whether domain adaptation improves seven-topic complaint identification over vanilla XLM-R under matched five-seed paired bootstrap testing."),
    112: ("RO3.", "RO3. To build a leakage-safe expanded multi-label complaint benchmark, train MY-TourXLM-R-ML v2, and test whether its domain-adapted encoder improves over the direct XLM-R-ML baseline under a matched five-seed controlled evaluation and qualified held-out robustness checks."),
    115: ("Two tasks are run.", "Two tasks are run. Task 1 is three-class sentiment classification on the multilingual review warehouse. Task 2, the main technical focus, is seven-label complaint topic identification over food, service, facility_condition, cleanliness, value, location_access, and other. The final complaint benchmark combines adjudicated Path A training evidence, a locked public-source Path B held-out stream, and native Malay data. The two tasks share preprocessing and multilingual tokenisation, but they use different output heads and evaluation metrics."),
    118: ("The final scope", "The final scope includes the grouped sentiment benchmark, the verified and expanded complaint benchmark, the final v2 controlled comparison, the locked Path B and native Malay checks, the Round 10 external transfer check, and the complete v2 Streamlit deployment. The prototype uses SQLite and passes 44 final integration checks. The report therefore covers model evidence, robustness, user evaluation, and software delivery."),
    121: ("Three contributions", "Three contributions follow from this design. The first is empirical: a Malaysian multilingual complaint benchmark workflow that combines adjudicated training data, a locked public-source held-out stream, native Malay expansion, and explicit leakage checks. The second is methodological: MY-TourXLM-R, an XLM-R encoder adapted through 30,000-step tourism-domain masked-language-model pretraining, extended with a matched sigmoid multi-label head as MY-TourXLM-R-ML v2. The third is applied: a complete v2 gate and topic pipeline served through Streamlit and SQLite, supported by held-out evaluation, user evidence, and 44 final integration checks."),
    127: ("The current version", "The study first moved from a single-label complaint task to a multi-label task after error analysis showed that many reviews contain several valid issues. Round 5 provided the first multi-label baseline. Later repair rounds tested threshold calibration, symbolic cues, label-correlation modelling, and targeted annotation. These experiments are kept as development and negative evidence rather than presented as separate contributions."),
    129: ("The Round 5", "The final v2 stage expands and separates the evidence. Path A provides 2,086 adjudicated records. Path B is a locked 789-record public-source same-domain stream. The native Malay resource contains 697 records. The final topic split is 2,583 / 476 / 475 and the gate split is 2,987 / 537 / 536, with zero normalised-text overlap across each split. The final controlled claim and the deployed prototype now use the same v2 generation, while Round 9 and Round 11 remain development history."),
    134: ("This chapter set up", "This chapter defined three linked problems: multilingual sentiment, actionable multi-label complaint identification, and rigorous validation. The final response is not one added model block. It is a leakage-safe benchmark workflow, an expanded annotation process, a matched v2 model comparison, locked held-out checks, and a tested deployment pipeline. This structure keeps the technical work tied to the research questions."),
    156: ("The present study applies", "The present study applies TAPT to multilingual Malaysian tourism reviews. The TAPT corpus is built from 50,000 English, 50,000 Chinese, and 50,000 Malay sentences. Chinese and Malay are supplemented from Wikipedia because in-domain reviews are scarce in those languages. The resulting encoder, MY-TourXLM-R, is then evaluated on a seven-topic complaint identification task. It is one of the two main technical components of the study."),
    159: ("These studies focus", "These studies focus on English-only social media. They do not connect their outputs to tourism-specific operational categories, multilingual evaluation, or applied governance support. The present study addresses this gap. It builds a verified seven-label complaint topic benchmark on Malaysian trilingual tourism reviews. Topic mining methods such as BERTopic (Grootendorst, 2022) are used in the design phase as an unsupervised exploration tool. They inform category definition. However, the research benchmark uses supervised classification with manually verified gold labels, not BERTopic clusters. Egger and Yu (2022) compare BERTopic with LDA, NMF, and Top2Vec on Twitter data. They find that BERTopic produces more coherent topics on short noisy text. This supports its use in this study's exploratory phase."),
    165: ("The present study includes", "The present study includes both gpt-5.4-mini and gpt-5.5 with high reasoning effort (OpenAI, 2026) as fixed-prompt zero-shot complaint topic baselines. On the historical Round 4 single-label benchmark, MY-TourXLM-R significantly outperforms both zero-shot baselines. This claim is limited to that fixed prompt, label set, test split, and third-party OpenAI-compatible gateway setting; it is not a comparison against the final v2 multi-label model."),
    168: ("The value of negative", "The value of negative results in applied NLP is also increasingly recognised (Dodge et al., 2019). Methods that intuitively should help do not always work. Earlier tests in this study include focal loss, explicit domain injection, language gating, and TAPT transfer to sentiment. Later multi-label tests include symbolic cues, label-correlation modelling, threshold calibration, and a hybrid gate-topic pipeline. Reporting these outcomes with their limits, instead of hiding them, supports the final choice of the simpler complete v2 design."),
    177: ("Table 2.1:", "Table 2.1: Public dataset and previous study comparison."),
    178: ("The comparison shows", "The comparison shows that previous tourism and hospitality review studies mainly focus on sentiment analysis, aspect-based sentiment analysis, rating prediction, or general complaint detection. Public datasets such as ASAP (Bu et al., 2021), M-ABSA (Wu et al., 2025), GERestaurant (Hellwig et al., 2024), and HRAST (Andreou et al., 2023) provide useful aspect or sentiment benchmarks, but none covers the same Malaysian multilingual seven-label complaint task; M-ABSA includes Indonesian but not Malay. The Kaggle Malaysia Restaurant Review Datasets (Ng, n.d.) are geographically relevant and support the locked Path B evaluation, but their raw reviews do not provide verified complaint labels. No cross-dataset F1 ranking is made because the tasks, label spaces, languages, and protocols differ. Following supervisor guidance, the present public-data evaluation is sufficient for this final report; further benchmark refinement and release are reserved for a later journal or conference package."),
    185: ("This study follows", "This study follows a two-task NLP design supported by a Streamlit research prototype. The first task is multilingual sentiment classification on the full review warehouse. The second task is supervised seven-label complaint topic identification on a separately constructed verified gold benchmark. The complaint topic task is the main research focus of this work. The sentiment task is reported as a controlled comparative benchmark."),
    198: ("3.2.3", "3.2.3 Expanded Multi-label Benchmark and Native Malay Extension"),
    199: ("The Round 5", "The final benchmark grows from the earlier Round 5 multi-label work. Path A converts verified complaint records into adjudicated multi-label evidence. Path B uses public Malaysian restaurant reviews as a locked same-domain mixed stream with both complaints and non-complaints. A separate native Malay collection improves the representation of Malay input. These resources have different roles and are not merged into one undifferentiated test set."),
    200: ("Round 5 ended", "Path A contains 2,086 records, including 1,825 complaints and 261 non-complaints. Path B contains 789 permanently held-out public-source records, including 353 complaints and 436 non-complaints. The native Malay resource contains 697 records, of which 692 are strict Malay and five are mixed; 150 gate records and 131 complaint-topic records remain permanently held out. The final topic split contains 2,583 training, 476 validation, and 475 test records. The final gate split contains 2,987, 537, and 536 records. Normalised-text overlap across train, validation, and test is zero."),
    201: ("Table 3.2:", "Table 3.2: Expanded v2 benchmark and leakage-safe splits."),
    204: ("For sentiment modelling", "For sentiment modelling, one- and two-star reviews map to negative, three-star reviews to neutral, and four- and five-star reviews to positive. The final complaint benchmark uses independent annotation, majority review where appropriate, and explicit adjudication of residual conflicts. The locked Path B and native Malay held-out records are excluded from threshold tuning. Text is grouped by normalised hash before splitting so repeated content cannot cross train, validation, and test."),
    212: ("The complaint topic task", "The complaint topic task includes the earlier Round 4 single-label models as historical baselines and the final multi-label comparison as the main experiment. The direct v2 baseline is XLM-R-ML. The proposed model is MY-TourXLM-R-ML v2. Both use the same seven-label sigmoid head, v2 data, tokenizer, training protocol, validation-tuned thresholds, and five random seeds, so the comparison isolates the domain-adapted encoder weights."),
    227: ("All complaint topic", "Earlier single-label models use the settings reported for the Round 4 benchmark. The final v2 multi-label comparison uses AdamW, learning rate 2e-5, weight decay 0.01, maximum sequence length 256, up to 12 epochs, early-stopping patience 3, validation-only per-label threshold selection, and seeds 13, 42, 77, 123, and 3407. XLM-R-ML and MY-TourXLM-R-ML v2 use identical supervised settings and leakage-safe splits. Training ran on a Colab GPU. LLM zero-shot results remain separate because they use a third-party OpenAI-compatible gateway and a different inference protocol."),
    232: ("Figure 3.1", "Figure 3.1 summarises the final v2 controlled comparison. It does not claim a new transformer block. It shows that XLM-R-ML and MY-TourXLM-R-ML v2 use the same task, grouped split, tokenizer, sigmoid head, validation-only decision rule, and five-seed evaluation. Only the encoder weights differ."),
    234: ("Figure 3.1:", "Figure 3.1: Final v2 controlled multi-label comparison design"),
    235: ("The important difference", "The important difference is the encoder. XLM-R-ML uses xlm-roberta-base. MY-TourXLM-R-ML v2 uses MY-TourXLM-R after 30,000-step tourism-domain task-adaptive pretraining. This matched design makes the +0.0198 macro-F1 result interpretable as an encoder-adaptation effect within the final v2 benchmark."),
    245: ("To verify", "Annotation quality is reported in stages. The historical Round 4 single-label study used a 200-row two-round Cohen kappa protocol. The expanded multi-label stage added a separate blind pilot with 400 items and four independent annotators under codebook v2."),
    256: ("E1 -", "E1: Ambiguous boundary (codebook overlap)."),
    257: ("E2 -", "E2: True multi-label."),
    258: ("E3 -", "E3: Language specific expression."),
    259: ("E4 -", "E4: Annotation likely wrong."),
    260: ("E5 -", "E5: Model bias."),
    261: ("E6 -", "E6: Other."),
    246: ("Annotator 2", "The blind multi-label pilot removes reference labels from each worksheet and uses independent row order. Annotators first decide whether a review contains a complaint and then select every supported complaint label. They do not see another annotator's answers."),
    247: ("Round 1:", "The primary multi-label agreement measure is Krippendorff alpha with MASI distance because each item can receive a set of labels. The implementation is cross-checked with NLTK's MASI agreement calculation."),
    248: ("Round 2:", "The 400-item four-annotator pilot reaches MASI alpha 0.7553, 95% bootstrap CI [0.7246, 0.7856]. The NLTK cross-check is 0.7556, and the complaint-state Fleiss kappa is 0.8485."),
    249: ("For sentiment", "These values are reported as pilot evidence only. They are not treated as corpus-wide agreement. Raw agreement during later Path A, Path B, and native Malay scale-up was lower before majority review and final adjudication, so the report keeps pilot reliability, raw scale-up agreement, and adjudicated gold as separate evidence layers. The historical Round 4 kappa of 0.4809 remains a motivation for the revised codebook, not a directly comparable multi-label score."),
    263: ("A Streamlit prototype", "A Streamlit prototype with a local SQLite database serves the final workflow. The complete v2 pipeline first uses the v2 no-complaint gate. Complaint-like reviews then pass to the v2 MY-TourXLM-R-ML topic model. The final integration suite contains 44 checks covering both checkpoints, tokenizer files, default paths, legal score ranges, UTF-8 English, Chinese, Malay and mixed inputs, positive-review routing, contrast and recovery cases, database tables, feedback operations, compilation, and Streamlit HTTP readiness."),
    269: ("In summary", "In summary, the method combines a leakage-safe grouped sentiment benchmark with a final v2 complaint pipeline. The complaint data is expanded through adjudicated Path A records, a locked public-source Path B stream, and native Malay records. MY-TourXLM-R-ML v2 keeps the XLM-R architecture, uses tourism-adapted encoder weights, and produces seven independent label probabilities through a sigmoid head. Thresholds are selected only on validation data and are frozen before test and held-out evaluation."),
    282: ("Chapter 4", "Chapter 4 tests the full research loop. The v2 controlled comparison answers whether the domain-adapted encoder improves over a matched direct XLM-R-ML baseline. Path B, native Malay, and Round 10 answer different robustness questions. The complete v2 prototype, user study, and software checks answer the applied system question. This structure prevents results from being presented as an experiment diary."),
    285: ("Table 4.4:", "Table 4.4: Model and data development stages leading to final v2."),
    287: ("4.3", "4.3 Final v2 Claim and Deployment Pipeline"),
    288: ("The study separates", "The supervisor-approved final position uses the v2 generation for both research and deployment. The research claim comes from the matched five-seed v2 controlled comparison. The prototype uses the complete seed-42 v2 gate and v2 topic checkpoints after final integration testing. Round 9 and Round 11 remain useful development history, but they are no longer the final claim or live default pipeline."),
    289: ("Table 4.5:", "Table 4.5: Final v2 research and deployment roles."),
    292: ("Figure 4.1:", "Figure 4.1: Final v2 research and deployment architecture."),
    294: ("4.4", "4.4 Final v2 Main Controlled Test Result"),
    295: ("Round 9", "The final controlled result compares MY-TourXLM-R-ML v2 with XLM-R-ML under the same leakage-safe v2 split and five random seeds. Both models use the same tokenizer, sigmoid head, supervised settings, and validation-selected thresholds. The result therefore tests the value of the tourism-adapted encoder within the final benchmark."),
    296: ("Table 4.6:", "Table 4.6: Final v2 controlled test result."),
    298: ("The confidence interval", "MY-TourXLM-R-ML v2 reaches macro-F1 0.7122, compared with 0.6924 for XLM-R-ML. The difference is +0.0198 and the paired bootstrap 95% confidence interval is [0.0074, 0.0322]. The interval does not cross zero, and all five seeds favour v2. The final claim is therefore a statistically secure improvement on the controlled v2 benchmark."),
    299: ("4.5", "4.5 Locked Path B and Native Malay Robustness Evidence"),
    300: ("The natural audit", "Robustness evidence is reported separately from the main controlled claim. On the Path B complaint subset, five-seed macro-F1 is comparable rather than improved, while micro-F1, subset accuracy, and hamming loss favour v2. On native Malay held-out complaints, added Malay data improves overall label decisions and exact matching, but the macro-F1 confidence interval crosses zero because label support is highly imbalanced (the Malay held-out set is dominated by the other label, and cleanliness has no positive rows). The deployed two-stage v2 pipeline is also tested on mixed streams that contain non-complaints."),
    301: ("Table 4.7:", "Table 4.7: Final v2 robustness evidence."),
    304: ("Round 10", "Round 10 remains a frozen complaint-only external transfer check and is not used for training or threshold tuning. Compared with the archived Round 9 seed-42 topic model, the v2 topic model has lower macro-F1 but higher micro-F1, samples-F1, subset accuracy, and lower hamming loss. The result is mixed: v2 improves overall label matching but loses recall on several labels, including value. It therefore does not support a claim of broad external improvement."),
    305: ("Table 4.8:", "Table 4.8: Round 10 external transfer result for v2."),
    307: ("4.7", "4.7 Complete v2 Deployment Pipeline"),
    308: ("Round 11", "The final prototype now uses the complete v2 pipeline. The v2 gate first separates complaint from no-complaint input. The v2 topic model then predicts every supported complaint label. On the 789-record Path B mixed stream, the seed-42 two-stage macro-F1 is 0.5605, subset accuracy is 0.6781, and hamming loss is 0.0579. The gate F1 is 0.8733."),
    309: ("Table 4.9:", "Table 4.9: Complete v2 deployment result."),
    311: ("Round 11 should", "The deployment decision uses several evidence sets. Complete v2 is stronger than the earlier Round 11 pipeline on Path B, native Malay, and controlled rows unseen by the old pipeline. Of 536 rebuilt controlled rows, 398 occur in the historical Round 11 topic or gate training and validation data. Cross-generation comparisons therefore use only 138 rows unseen by both components. This restriction does not affect the main v2 claim, which compares two v2 models on the same leakage-safe split. A v2 gate and Round 11 topic hybrid was rejected because it removed much of the native Malay benefit. Round 10 remains an external weakness."),
    313: ("Figure 4.2:", "Figure 4.2: Representative final v2 review intelligence lab output."),
    316: ("The user study", "The user study evaluates whether the prototype output is understandable and useful. It does not prove that the model is always correct. It provides applied evidence that the interface and multi-label output can support review inspection. The user study was conducted on the earlier Round 11 deployed prototype generation. The interface, workflow, and multi-label output format are unchanged in the v2 pipeline, so the usability findings remain applicable."),
    320: ("The prototype is", "The prototype is also evaluated as software. The final suite runs with the application's default v2 model paths and no path overrides. It checks artifacts, UTF-8 multilingual input, legal output labels and probabilities, positive-review routing, database state, feedback operations, compilation, and a real Streamlit HTTP response. These checks show integration readiness; they are not an accuracy estimate."),
    321: ("Table 4.11:", "Table 4.11: Final v2 integration test summary."),
    323: ("The ablation", "The ablation results explain why the final system does not add an unnecessary complex block. Threshold calibration and longer training helped selected metrics but did not remove external transfer limits. Symbolic cue and label-correlation variants did not produce a secure five-seed improvement. These results show that task design, annotation quality, and distribution shift matter more than adding isolated modules."),
    324: ("The cue feature", "The cue feature model showed a positive pilot trend, but its five-seed result was not statistically secure. The label-correlation model underperformed the direct MY-TourXLM-R-ML design on the controlled split. The tested hybrid v2 gate plus Round 11 topic model was also rejected because it was significantly weaker than complete v2 on native Malay data. These negative findings support the simpler complete v2 design."),
    325: ("Round 11 is", "Round 9 and Round 11 are retained as development evidence. Round 9 showed the first secure controlled gain (macro-F1 0.6877 versus 0.6728, 95% CI [0.0030, 0.0263]). Round 11 showed the value of a no-complaint gate. The expanded v2 benchmark then produced the strongest matched five-seed claim and the best complete deployment candidate. Cross-generation scores are not treated as a clean statistical comparison because the data and splits differ."),
    334: ("The final thesis", "The final claim and deployment now use the same v2 generation, but they rely on different evidence levels. The five-seed controlled comparison supports the statistical claim. The seed-42 gate and topic checkpoints support the runnable prototype after 44 integration checks. Path B, native Malay, and Round 10 qualify how far this evidence generalises."),
    336: ("Round 10", "Round 10 shows that external transfer remains uneven. The v2 system improves several overall label-matching metrics but loses macro-F1 because recall falls for food, facility_condition, location_access, and value. The per-label attribution shows that this is not only a rare-label effect: value has support 111 and still regresses as recall falls from 0.4324 to 0.3333. Macro-F1 gives equal weight to each label and is therefore sensitive to a few weak labels. By contrast, micro-F1 pools all label decisions, samples-F1 measures overlap per review, and subset accuracy requires an exact label-set match; all three improve. This divergence shows that overall decision and review-level matching can improve even while per-label recall remains vulnerable under external distribution shift. Path B is a locked public-source same-domain stream, while Round 10 tests a different review distribution. Together they show that one held-out set cannot stand for all real tourism streams."),
    343: ("The study still", "The study still has limits. The grouped sentiment benchmark has a small neutral class. English remains the largest language group, and the native Malay topic held-out set is dominated by other, with zero cleanliness positives. The 0.7553 MASI alpha is a four-annotator pilot result, not corpus-wide agreement; raw scale-up agreement was lower before adjudication. Path B is same-domain public-source data, not a universal cross-domain benchmark. Round 10 shows mixed external transfer. The other label remains broad, and location_access can still be over-predicted."),
    348: ("This study presents", "This study presents a complete applied AI workflow for multilingual Malaysian tourism review analysis. It includes a leakage-safe grouped sentiment benchmark, an expanded complaint benchmark, a domain-adapted multilingual encoder, a statistically validated multi-label model, public and external robustness checks, a complete v2 Streamlit pipeline, user evaluation, and 44 passed integration checks. XLM-R remains the strongest sentiment model by five-seed mean, although its advantage over mBERT is not significant at the 95% level. For the main complaint task, MY-TourXLM-R-ML v2 significantly improves over XLM-R-ML on the controlled benchmark. Robustness results are reported with their limits rather than described as universal improvement."),
    398: ("Appendix A:", "Appendix A: Annotation Codebook (7-label complaint topics + 3-class sentiment)"),
    399: ("The 200-row", "Appendix A records the label rules used across the project. The historical Round 4 agreement study used one dominant complaint topic. The final v2 benchmark uses codebook v2 and multi-label annotation: annotators first decide whether the text is a complaint and then select every clearly supported topic."),
    404: ("Complaint topic", "Complaint topic labels (multi-label):"),
    406: ("For multi-complaint", "For final multi-label annotation, all clearly expressed complaint topics are retained. Annotators do not remove a valid fourth topic to meet an artificial label limit. The other label is used only for defined booking, payment, policy, photo, or related residual issues; it is not used as a general uncertainty label. Positive or descriptive reviews are marked no complaint and receive no complaint-topic label."),
    407: ("The same seven", "Codebook v2 adds boundary rules and positive and negative examples for food versus cleanliness, service versus other, facility condition, value, and location access. Residual conflicts are reviewed by a third annotator or final adjudicator. Agreement before adjudication and final gold quality are recorded as different evidence stages."),
    422: ("Demo command:", "Demo command: streamlit run app_upgrade.py (complete v2 gate and v2 topic pipeline)."),
    424: ("Current topic model", "Current topic model path: models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42."),
    425: ("Latest software test", "Latest software test report: software_testing/v2_final_integration_20260807/FINAL_V2_INTEGRATION_TEST_REPORT.md."),
    426: ("The latest software", "The final report records 44 passed checks and zero failed checks. The suite covers both v2 checkpoints, tokenizers, model paths, UTF-8 multilingual behaviour, legal outputs, database evidence, human-feedback operations, compilation, and Streamlit HTTP readiness. It does not replace held-out predictive evaluation."),
    432: ("Supporting files", "Supporting files are stored in the project evidence folders. The final application is app_upgrade.py. v2 software evidence is stored in P2/software_engineering_materials/v2_final_20260807 and software_testing/v2_final_integration_20260807."),
    433: ("Round 9 main", "Final v2 controlled claim evidence: results/path_ab_native_malay_v2_20260807/PATH_AB_NATIVE_MALAY_V2_RESULT_AUDIT.md."),
    434: ("Round 11 no", "Final v2 no-complaint gate path: models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42."),
    435: ("Round 11 topic", "Final v2 topic model path: models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42."),
    437: ("Software test report", "Software test report: software_testing/v2_final_integration_20260807/FINAL_V2_INTEGRATION_TEST_REPORT.md."),
    438: ("User study", "User-study evidence remains in results/round9_user_study. Supervisor approval and final v2 deployment status are stored in P2/status_and_notes and the thesis_v2_deployment_status SQLite table."),
}


TABLE_DATA: dict[int, list[list[str]]] = {
    0: [
        ["Phase", "Activity", "Period", "Status"],
        ["Phase 1", "Collect multilingual tourism reviews and build the review warehouse", "Sem 1, 2025", "Completed"],
        ["Phase 2", "Build the leakage-safe grouped sentiment benchmark", "Sem 1, 2025", "Completed"],
        ["Phase 3", "Build and diagnose the verified single-label complaint benchmark", "Sem 2, 2025-2026", "Completed"],
        ["Phase 4", "Train MY-TourXLM-R with 30,000-step task-adaptive pretraining", "Sem 2, 2026", "Completed"],
        ["Phase 5", "Move to multi-label complaint modelling and run controlled ablations", "Sem 2, 2026", "Completed"],
        ["Phase 6", "Build Path A, lock public-source Path B, and complete blind IAA pilot", "Sem 2, 2026", "Completed"],
        ["Phase 7", "Add native Malay data and rebuild leakage-safe v2 topic and gate splits", "Sem 2, 2026", "Completed"],
        ["Phase 8", "Run v2 five-seed comparison, robustness checks, and negative experiments", "Sem 2, 2026", "Completed"],
        ["Phase 9", "Deploy complete v2, update SQLite, and pass final integration testing", "Sem 1, 2026/2027", "Completed"],
        ["Phase 10", "Final report submission and later benchmark packaging", "Sem 1, 2026/2027", "Report completed / package deferred"],
    ],
    1: [
        ["Dataset / study (year)", "Country and platform", "Domain", "Language(s)", "Task and label type", "Annotation validation and testing", "Gap relative to this study"],
        ["This study (2026)", "Malaysia; Google Play, Tripadvisor, Google Reviews, and locked Kaggle public-source reviews", "Tourism: travel apps, restaurants, hotels, attractions", "English, Chinese, native Malay, and mixed", "3-class sentiment; 7-label complaints; Path A 2,086; Path B 789 locked; native Malay 697", "Historical kappa 0.4809; blind 400-item four-rater MASI alpha 0.7553 pilot only; adjudication; zero split overlap; 5-seed paired bootstrap", "Reference point; broader public benchmark packaging is deferred"],
        ["Nawawi et al. (2024)", "Indonesia; TripAdvisor", "Attractions, hotels, restaurants", "Mainly English / translated", "ABSA with zero-shot learning; 21,390 reviews", "Validation details per paper; no matched 5-seed bootstrap", "Not Malaysia; no verified seven-label complaint benchmark"],
        ["Wen et al. (2023)", "China; online hotel reviews", "Hotels", "Chinese", "BERT and ERNIE sentiment; single-label", "Label source per paper", "Sentiment only; no code-mixing or complaint topics"],
        ["Zhang, Liu, and Egger (2024)", "International; Airbnb Experiences", "Tourism experiences", "Mainly English", "BERT-based review analysis", "Per paper", "Not a Malaysian multi-label complaint task"],
        ["Hashmi et al. (2024)", "Twitter", "General sentiment", "English and Roman Urdu code-mixed", "Transformer sentiment; single-label", "Per paper", "Code-mixed, but not tourism complaint labels"],
        ["Jin and Aletras (2021)", "Twitter", "Consumer complaints", "English", "Complaint severity", "Annotated complaint data", "Severity, not tourism topic labels"],
        ["Jin and Aletras (2020)*", "Twitter", "Complaint identification", "English", "Binary complaint detection", "Annotated complaint data", "Binary only; not multilingual tourism"],
        ["Preotiuc-Pietro et al. (2019)*", "Social media", "Complaint identification", "English", "Binary complaint detection", "Annotated data", "Foundational; not tourism or multilingual"],
        ["ASAP (Bu et al., 2021)", "China; online-to-offline platform", "Restaurant reviews", "Chinese", "18 aspects plus rating; 36,850 / 4,940 / 4,940", "Manual aspect annotation", "ABSA and rating prediction; Chinese only"],
        ["Kaggle Malaysia Restaurant Reviews (Ng, n.d.)", "Malaysia; Google Reviews and TripAdvisor", "Restaurants", "Mainly English", "Raw reviews and ratings; 222,020 + 139,764", "No original complaint-topic labels", "Supports locked Path B after independent annotation; restaurant-heavy"],
        ["M-ABSA (Wu et al., 2025)", "Multi-country public repository", "Seven domains including hotel, restaurant, sight", "21 languages including English, Chinese, Indonesian; no Malay", "Multilingual ABSA triplet extraction", "Public release; per paper", "No Malay or Malaysian code-mixed complaint benchmark"],
        ["GERestaurant (Hellwig et al., 2024)", "Germany; TripAdvisor", "Restaurants", "German", "ABSA; 3,078 reviews", "Manual annotation", "German and restaurant only"],
        ["HRAST (Andreou et al., 2023)", "European cities; Booking.com", "Hotels", "Mainly English", "Aspects, sentiments, topics; 23,113 sentences", "Human plus expert annotation", "European hotel scope; not Malaysian complaint labels"],
    ],
    3: [
        ["Data asset", "Rows", "Purpose / control"],
        ["Path A adjudicated records", "2,086", "Expanded training evidence; 1,825 complaints and 261 non-complaints."],
        ["Locked Path B public-source stream", "789", "Permanent same-domain held-out stream; 353 complaints and 436 non-complaints."],
        ["Native Malay resource", "697", "Malay expansion; 150 gate and 131 complaint-topic rows permanently held out."],
        ["Final v2 topic split", "2,583 / 476 / 475", "Train / validation / controlled test; zero normalised-text overlap."],
        ["Final v2 gate split", "2,987 / 537 / 536", "Train / validation / controlled test; zero normalised-text overlap."],
    ],
    7: [
        ["Stage", "Scientific purpose", "Final use"],
        ["Round 5", "First expanded multi-label baseline", "Establishes the task reformulation."],
        ["Rounds 6-8", "Label repair, threshold, cue, and label-correlation tests", "Ablation and negative evidence."],
        ["Round 9", "First secure controlled comparison", "Development history."],
        ["Round 10", "Frozen complaint-only external check", "Domain-shift evidence."],
        ["Round 11", "First two-stage gate and topic deployment", "Deployment history."],
        ["Final v2", "Expanded benchmark, native Malay data, and matched five-seed comparison", "Final claim and complete deployed pipeline."],
    ],
    8: [
        ["Component", "Model or file", "Role"],
        ["Direct baseline", "v2 XLM-R-ML", "Matched baseline for the final controlled claim."],
        ["Main research model", "v2 MY-TourXLM-R-ML", "Five-seed controlled claim: +0.0198 macro-F1."],
        ["Deployment gate", "v2 MY-TourXLM-R gate, seed 42", "Routes no-complaint and complaint input."],
        ["Deployment topic model", "v2 MY-TourXLM-R-ML, seed 42", "Produces seven-label topic scores in Streamlit."],
    ],
    9: [
        ["Model", "Test macro-F1", "Delta vs XLM-R-ML", "95% paired bootstrap CI", "Seed wins"],
        ["v2 XLM-R-ML", "0.6924", "reference", "-", "-"],
        ["v2 MY-TourXLM-R-ML", "0.7122", "+0.0198", "[+0.0074, +0.0322]", "5/5"],
    ],
    10: [
        ["Evaluation", "Baseline / control", "Final v2", "Difference or CI", "Interpretation"],
        ["Path B complaint subset, five seeds", "XLM-R-ML macro-F1 0.6510", "MY-TourXLM-R-ML 0.6318", "-0.0192; CI [-0.0628, 0.0196]", "No macro-F1 gain; overall matching metrics improve."],
        ["Native Malay complaints, five seeds", "XLM-R-ML supported macro-F1 0.5894", "MY-TourXLM-R-ML 0.5674", "-0.0219; CI crosses zero", "No architecture gain on this imbalanced label set."],
        ["Malay augmentation effect", "v1 MY-TourXLM-R-ML", "v2 augmented model", "Micro +0.1766; subset +0.4260; hamming -0.0755", "Strong overall and exact-match improvement; macro remains uncertain."],
        ["Path B full pipeline, seed 42", "Single-stage macro-F1 0.4411", "Two-stage macro-F1 0.5605", "+0.1194; CI [0.0922, 0.1476]", "Useful operational evidence, not a five-seed pipeline claim."],
    ],
    11: [
        ["Metric", "Value", "Interpretation"],
        ["Rows", "300 complaints", "Frozen Round 10 set; no gate negatives and no threshold tuning."],
        ["Macro-F1", "Round 9 0.3949; v2 0.3219; delta -0.0729; CI [-0.1329, -0.0139]", "Lower label-balanced transfer."],
        ["Supported-label macro-F1", "Round 9 0.4607; v2 0.3756", "Unsupported labels excluded."],
        ["Micro-F1", "0.5682 -> 0.6187; delta +0.0504", "Better overall label decisions."],
        ["Samples-F1", "0.5870 -> 0.6361; delta +0.0491", "Better per-review overlap."],
        ["Subset accuracy", "0.2700 -> 0.4033; delta +0.1333", "Better exact label-set match."],
        ["Hamming loss", "0.1838 -> 0.1538; delta -0.0300", "Fewer label errors overall."],
    ],
    12: [
        ["Component / set", "Main metric", "Additional evidence", "Use or boundary"],
        ["Path B full pipeline, n=789", "Macro-F1 0.5605", "Subset 0.6781; hamming 0.0579", "Seed-42 operational result."],
        ["Path B gate", "F1 0.8733", "353 complaints; 436 non-complaints", "Measures mixed-stream routing."],
        ["Native Malay held-out, n=150", "Macro-F1 0.4821", "Subset 0.7667", "Topic support is highly imbalanced."],
        ["Controlled rows unseen by Round 11, n=138", "Macro-F1 0.6160", "Subset 0.4638", "Cross-generation seed-42 check only."],
        ["Hybrid candidate", "Rejected", "Lower than complete v2 on native Malay", "Negative experimental evidence."],
    ],
    14: [
        ["Test group", "Result", "Purpose"],
        ["Model and tokenizer artifacts", "Pass", "Both complete v2 checkpoints and default paths exist."],
        ["UTF-8 multilingual regression", "Pass", "English, Chinese, Malay, bilingual, trilingual, contrast, recovery, and positive cases."],
        ["Output contract", "Pass", "Legal labels, probability ranges, and gate routing."],
        ["Database and feedback", "Pass", "v2 status table and insert-read-delete flow."],
        ["Application", "Pass", "Python compile and Streamlit default-path HTTP 200."],
        ["Total", "44 passed, 0 failed", "Integration evidence, not predictive accuracy."],
    ],
    15: [
        ["Experiment", "Purpose", "Observed result", "Final decision"],
        ["Per-label threshold calibration", "Improve label decisions without changing the encoder.", "Helped selected metrics but did not remove transfer limits.", "Keep validation-only thresholds; never tune held-out sets."],
        ["Cue feature model", "Add symbolic wording cues.", "Pilot trend positive; five-seed result not secure.", "Not selected."],
        ["Label-correlation model", "Model dependency between labels.", "Underperformed direct MY-TourXLM-R-ML.", "Report as a negative finding."],
        ["Domain-gated, DAG, and focal-loss variants", "Test domain signals and alternative loss.", "No stable advantage over the simpler encoder design.", "Do not add unnecessary complexity."],
        ["Round 11 deployment", "Test a no-complaint gate in the app.", "Established practical routing value.", "Keep as development history."],
        ["v2 gate + Round 11 topic hybrid", "Retain new gate while reusing old topic head.", "Lost much of the native Malay benefit.", "Rejected."],
        ["Complete v2 gate + v2 topic", "Use one consistent final generation.", "Best decision across controlled, Path B, and Malay evidence, with Round 10 limits.", "Final deployed pipeline."],
    ],
    16: [
        ["Contribution", "Final evidence"],
        ["Leakage-safe multilingual benchmark workflow", "Grouped sentiment split plus adjudicated Path A, locked public Path B, native Malay data, and zero-overlap v2 splits."],
        ["Domain-adapted multilingual encoder", "MY-TourXLM-R after 30,000-step tourism-domain TAPT."],
        ["Final multi-label model claim", "v2 macro-F1 0.7122 vs 0.6924; delta +0.0198; CI excludes zero; 5/5 wins."],
        ["Robustness evidence", "Path B, native Malay, and Round 10 show both gains and transfer limits."],
        ["Complete applied prototype", "v2 gate plus v2 topic, SQLite, Streamlit, user study, and 44 passed integration checks."],
    ],
    17: [
        ["Post-thesis extension", "Reason"],
        ["Package and document the derived benchmark for public release", "Supervisor approved the current public-data evaluation for P2; release work can follow for a journal or conference."],
        ["Collect a larger independent cross-platform and cross-time set", "This can test transfer beyond the same-domain Path B stream."],
        ["Refine the other label and location_access boundaries", "These categories remain broad or prone to over-prediction."],
        ["Balance native Malay and Chinese label support", "Current language coverage is improved but still uneven by topic."],
        ["Evaluate domain adaptation on a newly locked external set", "Round 10 shows that external transfer is not solved."],
    ],
}


def replace_paragraph(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    if paragraph.style.name == "Normal":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def update_paragraphs(doc: Document) -> None:
    if len(doc.paragraphs) != 439:
        raise RuntimeError(f"Unexpected paragraph count: {len(doc.paragraphs)}")
    for index, (expected_prefix, replacement) in PARAGRAPH_UPDATES.items():
        current = " ".join(doc.paragraphs[index].text.split())
        if not current.startswith(expected_prefix):
            raise RuntimeError(
                f"Paragraph {index} changed. Expected prefix {expected_prefix!r}, got {current[:120]!r}"
            )
        replace_paragraph(doc.paragraphs[index], replacement)


def set_table(table, rows: list[list[str]]) -> None:
    while len(table.rows) < len(rows):
        table.add_row()
    while len(table.rows) > len(rows):
        table._tbl.remove(table.rows[-1]._tr)
    for row_index, values in enumerate(rows):
        if len(table.rows[row_index].cells) != len(values):
            raise RuntimeError(
                f"Table column mismatch at row {row_index}: "
                f"{len(table.rows[row_index].cells)} != {len(values)}"
            )
        for cell, value in zip(table.rows[row_index].cells, values):
            cell.text = value
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)
    for run in table.rows[0].cells[0].paragraphs[0].runs:
        run.font.bold = True
    for cell in table.rows[0].cells:
        for run in cell.paragraphs[0].runs:
            run.font.bold = True


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:tblHeader")) is None:
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "true")
        tr_pr.append(header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def style_table_cell(cell, *, size: float = 10, bold: bool = False) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(size)
            run.font.bold = bold


def merge_public_dataset_comparison(table, rows: list[list[str]]) -> None:
    """Combine closely related fields so the comparison remains readable in portrait layout."""
    visual_widths = [0.95, 1.40, 0.85, 1.80, 1.20]
    header = [
        "Dataset / study (year)",
        "Source, platform, and domain",
        "Language(s)",
        "Task, labels, validation, and testing",
        "Limitation and relevance",
    ]

    for row_index, row in enumerate(table.rows):
        values = rows[row_index]
        cells = list(row.cells)
        source_and_domain = cells[1].merge(cells[2])
        task_and_evidence = cells[4].merge(cells[5])

        merged_values = header if row_index == 0 else [
            values[0],
            f"{values[1]}; {values[2]}",
            values[3],
            f"{values[4]}; {values[5]}",
            values[6],
        ]
        visual_cells = [cells[0], source_and_domain, cells[3], task_and_evidence, cells[6]]
        for cell, value, width in zip(visual_cells, merged_values, visual_widths):
            cell.text = value
            cell.width = Inches(width)
            style_table_cell(cell, size=9, bold=row_index == 0)

    table.autofit = False


def format_tables_and_captions(doc: Document) -> None:
    for paragraph in doc.paragraphs:
        if paragraph.style.name == "Caption" or paragraph.text.strip().startswith(("Table ", "Figure ")):
            paragraph.paragraph_format.keep_with_next = True

    for table in doc.tables:
        if not table.rows:
            continue
        set_repeat_table_header(table.rows[0])
        for paragraph in table.rows[0].cells[0].paragraphs:
            paragraph.paragraph_format.keep_with_next = True
        for cell in table.rows[0].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
        for row in table.rows:
            prevent_row_split(row)


def format_back_matter(doc: Document) -> None:
    paragraph_by_text = {paragraph.text.strip(): paragraph for paragraph in doc.paragraphs}
    for heading in [
        "References",
        "List of Publications and Papers Presented",
        "Appendix A: Annotation Codebook (7-label complaint topics + 3-class sentiment)",
        "Appendix B: LLM Zero-Shot Prompt Template",
        "Appendix C: Prototype, Database, and Demo Paths",
        "Appendix D: Model, User Study, and Deployment Evidence",
    ]:
        paragraph = paragraph_by_text.get(heading)
        if paragraph is None:
            raise RuntimeError(f"Back-matter heading not found: {heading}")
        paragraph.paragraph_format.page_break_before = True

    references_heading = paragraph_by_text["References"]
    references_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

    paragraphs = doc.paragraphs
    references_index = next(
        index for index, paragraph in enumerate(paragraphs) if paragraph.text.strip() == "References"
    )
    publications_index = next(
        index
        for index, paragraph in enumerate(paragraphs)
        if paragraph.text.strip() == "List of Publications and Papers Presented"
    )
    for paragraph in paragraphs[references_index + 1 : publications_index]:
        if not paragraph.text.strip():
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1
            continue
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.5)
        paragraph.paragraph_format.line_spacing = 2
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)


def update_tables(doc: Document) -> None:
    if len(doc.tables) != 19:
        raise RuntimeError(f"Unexpected table count: {len(doc.tables)}")
    for index, rows in TABLE_DATA.items():
        set_table(doc.tables[index], rows)
    merge_public_dataset_comparison(doc.tables[1], TABLE_DATA[1])
    format_tables_and_captions(doc)


def patch_media(docx_path: Path) -> None:
    replacements = {
        "word/media/image2.png": FIGURE_DIR / "v2_controlled_model_comparison.png",
        "word/media/image3.png": FIGURE_DIR / "v2_final_deployment_architecture.png",
        "word/media/image4.png": SCREENSHOT,
    }
    for source in replacements.values():
        if not source.exists():
            raise FileNotFoundError(source)

    with tempfile.TemporaryDirectory(prefix="p2_v2_media_") as temp_dir:
        temp = Path(temp_dir)
        extracted = temp / "unzipped"
        with zipfile.ZipFile(docx_path, "r") as archive:
            archive.extractall(extracted)
        for target, source in replacements.items():
            shutil.copy2(source, extracted / target)
        rebuilt = temp / "rebuilt.docx"
        with zipfile.ZipFile(rebuilt, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(extracted.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(extracted).as_posix())
        shutil.copy2(rebuilt, docx_path)


def resize_report_images(doc) -> None:
    """Keep the full-page prototype screenshot and its caption together."""
    if len(doc.inline_shapes) < 4:
        raise ValueError("Expected four inline report images")
    screenshot = doc.inline_shapes[3]
    aspect_ratio = screenshot.height / screenshot.width
    screenshot.width = Inches(5.8)
    screenshot.height = int(screenshot.width * aspect_ratio)


def main() -> None:
    for path in [SOURCE, FIGURE_DIR / "v2_controlled_model_comparison.png", FIGURE_DIR / "v2_final_deployment_architecture.png", SCREENSHOT]:
        if not path.exists():
            raise FileNotFoundError(path)
    doc = Document(SOURCE)
    update_paragraphs(doc)
    update_tables(doc)
    format_back_matter(doc)
    resize_report_images(doc)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    patch_media(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
