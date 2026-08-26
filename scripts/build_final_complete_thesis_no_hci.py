from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "P2" / "reports" / "YANG_JIONG_P2_FINAL_FULL_NO_HCI_2026-05-20.docx"
OUT = ROOT / "P2" / "reports" / "YANG_JIONG_FINAL_THESIS_COMPLETE_NO_HCI_2026-05-20.docx"
ARCHIVE_DOCX = ROOT / "P2" / "archives" / OUT.name
PACK = ROOT / "P2" / "archives" / "FINAL_THESIS_COMPLETE_NO_HCI_2026-05-20_pack.zip"


ABSTRACT = (
    "Online tourism reviews are an important source of service feedback for Malaysia. "
    "This study investigates how multilingual natural language processing can turn Malaysian tourism reviews into useful sentiment and complaint signals for service monitoring. "
    "The data contains 21,532 public reviews from Google Play, Tripadvisor, and Google Reviews. "
    "The first task is three-class sentiment classification. The second and main task is multi-label complaint topic identification across food, service, facility_condition, cleanliness, value, location_access, and other. "
    "The study first builds a verified trilingual complaint benchmark and then adapts XLM-R to Malaysian tourism text through task-adaptive masked language model pretraining. "
    "The resulting encoder, MY-TourXLM-R, is extended with a sigmoid multi-label head as MY-TourXLM-R-ML. "
    "The main statistical result uses the Round 9 multi-label experiment. On the controlled test split, MY-TourXLM-R-ML reaches a macro-F1 of 0.6877, compared with 0.6728 for XLM-R-ML. "
    "The paired bootstrap 95% confidence interval for the macro-F1 difference is [0.0030, 0.0263], and the proposed model wins in all five random seeds. "
    "This supports a statistically secure improvement in the controlled test setting. "
    "On the natural audit set, macro-F1 is almost unchanged, but subset accuracy improves by 0.0426 and hamming loss decreases by 0.0080. "
    "A newly collected Round 10 audit-like set shows lower performance, which indicates real domain shift across new review streams. "
    "For deployment, the final Streamlit prototype uses a Round 11 two-stage pipeline with a no complaint gate and a multi-label topic model. "
    "The prototype is backed by SQLite, passes 19 software checks, and is evaluated through 34 user questionnaire records and 160 task judgements. "
    "The study contributes a Malaysian multilingual tourism review benchmark, a domain adapted XLM-R encoder, a statistically validated multi-label complaint model, an external robustness check, and a tested applied NLP prototype."
)

ABSTRAK = (
    "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk Malaysia. "
    "Kajian ini mengkaji cara pemprosesan bahasa semula jadi pelbagai bahasa boleh menukar ulasan pelancongan Malaysia kepada isyarat sentimen dan aduan yang berguna untuk pemantauan perkhidmatan. "
    "Data kajian mengandungi 21,532 ulasan awam daripada Google Play, Tripadvisor, dan Google Reviews. "
    "Tugas pertama ialah klasifikasi sentimen tiga kelas. Tugas utama ialah pengenalpastian topik aduan pelbagai label bagi makanan, perkhidmatan, keadaan kemudahan, kebersihan, nilai, akses lokasi, dan lain-lain. "
    "Kajian ini membina penanda aras aduan tiga bahasa yang disahkan dan menyesuaikan XLM-R kepada teks pelancongan Malaysia melalui pralatihan model bahasa bertopeng. "
    "Pengekod yang terhasil, MY-TourXLM-R, dilanjutkan dengan kepala klasifikasi sigmoid pelbagai label sebagai MY-TourXLM-R-ML. "
    "Keputusan statistik utama menggunakan eksperimen Round 9. Dalam set ujian terkawal, MY-TourXLM-R-ML mencapai macro-F1 0.6877, berbanding 0.6728 untuk XLM-R-ML. "
    "Selang keyakinan bootstrap berpasangan 95% bagi perbezaan macro-F1 ialah [0.0030, 0.0263], dan model cadangan menang dalam semua lima benih rawak. "
    "Dalam set audit semula jadi, macro-F1 hampir tidak berubah, tetapi subset accuracy meningkat sebanyak 0.0426 dan hamming loss menurun sebanyak 0.0080. "
    "Set audit baharu Round 10 menunjukkan prestasi lebih rendah, yang menandakan peralihan domain dalam aliran ulasan baharu. "
    "Untuk penggunaan sistem, prototaip Streamlit akhir menggunakan saluran dua peringkat Round 11 dengan pengesan tiada aduan dan model topik pelbagai label. "
    "Prototaip ini disokong oleh SQLite, lulus 19 semakan perisian, dan dinilai melalui 34 rekod soal selidik pengguna serta 160 penilaian tugasan. "
    "Kajian ini menyumbang penanda aras ulasan pelancongan Malaysia pelbagai bahasa, pengekod XLM-R tersuai domain, model aduan pelbagai label yang disahkan secara statistik, semakan keteguhan luaran, dan prototaip NLP gunaan yang diuji."
)

KEYWORDS = "Keywords: multilingual text mining, multi-label complaint topic identification, Malaysian tourism reviews, domain adapted XLM-R, paired bootstrap confidence intervals, Streamlit prototype"
KATA = "Kata kunci: perlombongan teks pelbagai bahasa, pengenalpastian topik aduan pelbagai label, ulasan pelancongan Malaysia, XLM-R tersuai domain, selang keyakinan bootstrap berpasangan, prototaip Streamlit"

RESEARCH_LOOP_PARAGRAPHS = {
    "1.2 Research Motivation": (
        "The study is organised as a closed applied AI research loop, not as a sequence of unrelated model trials. "
        "The loop starts from a practical failure mode in tourism review analysis: one review can contain several complaint issues, but a single-label classifier can only return one topic. "
        "The study then changes the task definition, builds verified labels, trains a domain adapted multilingual encoder, compares it with a direct baseline, checks external robustness, deploys the model in a prototype, and uses user feedback and software tests to judge whether the output can support real review inspection."
    ),
    "3.1 Research Design": (
        "The research design follows six linked steps. "
        "First, the study defines the operational problem in Malaysian tourism review monitoring. "
        "Second, it diagnoses the single-label failure mode through annotation and error analysis. "
        "Third, it reformulates complaint topic identification as a multi-label task. "
        "Fourth, it tests the proposed model against a matched XLM-R-ML baseline with five seeds and paired bootstrap confidence intervals. "
        "Fifth, it checks robustness on natural and newly collected audit-like data. "
        "Sixth, it connects the model to a Streamlit and SQLite prototype and evaluates the prototype with users and software tests."
    ),
    "4.1 From Single-label Diagnosis to Multi-label Modelling": (
        "Chapter 4 tests whether this loop holds in practice. "
        "The controlled test result answers the model comparison question. "
        "The natural audit and external audit-like results answer the robustness question. "
        "The Round 11 prototype, user study, and software tests answer the applied system question. "
        "This structure keeps the evidence aligned with the original problem instead of treating each experiment as an isolated score."
    ),
    "5.1 Research Closure and Main Finding": (
        "The value of this study is not a single score increase alone. "
        "The value is that the task definition, labelled benchmark, model comparison, robustness check, prototype deployment, user evaluation, and software testing all point to the same conclusion: multilingual tourism complaint analysis needs a multi-label and application-aware design. "
        "This is the main research closure of the thesis."
    ),
}

ABLATION_TABLE_ROWS = [
    ["Experiment", "Purpose", "Observed result", "Final decision"],
    [
        "Per-label threshold calibration",
        "Test whether decision rules can improve multi-label outputs without changing the model.",
        "It improved selected metrics but did not solve the natural-audit gap by itself.",
        "Kept validation-tuned per-label thresholds as the default decision rule.",
    ],
    [
        "Longer sequence length and longer training",
        "Check whether longer reviews need more context and more training epochs.",
        "Some absolute scores improved, but gains were not always statistically secure across splits.",
        "Used only when the setting was stable in the final controlled comparison.",
    ],
    [
        "Cue feature model",
        "Add symbolic complaint cues to help with ambiguous wording.",
        "The pilot showed a positive trend, but the five-seed result was not statistically secure.",
        "Not selected as the final research model.",
    ],
    [
        "Label correlation model",
        "Model dependency between complaint labels.",
        "It underperformed the direct MY-TourXLM-R-ML model on the controlled test split.",
        "Reported as a negative finding.",
    ],
    [
        "No complaint gate",
        "Avoid forcing positive or neutral reviews into complaint topics in the demo.",
        "It improved practical routing, but it is not the main statistically significant model claim.",
        "Used in the Round 11 deployment prototype only.",
    ],
    [
        "Domain-gated, DAG, and focal-loss variants",
        "Test whether explicit domain signals or loss changes improve the complaint model.",
        "They did not provide stable gains over the simpler encoder-based design.",
        "Reported as negative evidence against unnecessary model complexity.",
    ],
]

ABLATION_DISCUSSION_PARAGRAPHS = [
    (
        "The ablation results are important because they explain why the final study does not simply add a more complex model block. "
        "Per-label threshold calibration helped selected metrics, but it did not remove the natural-audit gap. "
        "Longer sequence length and longer training improved some absolute scores, but the gains were not stable enough to become the central claim. "
        "These results show that decision rules and training settings are useful controls, but they are not the main research contribution."
    ),
    (
        "The cue feature model and the label correlation model were also not selected as the final research model. "
        "The cue feature model gave a positive trend in the pilot run, but the five-seed result was not statistically secure. "
        "The label correlation model tested whether explicit label dependency modelling could improve multi-label prediction, but it underperformed the direct MY-TourXLM-R-ML model on the controlled test split. "
        "For this reason, the simpler MY-TourXLM-R-ML design is kept as the main research model."
    ),
    (
        "Round 11 is kept as the deployment model rather than the main statistical claim. "
        "It adds a no complaint gate, which is useful for real dashboard input because not every review should be forced into a complaint topic. "
        "However, the Round 11 comparison against XLM-R-ML has a controlled-test confidence interval that narrowly crosses zero. "
        "Therefore, Round 9 remains the safest statistically secure model comparison, while Round 11 is reported as a practical deployment upgrade."
    ),
    (
        "Overall, these negative findings support the research interpretation. "
        "The main bottleneck is not only model architecture. "
        "The stronger issues are task definition, label quality, multi-label ambiguity, and external domain shift. "
        "The final model choice is therefore based on the full research loop: define the real failure mode, repair the labels, test a fair baseline comparison, check external robustness, and then deploy the safest version in the prototype."
    ),
]


EXACT_REPLACEMENTS = {
    "DISSERTATION SUBMITTED IN PARTIALFULFILMENT OF THE REOUIREMENTS FOR THEDEGREE OF MASTER OF ARTIFICIAL INTELLIGENCEFACULTY OF COMPUTER SCIENCE AND INFORMATION TECHNOLOGY":
        "DISSERTATION SUBMITTED IN PARTIAL FULFILMENT OF THE REQUIREMENTS FOR THE DEGREE OF MASTER OF ARTIFICIAL INTELLIGENCE, FACULTY OF COMPUTER SCIENCE AND INFORMATION TECHNOLOGY",
    "Table 4.1: P2 development stages from Round 5 to Round 11.\t63": "Table 4.1: Model and data development stages from Round 5 to Round 11.\t63",
    "Table 5.1: Final P2 contribution summary.\t73": "Table 5.1: Final contribution summary.\t73",
    "Table 5.2: Future work after P2.\t74": "Table 5.2: Future work.\t74",
    "Appendix C: P1 Proof-of-Concept Model, Database, and Demo Paths": "Appendix C: Prototype, Database, and Demo Paths",
    "Appendix D: P2 Model, User Study, and Deployment Evidence": "Appendix D: Model, User Study, and Deployment Evidence",
    "1.8 Latest Round 5 Update": "1.8 Multi-label Data and Model Development",
    "3.5.1 Current P1 Upgraded Model Candidate: MY-TourXLM-R-ML": "3.5.1 Final Multi-label Complaint Topic Model: MY-TourXLM-R-ML",
    "CHAPTER 4: P2 Results and System Evaluation": "CHAPTER 4: Results and System Evaluation",
    "4.1 Why P2 Extends P1": "4.1 From Single-label Diagnosis to Multi-label Modelling",
    "Table 4.1: P2 development stages from Round 5 to Round 11.": "Table 4.1: Model and data development stages from Round 5 to Round 11.",
    "5.1 What P2 Adds Beyond P1": "5.1 Research Closure and Main Finding",
    "5.5 Final P2 Contributions": "5.5 Final Contributions",
    "Table 5.1: Final P2 contribution summary.": "Table 5.1: Final contribution summary.",
    "Table 5.2: Future work after P2.": "Table 5.2: Future work.",
}

SPECIFIC_PARAGRAPHS = {
    "Online tourism reviews are an important source of service feedback for Malaysia.": ABSTRACT,
    "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk Malaysia.": ABSTRAK,
    "Keywords:": KEYWORDS,
    "Kata kunci:": KATA,
    "A Streamlit research prototype backed by a local SQLite database is used as a proof-of-concept demonstration of the proposed NLP workflow. Detailed prototype implementation, full database schema, deployment pipeline, and the expanded software test suite are treated as P2 implementation work and are not the focus of this P1 submission.": (
        "A Streamlit research prototype backed by a local SQLite database is used to demonstrate the proposed NLP workflow. "
        "The final prototype links review input, no complaint detection, multi-label complaint topic prediction, database storage, model evidence, and management response support. "
        "This makes the project a full applied AI workflow rather than an offline model comparison only."
    ),
    "Scope boundary between P1 and P2: this P1 submission reports the Round 5 expanded-1500 multi-label research model (MY-TourXLM-R-ML) and a proof-of-concept Streamlit + SQLite prototype that passes four focused software tests. Later engineering updates, including the Round 11 deployment pipeline, the complaint gate component, and the expanded 19-check software test suite, are treated as P2 implementation work and are not claimed as P1 results.": (
        "The final scope includes the sentiment benchmark, the verified complaint topic benchmark, the multi-label extension, the Round 9 statistical model result, the Round 10 external audit-like check, and the Round 11 deployment prototype. "
        "The prototype uses Streamlit and SQLite and passes 19 focused software checks. "
        "The report therefore covers both the research model and the deployed demonstration system."
    ),
    "The current version of the project adds a Round 5 multi-label extension. This update does not replace the original research direction. It strengthens it. The earlier single-label complaint model, MY-TourXLM-R, reached a test macro-F1 of 0.6549 versus 0.6430 for vanilla XLM-R (忖 = +0.0119), but the paired bootstrap 95% confidence interval marginally crossed zero, so the trend was stable but not statistically significant. The error analysis then showed why it was difficult: many reviews contain more than one valid complaint topic. A review can mention slow service, dirty facilities, and poor value in the same text. A forced single-label task loses this structure.": (
        "The multi-label extension follows directly from the error analysis. "
        "The earlier single-label complaint model, MY-TourXLM-R, reached a test macro-F1 of 0.6549 versus 0.6430 for vanilla XLM-R (delta = +0.0119), but the paired bootstrap 95% confidence interval marginally crossed zero. "
        "This was a useful diagnostic result. It showed that encoder adaptation alone was not the full answer. "
        "Many reviews contain more than one valid complaint topic. A review can mention slow service, dirty facilities, and poor value in the same text. "
        "A forced single-label task loses this structure."
    ),
    "The current P1 upgraded model candidate is MY-TourXLM-R-ML. It keeps the domain adapted MY-TourXLM-R encoder and changes the output layer to a sigmoid multi-label head. The direct baseline is XLM-R-ML, which uses the same multi-label head on top of vanilla xlm-roberta-base. This design keeps the comparison fair because the two models differ mainly in the encoder weights.": (
        "The final research model is MY-TourXLM-R-ML. "
        "It keeps the domain adapted MY-TourXLM-R encoder and changes the output layer to a sigmoid multi-label head. "
        "The direct baseline is XLM-R-ML, which uses the same multi-label head on top of vanilla xlm-roberta-base. "
        "This design keeps the comparison fair because the two models differ mainly in the encoder weights."
    ),
    "The latest Round 5 expanded-1500 experiment gives the strongest preliminary model finding in this P1. MY-TourXLM-R-ML improves over XLM-R-ML on the controlled test split, with a paired bootstrap 95% confidence interval that does not cross zero. The earlier single-label MY-TourXLM-R result remains important as the stage that exposed the multi-label problem. The Round 5 multi-label extension is reported here as a preliminary upgrade after the original P1 design. It provides 1,500 adjudicated multi-label rows and an expanded 2,040-row training set. This update supports the planned P2 direction, where MY-TourXLM-R-ML is treated as the current P1 upgraded model candidate; the final thesis model will be selected in P2 after repeated-split validation, additional adjudication checks, deployment testing, and full software evaluation. Repeated-split validation, deployment testing, and the final software evaluation are reported as P2 deliverables.": (
        "The Round 5 expanded-1500 experiment is the first strong multi-label finding. "
        "It provides 1,500 adjudicated multi-label rows and an expanded 2,040-row training set. "
        "Later rounds repair labels, add targeted difficult cases, and separate the research model from the deployment model. "
        "The final statistical claim uses Round 9 because it gives the cleanest controlled comparison against XLM-R-ML. "
        "The final prototype uses Round 11 because it adds a no complaint gate and behaves more safely for real dashboard input."
    ),
    "The complaint topic task compares the following models under identical conditions on the Round 4 verified gold benchmark. This section describes the Round 4 single-label models that established the original benchmark; the Round 5 multi-label extension and the current P1 upgraded model candidate, MY-TourXLM-R-ML, are described in ∫3.5.1.": (
        "The complaint topic task compares models in two stages. "
        "The first stage uses the Round 4 single-label benchmark to establish the original complaint classification baseline. "
        "The second stage uses the multi-label benchmark to compare XLM-R-ML and MY-TourXLM-R-ML under matched settings. "
        "The final multi-label model is described in Section 3.5.1."
    ),
    "The current P1 upgraded model candidate is MY-TourXLM-R-ML. It is not yet treated as the final thesis model. The final model will be selected in P2 after repeated-split validation, additional adjudication checks, deployment testing, and full software evaluation. Architecturally, MY-TourXLM-R-ML uses the MY-TourXLM-R encoder and replaces the old single-label softmax classifier with a sigmoid multi-label classifier. The output layer has seven units, one for each complaint topic: food, service, facility_condition, cleanliness, value, location_access, and other. Each unit returns one probability.": (
        "MY-TourXLM-R-ML is the final research model for the complaint topic task. "
        "Architecturally, it uses the MY-TourXLM-R encoder and replaces the old single-label softmax classifier with a sigmoid multi-label classifier. "
        "The output layer has seven units, one for each complaint topic: food, service, facility_condition, cleanliness, value, location_access, and other. "
        "Each unit returns one probability. This design directly matches the real problem, because one review may contain more than one complaint topic."
    ),
    "A proof-of-concept Streamlit prototype with a local SQLite database is implemented to demonstrate that the proposed multi-label complaint topic model can be served to end users. The prototype loads the Round 5 expanded-1500 MY-TourXLM-R-ML checkpoint and passes four focused software tests that cover model files, database tables, prediction examples, and Streamlit launch. This prototype is presented as a P1 proof-of-concept only. The full deployment pipeline, complete database schema, the complaint gate component, the Round 11 engineering updates, and the expanded 19-check software test suite are outside the P1 scope and are planned as part of the later implementation and demonstration stage.": (
        "A Streamlit prototype with a local SQLite database is implemented to demonstrate that the proposed workflow can be served to end users. "
        "The final prototype uses the Round 11 deployment pipeline. It first runs a no complaint gate and then applies the multi-label complaint topic model when the review is complaint-like. "
        "The software test suite contains 19 focused checks that cover model files, database evidence, prediction behaviour, import checks, human feedback storage, and Streamlit launch readiness."
    ),
    "P1 established the main corpus, the sentiment task, the complaint topic benchmark, the MY-TourXLM-R encoder, and the first working prototype. P2 does not replace those parts. P2 extends them by fixing the main weakness found in P1: many tourism reviews contain more than one complaint topic.": (
        "The research begins with a clear failure mode. A single-label complaint classifier forces each review into one topic, but many tourism reviews contain several issues at the same time. "
        "The final study keeps the original corpus, sentiment benchmark, complaint topic benchmark, and MY-TourXLM-R encoder, but reformulates the main complaint task as multi-label prediction."
    ),
    "The P2 work therefore moves the complaint topic task from single-label prediction toward a multi-label setting. This change is practical. A review can complain about slow service, dirty rooms, and poor value at the same time. A manager needs all of those signals, not only the strongest one.": (
        "This change is practical. A review can complain about slow service, dirty rooms, and poor value at the same time. "
        "A manager needs all of those signals, not only the strongest one. "
        "The model is therefore evaluated not only by label-wise F1, but also by subset accuracy and hamming loss, which measure whether the predicted topic set is useful as a whole."
    ),
    "P2 separates the research model from the deployment model. This separation is important. The research claim needs the cleanest statistical comparison. The deployed prototype needs safer practical behaviour for real review input. Round 9 is therefore used as the main statistical claim, while Round 11 is used in the software prototype.": (
        "The study separates the research model from the deployment model. This separation is important. "
        "The research claim needs the cleanest statistical comparison. The deployed prototype needs safer practical behaviour for real review input. "
        "Round 9 is therefore used as the main statistical claim, while Round 11 is used in the software prototype."
    ),
    "Round 9 is the main P2 research result. It compares MY-TourXLM-R-ML with XLM-R-ML under the same controlled test split and five random seeds. The result supports the claim that the domain adapted encoder is useful in the multi-label complaint setting.": (
        "Round 9 is the main statistical result. It compares MY-TourXLM-R-ML with XLM-R-ML under the same controlled test split and five random seeds. "
        "The result supports the claim that the domain adapted encoder is useful in the multi-label complaint setting."
    ),
    "P2 changes the study from a strong progress report into a fuller applied AI thesis. P1 proved that the project direction was valid. P2 repairs the main task definition, adds stronger labels, tests a main statistical claim, checks new external data, evaluates the prototype with users, and documents software evidence.": (
        "The final study forms a complete applied AI research loop. It starts from a real problem definition, identifies the single-label failure mode, repairs the label structure, tests a controlled model claim, checks new external data, evaluates the prototype with users, and documents software evidence. "
        "The model is important, but it is not the whole contribution. The contribution is the full path from problem definition to deployable evidence."
    ),
}

LONG_REPLACEMENTS = {
    "All complaint topic neural models share the following fine-tuning settings for fair comparison. Earlier Round 4 complaint-topic neural models used AdamW, learning rate 2e-5, weight decay 0.01, per-device batch size 16, gradient accumulation 2 (effective batch size 32), max sequence length 192, warmup ratio 0.08, up to 8 epochs, early-stopping patience of 2 epochs on validation macro-F1, and mixed precision FP16 on a Colab GPU. The specific Round 5 multi-label result cited in this P1 comes from the expanded1500 five-seed configuration with max sequence length 192 and per-label thresholds (seeds 13, 42, 77, 123, 3407), reusing the Round 4 training framework. A second Round 5 configuration with max sequence length 256 and twelve epochs was also run, but its numbers are not the ones cited in this P1; only the len-192 per-label five-seed configuration is reported here. Hardware varied across pilot and expanded runs and is therefore reported as Colab GPU rather than a fixed T4-only setting.": (
        "All complaint topic neural models share matched fine-tuning settings for fair comparison. "
        "The Round 4 single-label models use AdamW, learning rate 2e-5, weight decay 0.01, per-device batch size 16, gradient accumulation 2, max sequence length 192, warmup ratio 0.08, early stopping on validation macro-F1, and mixed precision on Colab GPU. "
        "The multi-label experiments use the same training framework and add per-label threshold selection on the validation set. "
        "The main research comparison uses the Round 9 five-seed len-256 configuration with 12 maximum epochs, patience 3, and seeds 13, 42, 77, 123, and 3407. "
        "Hardware varied across pilot and expanded runs, so it is reported as Colab GPU rather than one fixed device."
    ),
    "The controlled element of the design is what is not changed. The transformer architecture remains exactly as xlm-roberta-base. Only the encoder weights are updated through in-domain MLM, and the classification head is changed from softmax to sigmoid. This keeps MY-TourXLM-R-ML directly comparable to its baseline, with TAPT as the only varied factor. The proposed improvement is evaluated against five-seed paired bootstrap 95% CIs that must exclude zero, two-round Cohen's kappa for inter-annotator agreement, and a 258-row audit set held out from the 528-row test set. This P1 reports preliminary Round 5 multi-label evidence. P2 will decide whether MY-TourXLM-R-ML becomes the final thesis model after repeated-split validation, additional annotation checks, final deployment testing, and full software evaluation.": (
        "The controlled element of the design is what is not changed. "
        "The transformer architecture remains exactly as xlm-roberta-base. Only the encoder weights are updated through in-domain MLM, and the classification head is changed from softmax to sigmoid. "
        "This keeps MY-TourXLM-R-ML directly comparable to XLM-R-ML, with TAPT as the main varied factor. "
        "The proposed improvement is evaluated with five random seeds, paired bootstrap 95% confidence intervals, inter-annotator agreement checks, controlled test evaluation, natural audit evaluation, an external audit-like stress test, and final software testing."
    ),
    "The final final result is not only a small model change. It is a complete applied AI pipeline for multilingual Malaysian tourism reviews. The study contributes a benchmark, a domain adapted encoder, a multi-label complaint model, an external robustness check, a tested Streamlit prototype, user study evidence, and software testing evidence. The main research claim remains Round 9. The deployed system uses Round 11. This distinction makes the final thesis more rigorous and easier to defend.": (
        "This study presents a complete applied AI workflow for multilingual Malaysian tourism review analysis. "
        "The workflow includes a verified complaint topic benchmark, a domain adapted multilingual encoder, a multi-label complaint topic model, an external robustness check, a Streamlit prototype, user evaluation, and software testing evidence. "
        "The main statistical claim is based on the Round 9 model comparison, while the deployed prototype uses the Round 11 two-stage pipeline. "
        "This separation keeps the research claim statistically controlled and keeps the prototype suitable for practical use."
    ),
}


def set_paragraph_text(paragraph, text: str) -> None:
    if not paragraph.runs:
        paragraph.add_run(text)
        return
    paragraph.runs[0].text = text
    for run in paragraph.runs[1:]:
        run.text = ""


def add_hyperlink(paragraph, url: str, text: str):
    rel_id = paragraph.part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(color)
    r_pr.append(underline)
    run.append(r_pr)
    text_el = OxmlElement("w:t")
    text_el.text = text
    run.append(text_el)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    return hyperlink


def hyperlink_urls_in_paragraph(paragraph) -> None:
    text = paragraph.text
    if "http://" not in text and "https://" not in text:
        return
    matches = list(re.finditer(r"https?://[^\s)]+", text))
    if not matches:
        return
    style = paragraph.style
    alignment = paragraph.alignment
    for child in list(paragraph._p):
        paragraph._p.remove(child)
    pos = 0
    for match in matches:
        prefix = text[pos:match.start()]
        if prefix:
            run = paragraph.add_run(prefix)
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)
        add_hyperlink(paragraph, match.group(0), match.group(0))
        pos = match.end()
    suffix = text[pos:]
    if suffix:
        run = paragraph.add_run(suffix)
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)
    paragraph.style = style
    paragraph.alignment = alignment


def normalize_text(text: str) -> str:
    if text in EXACT_REPLACEMENTS:
        text = EXACT_REPLACEMENTS[text]
    if text in SPECIFIC_PARAGRAPHS:
        return SPECIFIC_PARAGRAPHS[text]
    if text in LONG_REPLACEMENTS:
        return LONG_REPLACEMENTS[text]

    replacements = [
        ("P1 built the foundation", "The initial stage built the foundation"),
        ("P2 extends", "The final stage extends"),
        ("P2 changes", "The final study changes"),
        ("P2 separates", "The study separates"),
        ("P2 work", "The final work"),
        ("P2 result", "final result"),
        ("P2 research result", "main research result"),
        ("P2 contribution", "final contribution"),
        ("P2 contributions", "final contributions"),
        ("P2 direction", "final research direction"),
        ("P2 implementation work", "implementation work"),
        ("after P2", "after this study"),
        ("P1 proof-of-concept", "earlier prototype"),
        ("P1 archive", "project archive"),
        ("P1 submission", "final thesis"),
        ("P1 results", "initial-stage results"),
        ("current P1", "current"),
        ("Current P1", "Current"),
        ("this P1", "this final thesis"),
        ("in this P1", "in this final thesis"),
        ("P1", "the initial stage"),
        ("Proof-of-Concept", "Prototype"),
        ("proof-of-concept", "prototype"),
        ("忖", "delta"),
        ("污", "gamma"),
        ("∫", "Section "),
        ("每", "-"),
        ("〞", ", "),
        ("→", " to "),
        ("−", "-"),
        ("≥", ">="),
        ("±", "+/-"),
        (" × ", " by "),
        ("—", ", "),
        ("–", "-"),
        ("…", ","),
        ("naïve", "naive"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)

    text = text.replace("the initial stage to the final stage transition", "development transition")
    text = text.replace("the final stage files", "supporting files")
    text = text.replace("the final stage folder", "supporting evidence folder")
    text = text.replace("the final stage work", "the final work")
    text = text.replace("the final stage research result", "the main research result")
    text = text.replace("the final stage result", "the final result")
    text = text.replace("the final stage status", "final thesis status")
    text = text.replace("the initial stage Upgraded", "Final")
    text = text.replace("10.18653/v1/the initial stage9-1495", "10.18653/v1/P19-1495")
    text = re.sub(r"\s+", " ", text).strip() if text.strip() else text
    return text


def replace_cell_text(cell, text: str) -> None:
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.text = ""
    if cell.paragraphs:
        cell.paragraphs[0].add_run(text)
    else:
        cell.add_paragraph(text)


def replace_table_rows(table, rows: list[list[str]]) -> None:
    while len(table.rows) < len(rows):
        table.add_row()
    while len(table.rows) > len(rows):
        tr = table.rows[-1]._tr
        tr.getparent().remove(tr)
    for row_idx, values in enumerate(rows):
        for col_idx, value in enumerate(values):
            if col_idx < len(table.rows[row_idx].cells):
                replace_cell_text(table.rows[row_idx].cells[col_idx], value)


def insert_paragraph_after(paragraph, text: str, style: str = "Normal") -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    new_para.style = style
    new_para.add_run(text)
    return new_para


def insert_table_after_table(doc: Document, anchor_table, caption: str, rows: list[list[str]]):
    caption_para = doc.add_paragraph(caption, style="Caption")
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for row_idx, row_values in enumerate(rows):
        for col_idx, value in enumerate(row_values):
            cell = table.rows[row_idx].cells[col_idx]
            replace_cell_text(cell, value)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9)
                    if row_idx == 0:
                        run.bold = True
    anchor_table._tbl.addnext(caption_para._p)
    caption_para._p.addnext(table._tbl)
    return table


def insert_paragraphs_after_table(anchor_table, paragraphs: list[str]) -> None:
    previous_element = anchor_table._tbl
    parent = anchor_table._parent
    for text in paragraphs:
        new_p = OxmlElement("w:p")
        previous_element.addnext(new_p)
        new_para = Paragraph(new_p, parent)
        new_para.style = "Normal"
        new_para.add_run(text)
        new_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        previous_element = new_p


def insert_list_of_tables_entry(doc: Document, after_entry_prefix: str, entry_text: str) -> None:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith(after_entry_prefix):
            new_para = insert_paragraph_after(paragraph, entry_text, paragraph.style.name)
            new_para.alignment = paragraph.alignment
            return


def update_front_matter_entry_pages(doc: Document, updates: dict[str, str]) -> None:
    for paragraph in doc.paragraphs[:80]:
        text = paragraph.text.strip()
        for prefix, page in updates.items():
            if text.startswith(prefix):
                set_paragraph_text(paragraph, f"{prefix} {page}")


def build_archive() -> None:
    if PACK.exists():
        PACK.unlink()
    include_paths = [
        OUT,
        OUT.with_suffix(".pdf"),
        OUT.with_name(OUT.stem + "_contact_sheet.png"),
        ARCHIVE_DOCX,
        ROOT / "P2" / "README_P2_FOLDER.md",
        ROOT / "P2" / "status_and_notes" / "P2_FINAL_EXECUTION_STATUS_2026-05-17.md",
        ROOT / "P2" / "status_and_notes" / "P2_ROUND11_MODEL_STATUS_2026-05-17.md",
        ROOT / "P2" / "software_engineering_materials" / "software_testing" / "ROUND11_DEMO_TEST_REPORT.md",
        ROOT / "P2" / "software_engineering_materials" / "software_testing" / "round11_demo_test_results.json",
    ]
    with zipfile.ZipFile(PACK, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        seen = set()
        for path in include_paths:
            if path.exists() and path not in seen:
                archive.write(path, path.relative_to(ROOT))
                seen.add(path)


def patch_docx_xml(docx_path: Path) -> None:
    """Patch text stored inside Word fields such as static TOC entries."""
    replacements = {
        "CHAPTER 4: P2 Results and System Evaluation": "CHAPTER 4: Results and System Evaluation",
        "4.1 Why P2 Extends P1": "4.1 From Single-label Diagnosis to Multi-label Modelling",
        "1.8 Latest Round 5 Update": "1.8 Multi-label Data and Model Development",
        "3.5.1 Current Multi-label Model: MY-TourXLM-R-ML": "3.5.1 Final Multi-label Complaint Topic Model: MY-TourXLM-R-ML",
        "5.1 What P2 Adds Beyond P1": "5.1 Research Closure and Main Finding",
        "5.5 Final P2 Contributions": "5.5 Final Contributions",
        "Appendix C: P1 Proof-of-Concept Model, Database, and Demo Paths": "Appendix C: Prototype, Database, and Demo Paths",
        "Appendix D: P2 Model, User Study, and Deployment Evidence": "Appendix D: Model, User Study, and Deployment Evidence",
    }
    toc_pages = {
        "CHAPTER 1: Introduction": "14",
        "1.1 Research Background": "14",
        "1.2 Research Motivation": "15",
        "1.3 Problem Statement": "17",
        "1.4 Research Questions": "18",
        "1.5 Research Objectives": "19",
        "1.6 Scope of Study": "20",
        "1.7 Significance of Study": "22",
        "1.8 Multi-label Data and Model Development": "24",
        "1.9 Time Schedule": "25",
        "1.10 Conclusion": "28",
        "CHAPTER 2: Literature Review": "29",
        "2.1 Online Tourism Reviews and Review Analytics": "29",
        "2.2 Sentiment Analysis in Tourism": "30",
        "2.3 Multilingual and Code-Mixed Sentiment Analysis": "31",
        "2.4 Traditional Text Classification Baselines": "32",
        "2.5 Transformer Models for Multilingual Sentiment": "33",
        "2.6 Domain Adaptive and Task-Adaptive Pretraining": "34",
        "2.7 Complaint Topic Identification": "35",
        "2.8 Inter-Annotator Agreement and Subjective Annotation": "36",
        "2.9 Large Language Model Zero-Shot Baselines for Classification": "37",
        "2.10 Statistical Validation and Negative Results in Applied NLP": "38",
        "2.11 Research Gap": "39",
        "2.12 Conclusion": "41",
        "CHAPTER 3: Research Methodology": "41",
        "3.1 Research Design": "41",
        "3.2 Data Collection and Sources": "43",
        "3.2.1 Sentiment Corpus (21,532 reviews)": "43",
        "3.2.2 Round 4 Verified Complaint Topic Benchmark": "44",
        "3.2.3 Round 5 Multi-label Complaint Topic Extension": "46",
        "3.3 Data Preprocessing": "47",
        "3.4 Sentiment Classification Models": "48",
        "3.5 Complaint Topic Classification Models": "50",
        "3.5.1 Final Multi-label Complaint Topic Model: MY-TourXLM-R-ML": "52",
        "3.6 MY-TourXLM-R: Task-Adaptive Pretraining": "54",
        "3.6.1 TAPT Corpus": "55",
        "3.6.2 MLM Continual Pretraining": "56",
        "3.7 Inter-Annotator Agreement Protocol": "56",
        "3.8 Statistical Validation: Multiple Seed and Paired Bootstrap": "58",
        "3.9 Error Analysis Protocol": "59",
        "3.10 Software Prototype and Testing": "59",
        "3.11 Evaluation Strategy": "60",
        "3.12 Conclusion": "61",
        "CHAPTER 4: Results and System Evaluation": "63",
        "4.1 From Single-label Diagnosis to Multi-label Modelling": "63",
        "4.2 Research Model and Deployment Model": "64",
        "4.3 Round 9 Main Controlled Test Result": "65",
        "4.4 Round 9 Natural Audit Result": "66",
        "4.5 Round 10 External Audit-like Stress Test": "67",
        "4.6 Round 11 Deployment Upgrade": "68",
        "4.7 User Study": "70",
        "4.8 Software Testing": "70",
        "CHAPTER 5: Discussion, Conclusion and Future Work": "74",
        "5.1 Research Closure and Main Finding": "74",
        "5.2 Statistical Claim and Deployment Claim": "74",
        "5.3 External Generalisation and Domain Shift": "74",
        "5.4 User Study Interpretation": "75",
        "5.5 Final Contributions": "75",
        "5.6 Limitations": "76",
        "5.7 Future Work": "76",
        "5.8 Conclusion": "77",
        "References": "78",
        "List of Publications and Papers Presented": "85",
        "Appendix A: Annotation Codebook (7-class complaint topic + 3-class sentiment)": "85",
        "Appendix B: LLM Zero-Shot Prompt Template": "88",
        "Appendix C: Prototype, Database, and Demo Paths": "89",
        "Appendix D: Model, User Study, and Deployment Evidence": "90",
    }

    def update_toc_page(xml_text: str, title: str, page: str) -> str:
        title_xml = f"<w:t>{title}</w:t>"
        start = xml_text.find(title_xml)
        if start < 0:
            return xml_text
        end = xml_text.find("</w:p>", start)
        if end < 0:
            return xml_text
        segment = xml_text[start:end]
        match = re.search(r"<w:t>(\d+)</w:t>", segment)
        if not match:
            return xml_text
        abs_start = start + match.start()
        abs_end = start + match.end()
        return xml_text[:abs_start] + f"<w:t>{page}</w:t>" + xml_text[abs_end:]

    with zipfile.ZipFile(docx_path, "r") as zin, NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp_path = Path(tmp.name)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith(".xml"):
                    text = data.decode("utf-8", errors="ignore")
                    for old, new in replacements.items():
                        text = text.replace(old, new)
                    if item.filename == "word/document.xml":
                        for title, page in toc_pages.items():
                            text = update_toc_page(text, title, page)
                    data = text.encode("utf-8")
                zout.writestr(item, data)
    shutil.move(str(tmp_path), docx_path)


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(SRC)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DOCX.parent.mkdir(parents=True, exist_ok=True)

    doc = Document(SRC)

    for paragraph in doc.paragraphs:
        original = paragraph.text
        if not original:
            continue
        if original.startswith("Online tourism reviews are an important source"):
            new = ABSTRACT
        elif original.startswith("Ulasan pelancongan dalam talian"):
            new = ABSTRAK
        elif original.startswith("Keywords:"):
            new = KEYWORDS
        elif original.startswith("Kata kunci:"):
            new = KATA
        else:
            new = normalize_text(original)
        if new != original:
            set_paragraph_text(paragraph, new)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    original = paragraph.text
                    if original:
                        new = normalize_text(original)
                        if new != original:
                            set_paragraph_text(paragraph, new)

    if len(doc.tables) > 0:
        replace_table_rows(doc.tables[0], [
            ["Phase", "Activity", "Period", "Status"],
            ["Phase 1", "Collect multilingual tourism reviews and build the review warehouse", "Sem 1, 2025", "Completed"],
            ["Phase 2", "Run the three-class sentiment benchmark", "Sem 1, 2025", "Completed"],
            ["Phase 3", "Build the Round 4 verified complaint topic benchmark", "Sem 2, 2025-2026", "Completed"],
            ["Phase 4", "Train MY-TourXLM-R with 30,000-step task-adaptive pretraining", "Sem 2, 2026", "Completed"],
            ["Phase 5", "Diagnose the single-label limitation and build the Round 5 multi-label extension", "Sem 2, 2026", "Completed"],
            ["Phase 6", "Repair labels through targeted adjudication and validate the Round 9 research model", "Sem 2, 2026", "Completed"],
            ["Phase 7", "Run the Round 10 external audit-like check and analyse domain shift", "Sem 2, 2026", "Completed"],
            ["Phase 8", "Build the Round 11 deployment pipeline, update the SQLite database, and run software tests", "Sem 2, 2026", "Completed"],
            ["Phase 9", "Complete user study, final thesis writing, and defence preparation", "Sem 1, 2026/2027", "Completed / in writing"],
            ["Phase 10", "Prepare manuscript submission after supervisor approval", "Sem 1, 2026/2027", "Planned"],
        ])

    if len(doc.tables) > 3:
        replace_table_rows(doc.tables[3], [
            ["Round", "Main role", "Use in final thesis"],
            ["Round 5", "First expanded multi-label baseline.", "Shows that the task definition can be improved."],
            ["Round 6 to Round 8", "Targeted label repair, threshold calibration, cue features, label correlation checks, and diagnostics.", "Provides ablation and negative evidence for the final model choice."],
            ["Round 9", "Clean comparison against XLM-R-ML.", "Main statistical research claim."],
            ["Round 10", "New audit-like reviews.", "External domain shift check."],
            ["Round 11", "No complaint gate plus topic model.", "Final Streamlit deployment pipeline."],
        ])

    if len(doc.tables) > 11:
        replace_table_rows(doc.tables[11], [
            ["Contribution", "Final thesis status"],
            ["Verified multilingual tourism benchmark", "Built from multilingual Malaysian tourism reviews and expanded through targeted annotation repair."],
            ["Domain adapted multilingual encoder", "MY-TourXLM-R remains the backbone for the complaint topic task."],
            ["Multi-label complaint topic model", "Round 9 provides the main statistically secure result."],
            ["External robustness check", "Round 10 shows domain shift on newly collected audit-like data."],
            ["Deployment prototype", "Round 11 two-stage pipeline powers the Streamlit demo."],
            ["User and software evidence", "34 questionnaire records, 160 task judgements, and 19 passed software checks."],
        ])

    if len(doc.tables) > 10:
        replace_table_rows(doc.tables[10], [
            ["Test group", "Result", "Purpose"],
            ["Model files", "Pass", "Gate and topic model files exist."],
            ["Database tables", "Pass", "Round 9, Round 10, Round 11, human feedback, and user study tables exist."],
            ["Application compile check", "Pass", "app_upgrade.py compiles."],
            ["Human feedback flow", "Pass", "Insert, read, and delete checks pass in SQLite."],
            ["Total", "19 checks passed, 0 failed", "Current Round 11 software evidence."],
        ])

    if len(doc.tables) > 12:
        replace_table_rows(doc.tables[12], [
            ["Future work", "Reason"],
            ["Build a larger independent audit-like set", "This can test cross-platform, cross-time, and cross-location generalisation."],
            ["Split or refine the other label", "This label remains broad and can hide several different service issues."],
            ["Add more location_access negative examples", "This can reduce over-prediction when location is mentioned but not criticised."],
            ["Collect more Chinese, Malay, and mixed-language reviews", "These language groups remain smaller than English and need stronger coverage."],
        ])

    if len(doc.tables) > 10:
        ablation_table = insert_table_after_table(
            doc,
            doc.tables[10],
            "Table 4.9: Ablation and negative findings.",
            ABLATION_TABLE_ROWS,
        )
        insert_paragraphs_after_table(ablation_table, ABLATION_DISCUSSION_PARAGRAPHS)
        insert_list_of_tables_entry(
            doc,
            "Table 4.8: Round 11 software test summary.",
            "Table 4.9: Ablation and negative findings. 71",
        )
        update_front_matter_entry_pages(
            doc,
            {
                "Table 4.9: Ablation and negative findings.": "71",
                "Table 5.1: Final contribution summary.": "75",
                "Table 5.2: Future work.": "76",
            },
        )

    inserted = set()
    for paragraph in list(doc.paragraphs):
        heading = paragraph.text.strip()
        if heading in RESEARCH_LOOP_PARAGRAPHS and heading not in inserted:
            new_para = insert_paragraph_after(paragraph, RESEARCH_LOOP_PARAGRAPHS[heading])
            new_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            inserted.add(heading)

    for paragraph in doc.paragraphs:
        text = paragraph.text
        if not text:
            continue
        new = text
        if "Fthe initial stage6" in new:
            new = new.replace("Fthe initial stage6", "FP16")
        if "The P2.5 TAPT sentiment transfer check" in new:
            new = new.replace("The P2.5 TAPT sentiment transfer check", "The sentiment TAPT transfer check")
        if new.startswith("XLM-R (xlm-roberta-base) and mBERT (bert-base-multilingual-cased) are fine-tuned for sentiment classification"):
            new = (
                "XLM-R (xlm-roberta-base) and mBERT (bert-base-multilingual-cased) are fine-tuned for sentiment classification with three classes using weighted cross-entropy and early stopping on validation macro-F1. "
                "For the G2 sentiment multiple seed runs, the shared neural settings are AdamW optimizer with learning rate 1e-5 and weight decay 0.01, per device batch size 16, gradient accumulation 2, max sequence length 128, up to 4 epochs, and early-stopping patience of 2 epochs. "
                "Mixed precision FP16 is used on a Colab GPU. "
                "The sentiment TAPT transfer check uses the same learning rate, weight decay, max sequence length, epoch limit, and patience, with per device batch size 8 and gradient accumulation 4 to keep the effective batch size at 32 under GPU memory limits. "
                "The complaint-topic training settings are reported separately in Section 3.5 because the main complaint task uses a different output head and a different evaluation protocol."
            )
        if new.startswith("All complaint topic neural models share the following fine-tuning settings for fair comparison."):
            new = (
                "All complaint topic neural models share matched fine-tuning settings for fair comparison. "
                "The earlier Round 4 single-label models use AdamW, learning rate 2e-5, weight decay 0.01, per-device batch size 16, gradient accumulation 2, max sequence length 192, warmup ratio 0.08, up to 8 epochs, early-stopping patience of 2 epochs on validation macro-F1, and mixed precision FP16 on a Colab GPU. "
                "The multi-label experiments use the same training framework and add per-label threshold selection on the validation set. "
                "The main Round 9 comparison uses max sequence length 256, up to 12 epochs, patience 3, and five random seeds (13, 42, 77, 123, 3407). "
                "Hardware varied across pilot and expanded runs, so it is reported as Colab GPU rather than one fixed device. "
                "Access via a third-party gateway introduces a reproducibility risk for the LLM zero-shot baselines, so this risk is treated as a limitation of the LLM comparison."
            )
        if "The final P2 hyperparameters will be frozen after repeated-split validation and final model selection." in new:
            new = new.replace(
                "The final P2 hyperparameters will be frozen after repeated-split validation and final model selection. ",
                "",
            )
        if new.startswith("The P2 files are kept separate from the project archive."):
            new = (
                "Supporting files are stored in the project evidence folder. "
                "The final demo package is stored in demo_package/round11_demo_package_2026-05-17.zip under that folder. "
                "The software evidence is stored in the software_engineering_materials folder."
            )
        if new == "User study and deployment status are stored in the SQLite database and P2 status files.":
            new = "User study and deployment status are stored in the SQLite database and supporting status files."
        if "demo command: streamlit run app_upgrade.py (Round 5 expanded-1500 model)." in new:
            new = "Demo command: streamlit run app_upgrade.py (Round 11 deployment pipeline)."
        if "Current model path:" in new and "round5_expanded1500" in new:
            new = "Current topic model path: models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42."
        if "Latest software test report:" in new and "ROUND5" in new:
            new = "Latest software test report: software_testing/ROUND11_DEMO_TEST_REPORT.md."
        if "four passed tests and zero failed tests" in new:
            new = (
                "The latest software test report shows 19 passed checks and zero failed checks. "
                "These tests cover model artifacts, database evidence, prediction behaviour, import checks, and Streamlit launch readiness."
            )
        if "not only a small model change" in new or "easier to defend" in new or "final final result" in new:
            new = (
                "This study presents a complete applied AI workflow for multilingual Malaysian tourism review analysis. "
                "The workflow includes a verified complaint topic benchmark, a domain adapted multilingual encoder, a multi-label complaint topic model, an external robustness check, a Streamlit prototype, user evaluation, and software testing evidence. "
                "The main statistical claim is based on the Round 9 model comparison, while the deployed prototype uses the Round 11 two-stage pipeline. "
                "This separation keeps the research claim statistically controlled and keeps the prototype suitable for practical use."
            )
        if new.startswith("Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P."):
            new = (
                "Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., "
                "Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., "
                "Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., "
                "... Amodei, D. (2020). Language models are few-shot learners. Advances in Neural "
                "Information Processing Systems, 33, 1877-1901. https://doi.org/10.48550/arXiv.2005.14165"
            )
        if new != text:
            set_paragraph_text(paragraph, new)

    for style_name in ["Normal"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        if style_name in doc.styles:
            doc.styles[style_name].font.name = "Times New Roman"

    for paragraph in doc.paragraphs:
        if paragraph.style and paragraph.style.name in {"Normal", "List Bullet", "List Number"} and len(paragraph.text.strip()) > 40:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        hyperlink_urls_in_paragraph(paragraph)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    if paragraph.text.strip():
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    hyperlink_urls_in_paragraph(paragraph)

    doc.save(OUT)
    patch_docx_xml(OUT)
    shutil.copy2(OUT, ARCHIVE_DOCX)
    build_archive()
    print(OUT)
    print(PACK)


if __name__ == "__main__":
    main()
