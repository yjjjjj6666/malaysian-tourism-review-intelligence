from __future__ import annotations

import argparse
import json
import re
import shutil
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph


TABLE_CAPTION = "Table 3.4: Annotation evidence by stage."


def set_run_font(run, size: float, *, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Times New Roman")


def format_body(paragraph: Paragraph, *, size: float = 12, first_indent: bool = True) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 2.0
    paragraph.paragraph_format.first_line_indent = Cm(1.27) if first_indent else Cm(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    for run in paragraph.runs:
        set_run_font(run, size)


def set_paragraph_text(paragraph: Paragraph, text: str) -> None:
    paragraph.text = text
    format_body(paragraph)


def find_paragraph(document: Document, prefix: str) -> Paragraph:
    matches = [p for p in document.paragraphs if p.text.strip().startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph starting with {prefix!r}; found {len(matches)}")
    return matches[0]


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected one {label} replacement; found {count}")
    return text.replace(old, new)


def insert_paragraph_before(anchor: Paragraph, text: str, template: Paragraph) -> Paragraph:
    node = OxmlElement("w:p")
    anchor._p.addprevious(node)
    paragraph = Paragraph(node, anchor._parent)
    if template._p.pPr is not None:
        paragraph._p.insert(0, deepcopy(template._p.pPr))
    paragraph.add_run(text)
    paragraph.style = template.style
    format_body(paragraph)
    return paragraph


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = tr_pr.find(qn("w:tblHeader"))
    if header is None:
        header = OxmlElement("w:tblHeader")
        tr_pr.append(header)
    header.set(qn("w:val"), "true")


def repeat_all_table_headers(document: Document) -> None:
    """Repeat the first row when any thesis table flows onto a later page."""
    for table in document.tables:
        if table.rows:
            set_repeat_table_header(table.rows[0])


def set_cell_width(cell, width_cm: float) -> None:
    width_twips = int(Cm(width_cm))
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_twips))
    tc_w.set(qn("w:type"), "dxa")


def set_cell_text(cell, text: str, *, bold: bool = False, size: float = 8.5) -> None:
    cell.text = text
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            set_run_font(run, size, bold=bold)


def verify_sources(project_root: Path) -> None:
    path_a = (project_root / "P2/status_and_notes/PATH_A_RETURN_AUDIT_2026-08-06.md").read_text(
        encoding="utf-8"
    )
    required_a = ("1,726 rows", "1,566", "0.2397", "0.2326", "160 invalid")
    if not all(value in path_a for value in required_a):
        raise ValueError("Path A audit no longer matches the frozen evidence")

    path_b = (
        project_root / "P2/status_and_notes/PATH_B_COMPLETED_ADJUDICATION_AUDIT_2026-08-06.md"
    ).read_text(encoding="utf-8")
    required_b = ("791 rows", "0.5965", "[0.5475, 0.6405]")
    if not all(value in path_b for value in required_b):
        raise ValueError("Path B audit no longer matches the frozen evidence")

    malay = json.loads(
        (project_root / "analysis/MALAY_NATIVE_THREE_RATER_FULL_AUDIT_2026-08-07.json").read_text(
            encoding="utf-8"
        )
    )
    agreement = malay["full_three_rater_agreement"]
    pairwise = malay["pairwise_agreement"]
    raters = malay["rater_distributions"]
    checks = {
        "language_kappa": agreement["language_fleiss_kappa"] == 0.0392,
        "complaint_kappa": agreement["complaint_fleiss_kappa"] == 0.3062,
        "masi_alpha": agreement["multilabel_krippendorff_alpha_masi"] == 0.2808,
        "full_exact": agreement["full_three_way_exact"] == 304,
        "a_all_ms": raters["annotator_A"]["language"] == {"ms": 697},
        "pairwise_language": [
            pairwise[key]["language_exact_rate"]
            for key in ("A_vs_B", "A_vs_C", "B_vs_C")
        ]
        == [0.9498, 0.9943, 0.9498],
    }
    if not all(checks.values()):
        raise ValueError(f"Native Malay audit no longer matches the frozen evidence: {checks}")

    pilot = (project_root / "data/iaa_pilot_2026/IAA_PILOT_FINAL_RESULT_20260625.md").read_text(
        encoding="utf-8"
    )
    if not all(value in pilot for value in ("0.7553", "0.7246 to 0.7856", "0.8485")):
        raise ValueError("Pilot audit no longer matches the frozen evidence")

    import csv

    topic_test = project_root / "data/path_ab_native_malay_expanded_benchmark_20260807/topic_model/test.csv"
    with topic_test.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    historical = [row for row in rows if row["source_origin"].startswith("round11_")]
    counts: dict[str, int] = {}
    for row in historical:
        counts[row["historical_split"]] = counts.get(row["historical_split"], 0) + 1
    if len(rows) != 475 or counts != {"train": 180, "val": 12, "test": 10}:
        raise ValueError(f"Historical controlled-test composition changed: n={len(rows)}, counts={counts}")


def update_front_matter(document: Document) -> None:
    abstract = find_paragraph(document, "Online tourism reviews are an important source")
    old = (
        "A separate blind pilot with 400 items and four annotators reaches a multi-label MASI "
        "Krippendorff alpha of 0.7553, 95% CI [0.7246, 0.7856]. This is pilot evidence and is "
        "not presented as corpus-wide agreement."
    )
    new = (
        "A separate blind pilot with 400 items and four annotators reaches a multi-label MASI "
        "Krippendorff alpha of 0.7553, 95% CI [0.7246, 0.7856]. Raw pre-adjudication MASI "
        "alpha is lower in Path A (0.2397), Path B (0.5965), and native Malay (0.2808). The "
        "final gold therefore relies on documented third review, majority resolution, exclusions, "
        "and final adjudication rather than uniformly high independent agreement."
    )
    set_paragraph_text(abstract, replace_once(abstract.text, old, new, "English abstract IAA"))

    abstrak = find_paragraph(document, "Ulasan pelancongan dalam talian ialah sumber")
    old_ms = (
        "Satu kajian rintis buta yang berasingan dengan 400 item dan empat penanda mencapai "
        "Krippendorff alpha MASI 0.7553, dengan selang keyakinan 95% [0.7246, 0.7856]. "
        "Nilai ini ialah bukti kajian rintis dan bukan ukuran seluruh korpus."
    )
    new_ms = (
        "Satu kajian rintis buta yang berasingan dengan 400 item dan empat penanda mencapai "
        "Krippendorff alpha MASI 0.7553, dengan selang keyakinan 95% [0.7246, 0.7856]. "
        "Walau bagaimanapun, alpha MASI mentah sebelum pengadilan lebih rendah bagi Path A "
        "(0.2397), Path B (0.5965), dan bahasa Melayu asli (0.2808). Oleh itu, label gold akhir "
        "bergantung pada semakan penanda ketiga, keputusan majoriti, pengecualian, dan pengadilan "
        "akhir, bukan persetujuan bebas yang seragam tinggi."
    )
    set_paragraph_text(abstrak, replace_once(abstrak.text, old_ms, new_ms, "Malay abstract IAA"))


def update_comparison_table(document: Document) -> None:
    target = None
    for table in document.tables:
        if table.rows and table.rows[0].cells[0].text.strip() == "Dataset / study (year)":
            target = table
            break
    if target is None:
        raise ValueError("Table 2.1 was not found")
    row = target.rows[1]
    set_cell_text(
        row.cells[3],
        "3-class sentiment; 7-label complaints; Path A 2,086 candidates / 2,085 trilingual "
        "core; Path B 789 locked; Malay expansion 692 strict + five mixed candidates; "
        "historical kappa 0.4809; blind 400-item four-rater MASI alpha 0.7553 pilot; raw "
        "scale-up MASI alpha 0.2397 (Path A), 0.5965 (Path B), and 0.2808 (native Malay); "
        "documented adjudication; zero supervised split overlap; five-seed sample-level paired "
        "bootstrap conditional on the trained seeds",
    )


def update_historical_reuse(document: Document) -> None:
    paragraph = find_paragraph(document, "The final v2 benchmark combines three supervised sources")
    text = (
        "The final v2 benchmark combines three supervised sources with different roles. Path A "
        "provides newly adjudicated records from the verified Round 4 pool. Round 11 legacy gold "
        "preserves earlier adjudicated multi-label records after hash-based deduplication. The native "
        "Malay expansion adds newly reviewed Google Play text. Path B remains a permanently held-out "
        "public-source stream and is not merged into the controlled train, validation, or test split. "
        "Because the Round 11 legacy pool is carried forward, 202 of the 475 controlled topic test "
        "rows (42.5%) and 223 of the 536 controlled gate test rows (41.6%) originate from Round 11 "
        "sources. The 202 topic rows comprise 180 historical Round 11 training rows, 12 historical "
        "validation rows, and 10 historical test rows. The two final v2 models still receive identical "
        "final supervised train, validation, and test splits, so their within-v2 comparison is matched. "
        "However, some of these labels informed earlier supervised development and research decisions. "
        "The controlled test is therefore not wholly independent of the project's historical development "
        "process and is treated as a retrospective matched comparison. Cross-generation comparisons "
        "against Round 11 are restricted to rows unseen by that system."
    )
    set_paragraph_text(paragraph, text)


def add_annotation_table_and_explanation(document: Document) -> None:
    if any(p.text.strip() == TABLE_CAPTION for p in document.paragraphs):
        raise ValueError("Table 3.4 already exists; refusing to duplicate it")

    heading = find_paragraph(document, "3.8 Statistical Validation")
    template = find_paragraph(document, "These values are reported as pilot evidence only")
    set_paragraph_text(
        template,
        "Table 3.4 reports every available pre-adjudication agreement result. The stages use "
        "different samples, rater counts, and QA procedures. Their estimates are therefore reported "
        "separately and are not treated as a single corpus-wide agreement score.",
    )

    caption_node = OxmlElement("w:p")
    heading._p.addprevious(caption_node)
    caption = Paragraph(caption_node, heading._parent)
    caption.style = document.styles["Caption"]
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.line_spacing = 1.0
    caption.paragraph_format.first_line_indent = Cm(0)
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(3)
    caption.paragraph_format.keep_with_next = True
    caption.add_run(TABLE_CAPTION)
    for run in caption.runs:
        set_run_font(run, 12, bold=True)

    headers = (
        "Stage and role",
        "Population",
        "Multi-label agreement",
        "Other agreement evidence",
        "QA, resolution, and final use",
    )
    rows = [
        (
            "Blind codebook pilot",
            "400 items; 4 raters",
            "MASI alpha 0.7553; 95% CI [0.7246, 0.7856]; NLTK 0.7556",
            "Complaint-state Fleiss kappa 0.8485",
            "Blind, stratified pilot. Supports codebook use under controlled pilot conditions; not corpus-wide evidence.",
        ),
        (
            "Path A scale-up",
            "1,726 items; 2 raters; 1,566 valid A/B pairs for IAA",
            "MASI alpha 0.2397; exact topic-set agreement 20.8%",
            "Complaint-state Cohen kappa 0.2326",
            "One rater returned 160 structurally invalid rows; spot checks found positive mentions labelled as complaints by the other rater. Third review and final adjudication were required before training use.",
        ),
        (
            "Path B public-source held-out",
            "791 eligible pre-adjudication items; 2 raters; final frozen set n=789",
            "MASI alpha 0.5965; 95% CI [0.5475, 0.6405]",
            "The 0.60 planning point lies inside the interval",
            "Scope exclusions, conflict adjudication, residual QA, and leakage checks preceded the final 789-row held-out freeze.",
        ),
        (
            "Native Malay scale-up",
            "697 items; 3 raters",
            "MASI alpha 0.2808; 95% CI [0.2507, 0.3117]",
            "Complaint-state Fleiss kappa 0.3062; language Fleiss kappa 0.0392; pairwise language exact agreement 94.98%-99.43%",
            "Rater A used ms for all 697 items, producing extreme marginal prevalence. Full-decision three-way exact agreement was 304/697. Majority resolution covered 614 items and 83 required final adjudication.",
        ),
    ]
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = (2.45, 2.45, 3.15, 3.20, 3.75)
    for index, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[index], header, bold=True, size=8.5)
        set_cell_width(table.rows[0].cells[index], widths[index])
    set_repeat_table_header(table.rows[0])
    for values in rows:
        row = table.add_row()
        for index, value in enumerate(values):
            set_cell_text(row.cells[index], value, size=8.3)
            set_cell_width(row.cells[index], widths[index])
    heading._p.addprevious(table._tbl)

    note = insert_paragraph_before(
        heading,
        "Note. All agreement values are computed before adjudication. Adjudication resolves final "
        "labels but is not used to recalculate a higher IAA. Path B's IAA population (n=791) differs "
        "from its final frozen held-out set (n=789). For native Malay language coding, the low Fleiss "
        "kappa coexists with high pairwise exact agreement because one rater used only ms and the "
        "marginal distribution is extremely imbalanced. The value 304/697 is full-decision exact "
        "agreement across language, complaint state, and the complete topic set, not language agreement alone.",
        template,
    )
    format_body(note, size=10, first_indent=False)

    insert_paragraph_before(
        heading,
        "The differences between stages may relate to sample composition, annotator behaviour, "
        "language ambiguity, and protocol compliance. These factors changed together, so the study "
        "does not attribute the lower scale-up estimates to sample size alone. The Path A audit gives "
        "specific execution evidence: one annotator returned 160 structurally invalid rows, while spot "
        "checks found that the other sometimes assigned complaint topics to positive mentions.",
        template,
    )
    insert_paragraph_before(
        heading,
        "The agreement pattern gives descriptive support for separating complaint detection from topic "
        "assignment. In the pilot, complaint-state Fleiss kappa is 0.8485 while topic-set MASI alpha is "
        "0.7553. In native Malay annotation, pairwise complaint-state exact agreement ranges from "
        "0.7432 to 0.9197, while full topic-set exact agreement ranges from 0.4692 to 0.7977. These "
        "metrics are not identical and do not prove that a two-stage architecture is causally superior. "
        "They show that the gate and topic stages represent different annotation decisions with different "
        "levels of disagreement.",
        template,
    )


def update_method_and_results_wording(document: Document) -> None:
    lams = find_paragraph(document, "Two historical sentiment enhancement variants")
    set_paragraph_text(
        lams,
        "Two historical sentiment enhancement variants were evaluated on the superseded row-level "
        "split: LAMS-mBERT and an LAMS-XLM-R language-embedding variant previously described as "
        "LangGate. They were development experiments, not final grouped-benchmark models. Their "
        "historical results, including a five-seed follow-up that did not reproduce the single-run "
        "advantage, are reported in Section 4.10; they are not used to answer RQ1.",
    )

    for prefix in (
        "Reimers and Gurevych (2018) and Dodge et al. (2019) show",
        "The main matched complaint comparison runs five seeds",
        "For the main matched complaint comparison, five fine-tuning seeds",
        "Evaluation is split by task. For the three-class sentiment task",
        "For the multi-label complaint topic task (seven labels)",
        "Note. This paired bootstrap uses aligned predictions",
    ):
        paragraph = find_paragraph(document, prefix)
        text = paragraph.text
        if prefix.startswith("Reimers"):
            text = text.replace(
                "row-aligned paired bootstrap confidence intervals",
                "sample-level, row-aligned paired bootstrap confidence intervals conditional on the five trained seeds",
            )
        elif prefix.startswith("The main matched"):
            text = text.replace(
                "A row-aligned paired bootstrap with 1,000 resamples",
                "A sample-level, row-aligned paired bootstrap with 1,000 resamples, conditional on the five trained seeds,",
            )
        elif prefix.startswith("For the main matched"):
            text = text.replace(
                "uses a row-aligned paired bootstrap with 1,000 resamples",
                "uses a sample-level, row-aligned paired bootstrap with 1,000 resamples, conditional on the five trained seeds,",
            )
        elif prefix.startswith("Evaluation is split"):
            text = text.replace(
                "The paired bootstrap comparison uses",
                "The sample-level paired bootstrap comparison, conditional on the five trained seeds, uses",
            )
        elif prefix.startswith("For the multi-label"):
            text = text.replace(
                "Paired bootstrap 95% confidence intervals",
                "Sample-level paired bootstrap 95% confidence intervals conditional on the five trained seeds",
            )
        else:
            text = (
                "Note. This sample-level paired bootstrap uses aligned predictions from the five-seed "
                "ensembles and is conditional on those trained seeds. The interval does not describe "
                "uncertainty around the per-seed means in Table 4.2 or resample training-seed uncertainty."
            )
        set_paragraph_text(paragraph, text)

    main_result = find_paragraph(document, "MY-TourXLM-R-ML v2 reaches macro-F1 0.7122")
    set_paragraph_text(
        main_result,
        "MY-TourXLM-R-ML v2 reaches macro-F1 0.7122, compared with 0.6924 for XLM-R-ML. "
        "The difference is +0.0198 and the sample-level paired bootstrap 95% confidence interval, "
        "conditional on the five trained seeds, is [0.0074, 0.0322]. The interval does not cross zero, "
        "and all five seeds favour v2. The full-test difference is statistically significant under this "
        "paired bootstrap protocol; the five seed wins are reported as directional consistency rather "
        "than as a separate post-hoc significance claim.",
    )

    round10 = find_paragraph(document, "Round 10 adds a different failure pattern")
    set_paragraph_text(
        round10,
        "Round 10 adds a different failure pattern. Recall falls for value (support 111) and, on much "
        "smaller supports, for facility_condition (17), location_access (7), and food (5), where one or "
        "two reviews move recall substantially. The value regression is the only well-supported one of "
        "the four and establishes that the decline is not purely a rare-label artefact. Figure 4.4 shows "
        "the frozen seed-42 cross-generation attribution. Service and other improve, cleanliness is not "
        "estimable because support is zero, and no threshold was selected on Round 10. This diagnostic "
        "comparison changes model generation and data history, so it is not a controlled causal estimate."
    )

    discussion = find_paragraph(document, "Round 10 shows that external transfer remains uneven")
    set_paragraph_text(
        discussion,
        "Round 10 shows that external transfer remains uneven. The v2 system improves several overall "
        "label-matching metrics but loses macro-F1. Recall falls for value (support 111) and, on much "
        "smaller supports, for facility_condition (17), location_access (7), and food (5). One or two "
        "reviews can move the small-support estimates substantially, while value declines from 0.4324 "
        "to 0.3333 and provides the strongest evidence that the regression is not only a rare-label "
        "effect. Macro-F1 gives equal weight to each label and is therefore sensitive to weak labels. "
        "By contrast, micro-F1 pools all label decisions, samples-F1 measures overlap per review, and "
        "subset accuracy requires an exact label-set match; all three improve. This divergence shows "
        "that review-level matching can improve while per-label recall remains vulnerable under external "
        "distribution shift. Path B is a locked public-source same-domain stream, while Round 10 tests a "
        "different review distribution. One held-out set cannot represent all real tourism streams."
    )


def update_discussion_and_limitations(document: Document) -> None:
    rq2 = find_paragraph(document, "RQ2 asks whether a reliable multi-label benchmark can be built")
    set_paragraph_text(
        rq2,
        "RQ2 asks whether a reliable multi-label benchmark can be built. The study constructs an "
        "auditable adjudicated benchmark rather than claiming uniformly high independent agreement. It "
        "provides 2,086 adjudicated Path A candidates, of which 2,085 remain after one Dutch row is "
        "excluded; a locked 789-row public-source Path B stream; and 697 Malay-expansion candidates, "
        "comprising 692 strict Malay and five mixed records with separate training, held-out, and reserve "
        "roles. The final topic and gate benchmarks also retain 1,347 and 1,493 deduplicated Round 11 "
        "legacy records, and grouped supervised splitting gives zero normalised-text overlap. The blind "
        "400-item pilot reaches MASI alpha 0.7553, but raw pre-adjudication scale-up alpha is 0.2397 for "
        "Path A, 0.5965 for Path B, and 0.2808 for native Malay. The reliability claim therefore rests on "
        "transparent raw agreement, logic validation, third review, majority resolution, exclusions, and "
        "final adjudication, with the pilot retained only as controlled codebook evidence."
    )

    deployment = find_paragraph(document, "The final claim and deployment use the same v2 generation")
    set_paragraph_text(
        deployment,
        deployment.text
        + " The annotation evidence also supports the two-stage separation descriptively: complaint-state "
        "agreement is higher than full topic-set agreement, and on Path B at seed 42 the gate F1 is "
        "0.8733 while the complete topic macro-F1 is 0.5605. These values evaluate different tasks and "
        "do not prove causal superiority, but they show why complaint detection and topic assignment are "
        "reported as separate decision stages."
    )

    limitations = find_paragraph(document, "The study still has limits")
    set_paragraph_text(
        limitations,
        "The study still has data and annotation limits. The grouped sentiment benchmark has a small "
        "neutral class, and the best neutral F1 is only 0.2404. English remains the largest language "
        "group, and the native Malay topic held-out set is dominated by other and has zero cleanliness "
        "positives. The 0.7553 MASI alpha is a four-annotator pilot result, not corpus-wide agreement. "
        "Raw pre-adjudication MASI alpha is 0.2397 for Path A, 0.5965 for Path B, and 0.2808 for native "
        "Malay. These stages use different samples, rater numbers, and QA processes, so the differences "
        "are not interpreted as a causal scale effect. Final gold relies on documented review and "
        "adjudication. For native Malay language coding, Fleiss kappa 0.0392 coexists with pairwise exact "
        "agreement of 94.98%-99.43% because one rater used only ms and the marginal distribution is "
        "extremely imbalanced; the kappa value is not evidence of near-zero raw language agreement."
    )
    heading = find_paragraph(document, "5.7 Future Work")
    insert_paragraph_before(
        heading,
        "Evaluation independence is also limited. Path B is same-domain public-source data, not a "
        "universal cross-domain benchmark, and Round 10 shows mixed external transfer. The encoder "
        "architecture advantage does not reproduce on the zero-match Path B or native Malay topic sets. "
        "The controlled topic test carries 202 Round 11 legacy rows: 180 were historical training rows, "
        "12 were historical validation rows, and 10 were historical test rows. The final v2 comparison "
        "remains matched because both final models use identical supervised splits, but this reuse limits "
        "independence from earlier supervised development. In addition, 62 of 475 controlled topic test "
        "rows and 56 of 476 validation rows match unlabelled text in the historical continued-pretraining "
        "corpus. The unmatched-row checks retain a positive interval, but saved checkpoints and early "
        "stopping still come from the full validation split. A fully exposure-free causal replication "
        "would require freezing all evaluation sets, rebuilding the continued-pretraining corpus, and "
        "repeating the 30,000-step pretraining and five-seed fine-tuning.",
        limitations,
    )
    insert_paragraph_before(
        heading,
        "The controlled topic test contains no row from the newly collected native Malay expansion, so "
        "it cannot support a native-Malay-specific claim; the separate 131-row held-out set provides that "
        "evidence. The user study was conducted entirely in Chinese and on the earlier prototype "
        "generation, so its usability evidence does not extend directly to Malay-speaking or English-only "
        "operators even though the interface and workflow are retained in v2. Finally, other remains broad "
        "and location_access can still be over-predicted.",
        limitations,
    )

    for table in document.tables:
        if table.rows and table.rows[0].cells[0].text.strip() == "Contribution":
            row = next(r for r in table.rows[1:] if r.cells[0].text.strip() == "Grouped multilingual benchmark workflow")
            set_cell_text(
                row.cells[1],
                "Grouped sentiment split plus an adjudicated Path A resource, locked public Path B, "
                "native Malay data, zero supervised cross-split text overlap, full pilot and raw "
                "scale-up agreement disclosure, and a separate continued-pretraining exposure audit.",
                size=9,
            )
            break


def add_static_table_entry(document: Document) -> None:
    if any(p.text.strip().startswith(TABLE_CAPTION) for p in document.paragraphs[:150]):
        return
    chapter_one = next(
        index
        for index, paragraph in enumerate(document.paragraphs)
        if paragraph.text.strip().startswith("CHAPTER 1:")
    )
    matches = [
        paragraph
        for paragraph in document.paragraphs[:chapter_one]
        if paragraph.text.strip().startswith("Table 3.3: Final v2 benchmark source composition.")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one static Table 3.3 entry; found {len(matches)}")
    anchor = matches[0]
    node = OxmlElement("w:p")
    anchor._p.addnext(node)
    paragraph = Paragraph(node, anchor._parent)
    if anchor._p.pPr is not None:
        paragraph._p.insert(0, deepcopy(anchor._p.pPr))
    paragraph.add_run(f"{TABLE_CAPTION} 0")
    paragraph.style = anchor.style
    for run in paragraph.runs:
        set_run_font(run, 12)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply seventh-review transparency fixes to P2.")
    parser.add_argument("document", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    verify_sources(project_root)
    input_path = args.document.resolve()
    output_path = args.out.resolve()
    if input_path == output_path:
        temporary = output_path.with_suffix(".seventh_review_tmp.docx")
        shutil.copy2(input_path, temporary)
        document = Document(temporary)
    else:
        temporary = output_path
        document = Document(input_path)

    update_front_matter(document)
    update_comparison_table(document)
    update_historical_reuse(document)
    add_annotation_table_and_explanation(document)
    update_method_and_results_wording(document)
    update_discussion_and_limitations(document)
    add_static_table_entry(document)
    repeat_all_table_headers(document)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(temporary)
    if temporary != output_path:
        temporary.replace(output_path)
    print(f"Updated document: {output_path}")


if __name__ == "__main__":
    main()
