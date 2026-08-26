from __future__ import annotations

import argparse
import json
import re
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from docx import Document
from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def normalise(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", value).strip()


def paragraphs_between(document: Document, start: str, stop: str | None) -> list[str]:
    active = False
    values: list[str] = []
    for paragraph in document.paragraphs:
        text = normalise(paragraph.text)
        if text == start:
            active = True
            continue
        if active and stop is not None and text == stop:
            break
        if active and text:
            values.append(text)
    return values


def count_keywords(document: Document, prefix: str) -> int | None:
    paragraph = next(
        (normalise(p.text) for p in document.paragraphs if normalise(p.text).startswith(prefix)),
        None,
    )
    if paragraph is None:
        return None
    return len([item for item in paragraph.split(":", 1)[1].split(",") if item.strip()])


def extract_external_links(path: Path) -> list[str]:
    links: list[str] = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".rels"):
                continue
            root = etree.fromstring(archive.read(name))
            for rel in root.findall(f"{{{PKG_REL_NS}}}Relationship"):
                if rel.get("TargetMode") == "External":
                    target = rel.get("Target")
                    if target and target.startswith(("http://", "https://")):
                        links.append(target)
        # The thesis stores reference URLs as Word HYPERLINK fields rather than relationships.
        for name in archive.namelist():
            if not name.startswith("word/") or not name.endswith(".xml"):
                continue
            xml_text = archive.read(name).decode("utf-8", errors="ignore")
            links.extend(
                match.replace("&amp;", "&")
                for match in re.findall(r'HYPERLINK\s+&quot;(https?://[^&]+?)&quot;', xml_text)
            )
            links.extend(
                match for match in re.findall(r'HYPERLINK\s+"(https?://[^"]+)"', xml_text)
            )
    return links


def check_link(url: str) -> dict[str, object]:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; thesis-reference-audit/1.0)",
        "Range": "bytes=0-2048",
    }
    request = Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=20) as response:
            status = int(response.status)
            final_url = response.geturl()
            state = "reachable" if status < 400 else "access_limited"
            return {"url": url, "status": status, "state": state, "final_url": final_url}
    except HTTPError as error:
        state = "access_limited" if error.code in {401, 403, 405, 406, 418, 429} else "broken"
        return {
            "url": url,
            "status": int(error.code),
            "state": state,
            "final_url": error.geturl(),
        }
    except (URLError, TimeoutError, OSError) as error:
        return {"url": url, "status": None, "state": "network_error", "error": str(error)}


def reference_key(reference: str) -> tuple[str, str]:
    match = re.search(r"\((\d{4}|n\.d\.)\)", reference)
    year = match.group(1) if match else ""
    author_block = reference[: match.start()].strip() if match else reference
    if "," in author_block:
        surname = author_block.split(",", 1)[0]
    else:
        surname = author_block.rstrip(". ")
    surname = normalise(surname).casefold()
    return surname, year


def reference_is_cited(body: str, surname: str, year: str) -> bool:
    if not surname or not year:
        return False
    surname_pattern = re.escape(surname)
    patterns = [
        rf"\b{surname_pattern}\s+et\s+al\.?,?\s*\(?{re.escape(year)}\)?",
        rf"\b{surname_pattern}\s+(?:and|&)\s+[^.;()]+?,?\s*\(?{re.escape(year)}\)?",
        rf"\b{surname_pattern},?\s*\(?{re.escape(year)}\)?",
    ]
    return any(re.search(pattern, body, flags=re.IGNORECASE) for pattern in patterns)


def audit(path: Path, check_urls: bool) -> dict[str, object]:
    document = Document(path)
    paragraphs = [normalise(p.text) for p in document.paragraphs]
    full_text = "\n".join(paragraphs)
    table_text = "\n".join(
        normalise(cell.text)
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    )
    evidence_text = full_text + "\n" + table_text
    reference_index = paragraphs.index("References")
    body_text = "\n".join(paragraphs[:reference_index])
    chapter_two_text = "\n".join(
        paragraphs_between(document, "CHAPTER 2: Literature Review", "CHAPTER 3: Research Methodology")
    )
    chapter_four_text = "\n".join(
        paragraphs_between(
            document,
            "CHAPTER 4: Results and System Evaluation",
            "CHAPTER 5: Discussion, Conclusion and Future Work",
        )
    )
    historical_table_text = ""
    for table in document.tables:
        headers = tuple(normalise(cell.text) for cell in table.rows[0].cells) if table.rows else ()
        if headers == (
            "Experiment",
            "Scope and purpose",
            "Observed result",
            "Final interpretation",
        ):
            historical_table_text = "\n".join(
                normalise(cell.text) for row in table.rows for cell in row.cells
            )
            break

    references: list[str] = []
    for paragraph in document.paragraphs[reference_index + 1 :]:
        text = normalise(paragraph.text)
        if paragraph.style.name == "Heading 1":
            break
        if text:
            references.append(text)

    reference_keys = [reference_key(reference) for reference in references]
    sorted_keys = sorted(reference_keys, key=lambda value: (value[0], value[1]))
    uncited = [
        reference
        for reference, (surname, year) in zip(references, reference_keys)
        if not reference_is_cited(body_text.casefold(), surname, year)
    ]

    dois = [match.lower() for match in re.findall(r"https?://doi\.org/([^\s]+)", "\n".join(references))]
    duplicate_dois = sorted({doi for doi in dois if dois.count(doi) > 1})

    table_list = paragraphs_between(document, "List of Tables", "List of Symbols and Abbreviations")
    figure_list = paragraphs_between(document, "List of Figures", "List of Tables")
    appendix_start = next(i for i, text in enumerate(paragraphs) if text == "List of Appendices")
    appendix_list: list[str] = []
    for paragraph in document.paragraphs[appendix_start + 1 :]:
        if paragraph.style.name == "Heading 1":
            break
        text = normalise(paragraph.text)
        if text:
            appendix_list.append(text)
    table_captions = [normalise(p.text) for p in document.paragraphs if p.style.name == "Caption" and p.text.startswith("Table")]
    figure_captions = [normalise(p.text) for p in document.paragraphs if p.style.name == "Caption" and p.text.startswith("Figure")]

    def list_titles(items: list[str]) -> list[str]:
        return [re.sub(r"\s+\d+$", "", item).strip() for item in items]

    table_list_titles = list_titles(table_list)
    figure_list_titles = list_titles(figure_list)

    rq_items = [text for text in paragraphs if re.match(r"^RQ\d+\.", text)]
    ro_items = [text for text in paragraphs if re.match(r"^RO\d+\.", text)]
    chapter_headings = [text for text in paragraphs if re.match(r"^CHAPTER\s+\d+:", text)]

    critical_phrases = {
        "v2_macro": full_text.count("0.7122"),
        "baseline_macro": full_text.count("0.6924"),
        "v2_delta": full_text.count("0.0198"),
        "v2_ci": full_text.count("[0.0074, 0.0322]"),
        "masi_alpha": full_text.count("0.7553"),
        "grouped_sentiment": full_text.count("15,025"),
        "integration_44": (
            full_text.count("44 of 44")
            + full_text.count("44/44")
            + full_text.count("44 final integration checks")
            + full_text.count("44 passed integration checks")
            + full_text.count("44 passed checks")
        ),
        "tapt_test_exposure": full_text.count("62 of 475"),
        "tapt_validation_exposure": full_text.count("56 of 476"),
        "unmatched_test_rows": full_text.count("413"),
        "unmatched_test_delta": full_text.count("0.0167"),
        "unmatched_test_ci": full_text.count("[0.0038, 0.0298]"),
        "unmatched_validation_delta": full_text.count("0.0153"),
        "unmatched_validation_ci": full_text.count("[0.0020, 0.0286]"),
        "neutral_f1": full_text.count("0.2404"),
        "source_topic_total": evidence_text.count("3,534"),
        "source_gate_total": evidence_text.count("4,060"),
        "round11_topic_source": evidence_text.count("1,347"),
        "round11_gate_source": evidence_text.count("1,493"),
        "path_a_dutch_exclusion": full_text.count("one Dutch row"),
        "historical_e2_count": full_text.count("23 to E2"),
        "historical_e4_count": full_text.count("21 to E4"),
        "historical_tfidf_complaint": evidence_text.count("0.5853"),
        "historical_hard_vote": evidence_text.count("0.6715"),
        "historical_lams_multiseed": evidence_text.count("0.7593"),
        "historical_lams_delta": evidence_text.count("-0.0072"),
        "historical_lams_ci": evidence_text.count("[-0.0512, 0.0210]"),
        "historical_round4_my": evidence_text.count("0.6549"),
        "v2_other_f1": full_text.count("0.4297"),
        "iaa_path_a_raw": full_text.count("0.2397"),
        "iaa_path_b_raw": full_text.count("0.5965"),
        "iaa_native_malay_raw": full_text.count("0.2808"),
        "native_malay_language_kappa": full_text.count("0.0392"),
        "native_malay_language_exact": full_text.count("94.98%-99.43%"),
        "historical_topic_train_rows": full_text.count("180 historical Round 11 training rows"),
        "historical_topic_validation_rows": full_text.count("12 historical validation rows"),
        "historical_topic_test_rows": full_text.count("10 historical test rows"),
    }
    prohibited = {
        "todo": len(re.findall(r"\bTODO\b", full_text, flags=re.IGNORECASE)),
        "tbd": len(re.findall(r"\bTBD\b", full_text, flags=re.IGNORECASE)),
        "placeholder": len(re.findall(r"\bplaceholder\b", full_text, flags=re.IGNORECASE)),
        "fully approved thesis": len(re.findall(r"fully approved thesis", full_text, flags=re.IGNORECASE)),
        "closes three gaps": len(
            re.findall(r"closes three concrete gaps", full_text, flags=re.IGNORECASE)
        ),
        "same leakage-safe v2 split": len(
            re.findall(r"same leakage-safe (?:v2 )?split", full_text, flags=re.IGNORECASE)
        ),
        "comparable rather than improved": len(
            re.findall(
                r"five-seed macro-F1 is comparable rather than improved",
                full_text,
                flags=re.IGNORECASE,
            )
        ),
        "pipeline strong implies architecture": len(
            re.findall(
                r"complete pipeline is strong on Path B",
                full_text,
                flags=re.IGNORECASE,
            )
        ),
        "statistically secure": len(
            re.findall(r"statistically secure", full_text, flags=re.IGNORECASE)
        ),
        "old three-gap wording": len(
            re.findall(r"(?:closes|addresses) three concrete gaps", full_text, flags=re.IGNORECASE)
        ),
        "old five-gap methodology wording": len(
            re.findall(r"designed to close the five gaps", full_text, flags=re.IGNORECASE)
        ),
        "own sentiment result in chapter two": len(
            re.findall(r"0\.7019|0\.6841|\[-0\.0095,\s*0\.0469\]", chapter_two_text)
        ),
        "stale single-run history pointer": len(
            re.findall(r"Their single-run historical results are reported", full_text)
        ),
        "overbroad historical reuse denial": len(
            re.findall(r"This does not affect the within-v2 comparison", full_text)
        ),
        "language kappa misread as near-zero raw agreement": len(
            re.findall(r"(?:almost|nearly) no (?:language )?agreement", full_text, flags=re.IGNORECASE)
        ),
    }

    links = sorted(set(extract_external_links(path)))
    link_results: list[dict[str, object]] = []
    if check_urls:
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(check_link, url): url for url in links}
            for future in as_completed(futures):
                link_results.append(future.result())
        link_results.sort(key=lambda item: str(item["url"]))

    checks = {
        "five_chapters": len(chapter_headings) == 5,
        "three_rqs": len(rq_items) == 3,
        "three_ros": len(ro_items) == 3,
        "english_keywords_five": count_keywords(document, "Keywords:") == 5,
        "malay_keywords_five": count_keywords(document, "Kata kunci:") == 5,
        "references_count_44": len(references) == 44,
        "references_alphabetical": reference_keys == sorted_keys,
        "no_duplicate_doi": not duplicate_dois,
        "all_references_cited": not uncited,
        "table_list_matches_captions": table_list_titles == table_captions,
        "figure_list_matches_captions": figure_list_titles == figure_captions,
        "four_appendices_listed": len(appendix_list) == 4,
        "external_links_43": len(links) == 43,
        "critical_numbers_present": all(value > 0 for value in critical_phrases.values()),
        "no_placeholders_or_overclaims": all(value == 0 for value in prohibited.values()),
        "sentiment_significance_boundary_present": "not a statistically significant gain" in full_text,
        "tapt_exposure_disclosed": (
            "unlabelled masked-language-model exposure" in full_text
            and "not supervised label leakage" in full_text
        ),
        "posthoc_sensitivity_boundary_present": (
            "post-hoc sensitivity checks" in full_text
            and "do not constitute fully exposure-free retraining" in full_text
        ),
        "architecture_pipeline_effects_separated": (
            "Architecture, data, gate, and pipeline effects" in full_text
            and "does not reproduce on the zero-match Path B or native Malay" in full_text
        ),
        "round10_cross_generation_note_present": (
            "does not isolate a causal encoder effect" in full_text
        ),
        "neutral_class_limit_present": (
            "Neutral F1 is 0.2404" in full_text
            and "neutral sentiment remains unresolved" in full_text
        ),
        "five_limitations_to_three_gaps_present": (
            "Five literature-level limitations remain" in full_text
            and "consolidate into three connected research gaps" in full_text
        ),
        "benchmark_source_composition_present": (
            "Table 3.3: Final v2 benchmark source composition" in full_text
            and "Path A core" in evidence_text
            and "Round 11 legacy" in evidence_text
        ),
        "historical_methods_have_results": all(
            phrase in historical_table_text
            for phrase in (
                "Historical LAMS sentiment variants",
                "Historical TF-IDF + Logistic Regression",
                "Historical six-variant hard vote",
                "Historical fixed-prompt gateway LLMs",
                "Historical domain, DAG, and focal variants",
            )
        ),
        "historical_lams_negative_result_present": (
            "Five-seed LAMS-mBERT 0.7593" in historical_table_text
            and "paired bootstrap delta -0.0072" in historical_table_text
            and "0 of 5 seeds favour LAMS" in historical_table_text
            and "single-run advantage did not reproduce" in historical_table_text
        ),
        "historical_round4_rounding_consistent": (
            "0.6549 -> 0.6715" in historical_table_text
            and "DAG 0.6513 vs 0.6549" in historical_table_text
            and "0.6548" not in historical_table_text
            and "computed on unrounded predictions" in historical_table_text
        ),
        "explanatory_figures_present": (
            "Figure 4.3: Controlled per-label F1 comparison on the final v2 benchmark" in full_text
            and "Figure 4.4: Round 10 per-label recall attribution across model generations" in full_text
            and "no separate per-label significance claim is made" in full_text
            and "not a controlled causal estimate" in full_text
        ),
        "historical_and_v2_error_evidence_present": (
            "The historical Round 4 50-error analysis" in chapter_four_text
            and "five-seed mean per-label F1 and support" in chapter_four_text
        ),
        "sentiment_ensemble_ci_scope_present": (
            "aligned predictions from the five-seed ensembles" in full_text
            and "does not describe uncertainty around the per-seed means" in full_text
        ),
        "nested_sensitivity_boundary_present": (
            "nested post-hoc sensitivity analyses" in full_text
            and "not independent replications" in full_text
        ),
        "practical_effect_boundary_present": (
            "modest in practical size" in full_text
            and "not a claim that the extra pretraining is always operationally cost-effective" in full_text
        ),
        "native_malay_controlled_boundary_present": (
            "contains no row from the new native Malay expansion" in full_text
            and "131-row native Malay topic held-out set" in full_text
        ),
        "all_annotation_stages_disclosed": (
            "Table 3.4: Annotation evidence by stage" in full_text
            and "Path A scale-up" in evidence_text
            and "Path B public-source held-out" in evidence_text
            and "Native Malay scale-up" in evidence_text
            and "Adjudication resolves final labels but is not used to recalculate a higher IAA"
            in full_text
        ),
        "path_b_iaa_and_final_denominators_separated": (
            "791 eligible pre-adjudication items" in evidence_text
            and "final frozen set n=789" in evidence_text
        ),
        "native_language_kappa_prevalence_boundary_present": (
            "pairwise exact agreement of 94.98%-99.43%" in full_text
            and "one rater used only ms" in full_text
            and "not evidence of near-zero raw language agreement" in full_text
        ),
        "rq2_adjudicated_benchmark_boundary_present": (
            "constructs an auditable adjudicated benchmark" in full_text
            and "rather than claiming uniformly high independent agreement" in full_text
        ),
        "historical_supervised_reuse_disclosed": (
            "180 historical Round 11 training rows" in full_text
            and "12 historical validation rows" in full_text
            and "10 historical test rows" in full_text
            and "not wholly independent of the project's historical development process" in full_text
        ),
        "bootstrap_scope_disclosed": (
            "sample-level, row-aligned paired bootstrap" in full_text
            and "conditional on the five trained seeds" in full_text
            and "does not describe uncertainty around the per-seed means" in full_text
        ),
        "round10_support_strength_qualified": (
            "value (support 111)" in full_text
            and "facility_condition (17), location_access (7), and food (5)" in full_text
            and "only well-supported one of the four" in full_text
        ),
        "two_stage_annotation_evidence_qualified": (
            "gives descriptive support for separating complaint detection from topic assignment"
            in full_text
            and "do not prove that a two-stage architecture is causally superior" in full_text
        ),
    }
    if check_urls:
        checks["no_broken_reference_links"] = not any(item["state"] == "broken" for item in link_results)

    return {
        "document": str(path.resolve()),
        "word_count_approx": len(re.findall(r"\b\w+\b", full_text)),
        "paragraph_count": len(document.paragraphs),
        "table_count": len(document.tables),
        "figure_count": len(figure_captions),
        "reference_count": len(references),
        "external_link_count": len(links),
        "rq_count": len(rq_items),
        "ro_count": len(ro_items),
        "chapter_count": len(chapter_headings),
        "critical_phrase_counts": critical_phrases,
        "prohibited_phrase_counts": prohibited,
        "uncited_references": uncited,
        "duplicate_dois": duplicate_dois,
        "table_list_titles": table_list_titles,
        "table_captions": table_captions,
        "figure_list_titles": figure_list_titles,
        "figure_captions": figure_captions,
        "external_links": links,
        "link_results": link_results,
        "checks": checks,
        "passed": all(checks.values()),
    }


def write_markdown(result: dict[str, object], output: Path) -> None:
    lines = [
        "# Final P2 Thesis Audit",
        "",
        f"- Document: `{result['document']}`",
        f"- Approximate word count: {result['word_count_approx']}",
        f"- Chapters / RQs / ROs: {result['chapter_count']} / {result['rq_count']} / {result['ro_count']}",
        f"- Tables / figures / references / external links: {result['table_count']} / {result['figure_count']} / {result['reference_count']} / {result['external_link_count']}",
        f"- Overall automated result: **{'PASS' if result['passed'] else 'REVIEW REQUIRED'}**",
        "",
        "## Checks",
        "",
    ]
    for name, value in result["checks"].items():
        lines.append(f"- {'PASS' if value else 'FAIL'}: `{name}`")
    lines.extend(["", "## Citation and Link Notes", ""])
    lines.append(f"- Potentially uncited references: {len(result['uncited_references'])}")
    lines.append(f"- Duplicate DOI values: {len(result['duplicate_dois'])}")
    if result["link_results"]:
        states: dict[str, int] = {}
        for item in result["link_results"]:
            states[str(item["state"])] = states.get(str(item["state"]), 0) + 1
        lines.append(f"- Link states: {states}")
        for item in result["link_results"]:
            if item["state"] != "reachable":
                lines.append(f"- `{item['state']}` ({item.get('status')}): {item['url']}")
    lines.extend(
        [
            "",
            "## Scope Boundary",
            "",
            "This automated audit checks document structure, internal evidence consistency, citation/reference pairing, hyperlinks, and lists. It does not replace supervisor approval, institutional ethics review, plagiarism/similarity checking, or final signature checks.",
        ]
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the final P2 thesis DOCX.")
    parser.add_argument("document", type=Path)
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    parser.add_argument("--check-urls", action="store_true")
    args = parser.parse_args()

    result = audit(args.document.resolve(), args.check_urls)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(result, args.markdown)
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, indent=2))


if __name__ == "__main__":
    main()
