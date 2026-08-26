from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import zipfile

from docx import Document


SRC = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_2026-04-18.docx")
OUT_WORKSPACE = Path(r"D:\下载软件\谷歌\malaysia_tourism_demo\results\YANG_JIONG_P1_sentiment_first_v2_2026-04-19.docx")
OUT_DESKTOP = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_v2_2026-04-19.docx")
NEW_FIGURE = Path(r"D:\下载软件\谷歌\malaysia_tourism_demo\results\figures\mbert_three_variant_comparison.png")


REPLACEMENTS = {
    24: (
        "Malaysia receives a large volume of tourism reviews on public platforms, and these reviews are written in "
        "English, Chinese, Malay, and mixed-language text. This proposal takes multilingual sentiment analysis as the "
        "main task and studies how it can support later review intelligence layers. The dataset contains 21,532 reviews "
        "from Google Play, Tripadvisor, and Google Reviews. The study compares four sentiment models under the same "
        "train, validation, and test split: TF-IDF with LinearSVC, TF-IDF with MultinomialNB, multilingual BERT "
        "(mBERT), and XLM-RoBERTa (XLM-R). The four-model comparison identifies mBERT as the strongest sentiment "
        "backbone, with a held-out test accuracy of 0.9291, a macro-F1 of 0.7668, and a neutral-class F1 of 0.4271. "
        "The language-specific results are more mixed. mBERT is strongest on the dominant English subset, while XLM-R "
        "remains competitive on some smaller Chinese, Malay, and mixed-language subsets. Additional robustness checks "
        "give three useful findings. First, simple language-balanced retraining does not materially improve the "
        "traditional baselines. Second, direct clause-level replacement weakens mBERT instead of improving it. Third, a "
        "selective contrast-aware blend between review-level and clause-level mBERT signals gives a small improvement, "
        "reaching a held-out test accuracy of 0.9294, a macro-F1 of 0.7677, and a neutral-class F1 of 0.4293. This "
        "contrast-aware blended mBERT is therefore used as the current operational sentiment strategy, while the mBERT "
        "backbone remains unchanged. The proposal then extends the sentiment pipeline through complaint-state analysis, "
        "theme routing, time-aware monitoring, and governance-oriented support. The complaint-state layer reaches an "
        "accuracy of 0.9222 and a macro-F1 of 0.9211 on a manually reviewed sample of 90 cases. The prototype also "
        "includes a SQLite database, interactive dashboard pages, and a software testing package with 40 tests run and "
        "40 passed. These current results show that multilingual sentiment analysis is the core task in this study, "
        "while the downstream layers increase its practical value for tourism review monitoring and service follow-up."
    ),
    151: (
        "Tourism reviews are often long and contain mixed emotions within a single text. A user may praise the room "
        "but complain about refund or support in the same review. For this reason, the system keeps whole-review "
        "mBERT as the main backbone and adds a selective clause-level support step. The review is split into short "
        "clauses, and each clause receives its own sentiment probabilities. The system only blends clause-level and "
        "whole-review signals when the text contains a clear contrastive cue such as \"but,\" \"however,\" "
        "\"但是,\" or \"tapi.\" This contrast-aware design keeps the stability of whole-review inference while "
        "adding extra sensitivity to mixed-polarity multilingual reviews."
    ),
    153: (
        "The four-model comparison selects mBERT as the strongest sentiment backbone. In the held-out comparison, "
        "plain review-level mBERT reaches a test accuracy of 0.9291, a test macro-F1 of 0.7668, and a neutral-class "
        "F1 of 0.4271. XLM-R reaches a test macro-F1 of 0.7264 and a neutral-class F1 of 0.2988. On both the overall "
        "metric and the neutral class, mBERT is the stronger transformer for this dataset. This result was not "
        "expected. An earlier version of this project assumed XLM-R would be better because of its stronger published "
        "cross-lingual benchmark profile. The actual comparison showed the opposite. A later enhancement study keeps "
        "the mBERT backbone and tests two inference variants on top of it, but the backbone choice itself remains "
        "unchanged."
    ),
    174: (
        "The main task in this study is multilingual sentiment classification. The comparison across all four models "
        "shows a clear overall pattern. The two transformer models outperform the two classical baselines on the "
        "held-out test set. mBERT is the strongest backbone, with a test accuracy of 0.9291, a test macro-F1 of "
        "0.7668, and a neutral-class F1 of 0.4271. For this reason, mBERT is selected as the main sentiment backbone. "
        "Table 4.1 shows the full comparison. A later robustness section then tests whether a small task-level "
        "enhancement can improve mBERT further without changing the underlying backbone."
    ),
    210: (
        "The second robustness check stays within the mBERT family. It compares plain review-level mBERT, direct "
        "clause-level aggregation mBERT, and a selective contrast-aware blended mBERT. This comparison matters because "
        "long and code-mixed reviews often contain mixed polarity. Direct clause-level replacement is clearly weaker "
        "than plain review-level inference. On the test set, accuracy falls from 0.9291 to 0.8969, macro-F1 falls "
        "from 0.7668 to 0.6671, and neutral-class F1 falls from 0.4271 to 0.1963. By contrast, the selective "
        "contrast-aware blend activates on about 10.9% of the test reviews and gives a small improvement over the "
        "plain model, reaching a test accuracy of 0.9294, a macro-F1 of 0.7677, and a neutral-class F1 of 0.4293. "
        "The validation split shows the same direction of change. This means clause-level signals are useful when "
        "they are used selectively, not when they replace whole-review inference. Figure 4.4 summarizes all three "
        "variants on the held-out test set."
    ),
    211: "Figure 4.4. Plain review-level mBERT, direct clause-level aggregation mBERT, and contrast-aware blended mBERT on the held-out test set.",
    219: (
        "The sentiment model first reads the full review and assigns the label negative. The star rating is one. If "
        "the review contains a strong contrastive cue, the operational system can blend review-level and clause-level "
        "signals, but the whole-review mBERT backbone remains the main source of stability. A clause-level inspection "
        "then helps explain which parts of the review carry the strongest negative meaning. The complaint-state layer "
        "then detects a booking failure, a missing support response, and an unresolved refund claim. It assigns the "
        "label unresolved or escalated. This tells the system that the case is not just negative. It is still open."
    ),
    225: (
        "The third conclusion comes from the robustness checks. Simple language-balanced retraining does not "
        "materially improve the traditional baselines. Direct clause-level replacement also reduces rather than "
        "improves overall sentiment performance. However, a small selective blend between whole-review and "
        "clause-level mBERT signals does help. This means the main gain in this study still comes from multilingual "
        "contextual representation, but careful task-level design can add a modest extra improvement without changing "
        "the backbone model."
    ),
    229: (
        "The current study has already produced a strong working prototype and a stable set of sentiment results. "
        "The four-model comparison identifies mBERT as the strongest overall backbone for this dataset, with a plain "
        "review-level test macro-F1 of 0.7668 and a neutral-class F1 of 0.4271. The language-specific results are "
        "more mixed, which strengthens rather than weakens the study because it shows why model selection must be "
        "tested on the actual data. The second-round robustness checks add another clear finding: simple language "
        "balancing does not materially improve the traditional baselines, direct clause-level replacement weakens the "
        "main model, but a selective contrast-aware blend provides a small improvement and therefore becomes the "
        "current operational sentiment strategy."
    ),
    231: (
        "Five directions are suggested for future work. The first is to strengthen multilingual sentiment data "
        "coverage, especially for Chinese, Malay, and mixed-language reviews. The second is to improve neutral-class "
        "handling through targeted annotation and better calibration. The third is to test stronger hierarchical, "
        "complaint-aware, or contrast-aware aggregation methods beyond the current lightweight blending strategy. The "
        "fourth is to build a larger labeled dataset for supervised theme classification. The fifth is to move the "
        "local prototype to a more persistent deployment and evaluate stability across time."
    ),
    237: (
        "The fourth contribution is a set of robustness and enhancement findings. The study shows that simple "
        "language-balanced retraining does not materially improve the traditional baselines, that direct clause-level "
        "replacement weakens mBERT sentiment performance, and that a selective contrast-aware blend gives a small but "
        "consistent improvement over the plain review-level mBERT model. This clarifies where the real gain comes "
        "from and how clause-level analysis should be positioned."
    ),
}


def replace_image(docx_path: Path, image_name: str, replacement_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        with zipfile.ZipFile(docx_path, "r") as source_zip:
            source_zip.extractall(tmp_root)
        target = tmp_root / "word" / "media" / image_name
        if not target.exists():
            raise FileNotFoundError(f"Could not find {image_name} inside {docx_path.name}")
        shutil.copy2(replacement_path, target)
        rebuilt = docx_path.with_suffix(".tmp.docx")
        with zipfile.ZipFile(rebuilt, "w", zipfile.ZIP_DEFLATED) as out_zip:
            for file_path in tmp_root.rglob("*"):
                if file_path.is_file():
                    out_zip.write(file_path, file_path.relative_to(tmp_root))
        docx_path.unlink(missing_ok=True)
        rebuilt.replace(docx_path)


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Source document not found: {SRC}")
    if not NEW_FIGURE.exists():
        raise FileNotFoundError(f"Replacement figure not found: {NEW_FIGURE}")

    document = Document(SRC)
    for index, new_text in REPLACEMENTS.items():
        if index >= len(document.paragraphs):
            raise IndexError(f"Paragraph index {index} not found in source document.")
        document.paragraphs[index].text = new_text

    OUT_WORKSPACE.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT_WORKSPACE)
    document.save(OUT_DESKTOP)

    replace_image(OUT_WORKSPACE, "image6.png", NEW_FIGURE)
    replace_image(OUT_DESKTOP, "image6.png", NEW_FIGURE)

    print(f"Saved updated proposal to {OUT_WORKSPACE}")
    print(f"Saved updated proposal to {OUT_DESKTOP}")


if __name__ == "__main__":
    main()
