from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import zipfile

from docx import Document


SRC = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_v2_2026-04-19.docx")
OUT_WORKSPACE = Path("results/YANG_JIONG_P1_sentiment_first_v3_2026-04-19.docx")
OUT_DESKTOP = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_v3_2026-04-19.docx")
NEW_FIGURE = Path("results/colab_import_selected_backbone_exact_2026-04-19/selected_backbone_exact.png")


REPLACEMENTS = {
    24: (
        "Malaysia receives a large volume of tourism reviews on public platforms, and these reviews are written in "
        "English, Chinese, Malay, and mixed-language text. This proposal takes multilingual sentiment analysis as the "
        "main task and studies how it can support later review intelligence layers. The dataset contains 21,532 reviews "
        "from Google Play, Tripadvisor, and Google Reviews. The study compares four sentiment models under the same "
        "train, validation, and test split: TF-IDF with LinearSVC, TF-IDF with MultinomialNB, multilingual BERT "
        "(mBERT), and XLM-RoBERTa (XLM-R). The four-model comparison identifies plain review-level mBERT as the "
        "strongest sentiment backbone, with a held-out test accuracy of 0.9291, a macro-F1 of 0.7668, and a "
        "neutral-class F1 of 0.4271. The language-specific results are more mixed. mBERT is strongest on the dominant "
        "English subset, while XLM-R remains competitive on some smaller Chinese, Malay, and mixed-language subsets. "
        "The later enhancement program adds four more findings. First, simple language-balanced retraining does not "
        "materially improve the traditional baselines. Second, direct clause-level replacement weakens mBERT instead of "
        "improving it. Third, a lightweight local contrast-aware blend gives the strongest macro-F1 and neutral-class "
        "F1 in the current pipeline, reaching 0.7677 and 0.4293 on the held-out test set. Fourth, an exact "
        "neutral-aware focal-loss continuation on the selected backbone raises overall test accuracy to 0.9382, but "
        "lowers macro-F1 to 0.7545 and neutral-class F1 to 0.3704. These results show that the sentiment layer now "
        "has a real enhancement study, but different enhancements favor different targets. The proposal then extends "
        "the sentiment pipeline through complaint-state analysis, theme routing, time-aware monitoring, and "
        "governance-oriented support. The complaint-state layer reaches an accuracy of 0.9222 and a macro-F1 of "
        "0.9211 on a manually reviewed sample of 90 cases. The prototype also includes a SQLite database, interactive "
        "dashboard pages, and a software testing package with 40 tests run and 40 passed. These current results show "
        "that multilingual sentiment analysis is the core task in this study, while the downstream layers increase its "
        "practical value for tourism review monitoring and service follow-up."
    ),
    151: (
        "After backbone selection, the study tests two enhancement directions on the same plain review-level mBERT "
        "checkpoint. The first direction changes training. It replaces weighted cross-entropy with neutral-aware focal "
        "loss so that hard neutral examples keep more influence during optimization. The second direction changes "
        "inference. It checks whether clause-level signals should be blended with whole-review logits only when the "
        "review contains explicit contrastive markers in English, Malay, or Chinese."
    ),
    152: "3.4.3 Sentiment Enhancement Studies and Final Configuration",
    153: (
        "The neutral-aware focal-loss setting keeps the same selected backbone, the same optimizer family, the same "
        "data split, and the same early stopping logic. Only the loss design changes. The focusing parameter gamma is "
        "2.0. The alpha weights are set from inverse class frequency: 0.328 for positive, 0.707 for negative, and "
        "0.965 for neutral. The exact contrast-aware blend flags reviews containing markers such as but, however, "
        "tapi, tetapi, \u4f46\u662f, or \u4e0d\u8fc7. For those reviews, the system splits the text into clauses and "
        "blends 0.4 of the full-review logit with 0.6 of the mean clause logit. Reviews without a detected contrastive "
        "cue keep the plain review-level prediction. This exact blend is stricter than the lighter local prototype "
        "blend used in the dashboard, so its effect can be measured under controlled conditions."
    ),
    154: (
        "These settings produce four selected-backbone variants: plain review-level mBERT, exact ContrastBlend, exact "
        "FocalLoss, and exact FocalLoss + exact ContrastBlend. The classical TF-IDF models remain reference baselines, "
        "and XLM-R remains the transformer comparison model. The selected plain mBERT therefore becomes the "
        "enhancement-study baseline. In the current prototype, the lightweight local contrast-aware blend remains the "
        "operational sentiment strategy because it gives the strongest macro-F1 and neutral-class F1, while exact "
        "FocalLoss gives the strongest overall accuracy."
    ),
    174: (
        "The main task in this study is multilingual sentiment classification. The comparison across all four models "
        "shows a clear overall pattern. The two transformer models outperform the two classical baselines on the "
        "held-out test set. mBERT is the strongest backbone, with a test accuracy of 0.9291, a test macro-F1 of "
        "0.7668, and a neutral-class F1 of 0.4271. For this reason, plain review-level mBERT becomes the selected "
        "backbone for all later enhancement studies. Table 4.1 shows the four-model comparison. Section 4.6 then "
        "tests whether training-level and inference-level enhancements can improve the selected backbone further."
    ),
    179: "Table 4.1. Four-model backbone comparison on the held-out test set.",
    181: (
        "The neutral class remains the hardest part of the sentiment task. On the held-out test set, neutral-class F1 "
        "is 0.4271 for mBERT, 0.2988 for XLM-R, 0.1449 for TF-IDF + LinearSVC, and 0.0000 for TF-IDF + MultinomialNB. "
        "The by-language pattern is also uneven. mBERT is much stronger than XLM-R on English neutral reviews and "
        "slightly stronger on Chinese neutral reviews, while XLM-R is stronger on the small Malay neutral subset and "
        "both models tie on the small mixed-language neutral subset. These results show two things. First, transformer "
        "models are necessary in this setting. Second, neutral reviews are still not a solved problem because they "
        "often mix praise and complaint in the same text. The later enhancement studies improve either overall "
        "accuracy or the macro and neutral balance, but they do not remove this difficulty completely."
    ),
    208: (
        "This section brings together the enhancement studies and the remaining error patterns in the sentiment layer. "
        "The goal is not only to report the best score, but to show what changes when the selected mBERT backbone is "
        "modified at the training stage or at the inference stage. This matters because a research contribution in the "
        "sentiment layer must go beyond backbone selection alone."
    ),
    209: (
        "The first robustness check uses a language-balanced training condition for the two traditional baselines. The "
        "result is almost flat. TF-IDF + LinearSVC changes from a test macro-F1 of 0.6593 to 0.6592, and TF-IDF + "
        "MultinomialNB changes from 0.5782 to 0.5776. This means simple resampling does not solve the multilingual "
        "difficulty by itself. The main gain still comes from contextual multilingual representation."
    ),
    210: (
        "The second robustness check is a controlled enhancement study on the selected backbone itself. It compares "
        "four variants under the same split: plain review-level mBERT, exact ContrastBlend, exact FocalLoss, and "
        "exact FocalLoss + exact ContrastBlend. The exact ContrastBlend variant is weaker than the plain backbone. "
        "Its test macro-F1 falls from 0.7668 to 0.7365 and its neutral-class F1 falls from 0.4271 to 0.3448. Exact "
        "FocalLoss changes the trade-off in a different way. It raises test accuracy from 0.9291 to 0.9382, but "
        "lowers macro-F1 to 0.7545 and neutral-class F1 to 0.3704. Adding exact ContrastBlend on top of exact "
        "FocalLoss does not recover the loss. Figure 4.4 summarizes these four selected-backbone variants."
    ),
    211: (
        "Figure 4.4. Controlled enhancement study on the selected mBERT backbone: plain review-level inference, exact "
        "ContrastBlend, exact FocalLoss, and exact FocalLoss + exact ContrastBlend."
    ),
    212: (
        "An earlier exploratory local study adds one more useful result. Direct clause-level aggregation is clearly "
        "harmful, but a lighter local contrast-aware blend gives a very small positive shift, reaching a test accuracy "
        "of 0.9294, a macro-F1 of 0.7677, and a neutral-class F1 of 0.4293. A separate language-tag training study "
        "also gives mixed results and does not beat the strongest existing variants. Together, these findings show "
        "that not every multilingual or clause-level trick helps, and that the choice of enhancement depends on "
        "whether the target is overall accuracy or neutral-sensitive macro balance."
    ),
    213: (
        "The remaining errors still follow three patterns. The first is sarcasm, where positive surface words hide a "
        "negative intent. The second is mixed-polarity text, including code-mixed reviews where one clause is mildly "
        "positive and another is strongly negative. The third is transactional detail loss, where strong generic words "
        "such as worst can overshadow more specific refund, booking, or support cues. The focal-loss result supports "
        "the same interpretation. It raises overall accuracy, especially on English and Chinese subsets, but it does "
        "not fully solve the hard neutral cases created by mixed polarity and ambiguous service narratives."
    ),
    223: (
        "The results lead to four main conclusions. The first is that multilingual transformer models are clearly "
        "better than traditional TF-IDF baselines for this task. The gap is largest on the neutral class. This matters "
        "because neutral reviews often carry mixed signals and early warnings that simple bag-of-words models miss. "
        "This is why mBERT is selected as the backbone for all later enhancement studies."
    ),
    225: (
        "The third conclusion comes from the enhancement studies. Simple language-balanced retraining does not "
        "materially improve the traditional baselines. Direct clause-level replacement and the rigid exact "
        "ContrastBlend both reduce macro-F1 and neutral sensitivity on the selected backbone. Exact FocalLoss changes "
        "the trade-off in a different direction. It raises test accuracy to 0.9382, but it lowers macro-F1 to 0.7545 "
        "and neutral-class F1 to 0.3704. A lighter local contrast-aware blend remains strongest on macro-F1 and "
        "neutral-class F1, reaching 0.7677 and 0.4293. This means the sentiment layer now has a real enhancement "
        "result, but the gain depends on the evaluation target."
    ),
    229: (
        "The current study has already produced a strong working prototype and a fuller sentiment research chain. The "
        "four-model comparison identifies plain review-level mBERT as the strongest backbone for this dataset. The "
        "later enhancement studies then show a real trade-off inside the same backbone family. Exact FocalLoss gives "
        "the strongest overall accuracy at 0.9382. The lightweight local contrast-aware variant remains strongest on "
        "macro-F1 and neutral-class F1 at 0.7677 and 0.4293. This means the sentiment layer now contributes more than "
        "model selection alone. It also provides a tested enhancement program with clearly bounded gains and failures."
    ),
    230: (
        "This study still has six limitations. First, the neutral class remains difficult, especially when a review "
        "mixes praise and complaint. Second, the current language distribution is dominated by English, so the smaller "
        "Chinese, Malay, and mixed subsets still need more coverage. Third, no single enhancement wins every sentiment "
        "metric at the same time, which means the choice between accuracy and neutral-sensitive macro balance is still "
        "a trade-off. Fourth, the complaint-state layer uses a hybrid rule-assisted design that may need adjustment in "
        "other domains. Fifth, the theme-routing layer has only moderate accuracy on a small manual spot-check. Sixth, "
        "the governance outputs are monitoring and prioritization signals, not automatic decisions or causal claims."
    ),
    231: (
        "Five directions are suggested for future work. The first is to strengthen multilingual sentiment data "
        "coverage, especially for Chinese, Malay, and mixed-language reviews. The second is to improve neutral-class "
        "handling through targeted annotation, multi-objective loss design, and better calibration. The third is to "
        "test stronger hierarchical, complaint-aware, or contrast-aware aggregation methods that can keep the accuracy "
        "gain of focal loss while preserving neutral sensitivity. The fourth is to build a larger labeled dataset for "
        "supervised theme classification. The fifth is to move the local prototype to a more persistent deployment and "
        "evaluate stability across time."
    ),
    235: (
        "The second contribution is a controlled four-model sentiment comparison conducted under identical experimental "
        "conditions. The comparison shows that mBERT is the strongest overall model for this specific dataset, while "
        "also documenting the continued competitiveness of XLM-R on some smaller language subsets. This same "
        "comparison also establishes the selected-backbone baseline for the later enhancement studies."
    ),
    237: (
        "The fourth contribution is a full sentiment-layer enhancement study on top of the selected backbone. The "
        "study shows that simple language-balanced retraining does not materially improve the traditional baselines, "
        "that direct clause-level replacement and rigid exact clause blending weaken mBERT on macro-F1 and neutral "
        "sensitivity, that a lightweight local contrast-aware blend gives the strongest macro-F1 and neutral-class F1, "
        "and that exact FocalLoss gives the strongest overall accuracy. This makes the sentiment layer more than a "
        "pure model-selection exercise."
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

    # Clarify the selected-backbone label in Table 4.1.
    sentiment_table = document.tables[0]
    if len(sentiment_table.rows) >= 5:
        sentiment_table.rows[4].cells[0].text = "mBERT (Selected Backbone)"

    OUT_WORKSPACE.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT_WORKSPACE)
    document.save(OUT_DESKTOP)

    replace_image(OUT_WORKSPACE, "image6.png", NEW_FIGURE)
    replace_image(OUT_DESKTOP, "image6.png", NEW_FIGURE)

    print(f"Saved updated proposal to {OUT_WORKSPACE}")
    print(f"Saved updated proposal to {OUT_DESKTOP}")


if __name__ == "__main__":
    main()
