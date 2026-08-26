from __future__ import annotations

from pathlib import Path
from docx import Document


SRC = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_Final_master_2026-04-18.docx")
OUT_WORKSPACE = Path(r"D:\下载软件\谷歌\malaysia_tourism_demo\results\YANG_JIONG_P1_sentiment_first_2026-04-18.docx")
OUT_DESKTOP = Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_2026-04-18.docx")


REPLACEMENTS = {
    6: "Multilingual Sentiment Analysis of Malaysian Tourism Reviews: Model Comparison, Language-Specific Evaluation, and Downstream Review Intelligence Extensions",
    24: (
        "Malaysia receives a large volume of tourism reviews on public platforms, and these reviews are written in "
        "English, Chinese, Malay, and mixed-language text. This proposal takes multilingual sentiment analysis as the "
        "main task and studies how it can support later review intelligence layers. The dataset contains 21,532 reviews "
        "from Google Play, Tripadvisor, and Google Reviews. The study compares four sentiment models under the same "
        "train, validation, and test split: TF-IDF with LinearSVC, TF-IDF with MultinomialNB, multilingual BERT "
        "(mBERT), and XLM-RoBERTa (XLM-R). mBERT gives the strongest held-out test result, with an accuracy of 0.9291, "
        "a macro-F1 of 0.7668, and a neutral-class F1 of 0.4271. The language-specific results are more mixed. mBERT "
        "is strongest on the dominant English subset, while XLM-R remains competitive on some smaller Chinese, Malay, "
        "and mixed-language subsets. Additional robustness checks give two useful findings. First, simple "
        "language-balanced retraining does not materially improve the traditional baselines. Second, clause-level "
        "weighted aggregation, when used as a direct replacement for whole-review mBERT inference, reduces sentiment "
        "performance instead of improving it. This means the current clause-level design is more useful as an "
        "inspection layer than as the main operational classifier. The proposal then extends the sentiment pipeline "
        "through complaint-state analysis, theme routing, time-aware monitoring, and governance-oriented support. The "
        "complaint-state layer reaches an accuracy of 0.9222 and a macro-F1 of 0.9211 on a manually reviewed sample of "
        "90 cases. The prototype also includes a SQLite database, interactive dashboard pages, and a software testing "
        "package with 40 tests run and 40 passed. These current results show that multilingual sentiment analysis is "
        "the core task in this study, while the downstream layers increase its practical value for tourism review "
        "monitoring and service follow-up."
    ),
    26: "Keywords: multilingual sentiment analysis, Malaysian tourism reviews, mBERT, neutral-class analysis, complaint-state extension",
    87: (
        "This study addresses five research questions. The first question asks how well traditional models and "
        "multilingual transformer models perform on sentiment classification for Malaysian tourism reviews written in "
        "English, Chinese, Malay, and code-mixed text when all models are tested under the same experimental "
        "conditions. The second question asks how sentiment performance changes across English, Chinese, Malay, and "
        "code-mixed reviews rather than only at the full-dataset level. The third question asks what error patterns "
        "appear most often in multilingual tourism sentiment classification, with special attention to the neutral "
        "class and mixed-polarity reviews. The fourth question asks whether simple robustness checks, such as "
        "language-balanced training and clause-level aggregation, improve the main sentiment task. The fifth question "
        "asks how sentiment outputs can be extended through complaint-state analysis, theme routing, and time-aware "
        "monitoring for practical tourism review use."
    ),
    89: (
        "Five research objectives map directly to the five research questions. The first objective is to build and "
        "preprocess a multilingual Malaysian tourism review dataset from three public platforms and preserve the real "
        "language distribution of Malaysian digital tourism content. The second objective is to compare traditional "
        "and transformer-based sentiment models under the same experimental conditions on the same data split, and to "
        "report both overall and language-specific results. The third objective is to analyze the main error patterns "
        "in multilingual sentiment classification, especially those involving neutral reviews and mixed-polarity text. "
        "The fourth objective is to test simple robustness checks, including language-balanced training for the "
        "traditional baselines and clause-level aggregation for mBERT-based review analysis. The fifth objective is to "
        "extend the sentiment pipeline through complaint-state interpretation, theme routing, time-based monitoring, "
        "and a tested review intelligence prototype."
    ),
    94: (
        "This study contributes to three areas. In multilingual NLP research, it provides a controlled comparison "
        "between traditional baselines and multilingual transformer models on a real tourism dataset that contains "
        "English, Chinese, Malay, and code-mixed text. The study does not rely only on one overall score. It also "
        "reports language-specific and neutral-class results, which are important in this task. The finding that "
        "mBERT is strongest overall, while XLM-R remains competitive on some smaller language subsets, shows why model "
        "choice must be tested on the target data rather than copied from published benchmark rankings."
    ),
    95: (
        "In tourism analytics, this study shows why sentiment analysis remains useful but also limited on its own. The "
        "sentiment task is the main focus of the study, yet the complaint-state and theme layers show how polarity can "
        "be translated into more practical categories for service follow-up. The finding that digital transaction "
        "complaints dominate over on-site service quality complaints is itself a useful result for tourism operators."
    ),
    96: (
        "In system design, this study delivers a tested research prototype rather than only model scores. The "
        "prototype includes a SQLite database, dashboard pages, manual evaluation evidence, and a software testing "
        "package. This makes the work easier to verify, extend, and use in practice."
    ),
    172: "Chapter 4: Current Sentiment Results, Downstream Extensions and Expected Contributions",
    173: "4.1 Overall and Language-Specific Sentiment Results",
    174: (
        "The main task in this study is multilingual sentiment classification. The comparison across all four models "
        "shows a clear overall pattern. The two transformer models outperform the two classical baselines on the "
        "held-out test set. mBERT is the strongest overall model, with a test accuracy of 0.9291, a test macro-F1 of "
        "0.7668, and a neutral-class F1 of 0.4271. For this reason, mBERT remains the final operational sentiment "
        "model. Table 4.1 shows the full comparison."
    ),
    175: (
        "Figure 4.1 adds the language-specific view. The results are not identical across languages. mBERT is clearly "
        "strongest on the dominant English subset, where it reaches a test macro-F1 of 0.7640 compared with 0.6986 "
        "for XLM-R. XLM-R stays competitive and is slightly stronger on some smaller subsets, including mixed-language "
        "reviews and Malay reviews. This means the model choice in real multilingual tourism data depends on both "
        "overall performance and the language distribution of the dataset."
    ),
    181: (
        "The neutral class remains the hardest part of the sentiment task. On the held-out test set, neutral-class F1 "
        "is 0.4271 for mBERT, 0.2988 for XLM-R, 0.1449 for TF-IDF + LinearSVC, and 0.0000 for TF-IDF + "
        "MultinomialNB. The by-language pattern is also uneven. mBERT is much stronger than XLM-R on English neutral "
        "reviews and slightly stronger on Chinese neutral reviews, while XLM-R is stronger on the small Malay neutral "
        "subset and both models tie on the small mixed-language neutral subset. These results show two things. First, "
        "transformer models are necessary in this setting. Second, neutral reviews are still not a solved problem "
        "because they often mix praise and complaint in the same text."
    ),
    182: "4.2 Complaint-State Extension Results",
    183: (
        "The complaint-state layer is a downstream extension built on top of the main sentiment task. It asks a "
        "different question from the sentiment classifier. Instead of predicting polarity only, it separates general "
        "opinions, direct complaints, and unresolved or escalated cases. Manual evaluation on 90 sampled reviews gives "
        "an accuracy of 0.9222 and a macro-F1 of 0.9211. This makes complaint-state the strongest validated extension "
        "in the current prototype."
    ),
    184: (
        "Figure 4.2 presents the complaint-state confusion matrix from the manual evaluation sample. The figure shows "
        "that most remaining error comes from the boundary between direct complaints and unresolved or escalated cases, "
        "while the general-opinion class is separated cleanly."
    ),
    187: (
        "Across the full review warehouse of 21,532 reviews, the state distribution is 15,119 general opinions, "
        "5,251 direct complaints, and 1,162 unresolved or escalated cases. These 1,162 open cases matter because they "
        "mark reviews where the user still reports an unresolved problem. A standard sentiment label cannot make this "
        "distinction on its own. The complaint-state layer therefore adds practical value without changing the main "
        "sentiment task."
    ),
    188: "4.3 Theme-Routing Extension Results",
    189: (
        "The theme-routing layer is another downstream extension. It organizes negative reviews into eight operational "
        "categories so that managers can connect negative sentiment to a clearer type of service problem. Table 4.2 "
        "shows the current category distribution."
    ),
    193: (
        "The distribution reveals a useful pattern. Booking, refund, and reservation problems are the largest category "
        "at 37.78%. Technical, app, and payment problems add 18.60%. Customer support problems add 13.09%. Together, "
        "these three digital and transactional categories account for more than 69% of all complaints. In contrast, "
        "on-site service quality and cleanliness problems account for a much smaller share. This means the main source "
        "of dissatisfaction in this dataset lies in the digital service journey around booking, payment, and support, "
        "not only in the physical service experience."
    ),
    194: (
        "The manual spot-check for theme routing gives an acceptable rate of 0.5208, a strict theme accuracy of "
        "0.5208, and a macro-F1 of 0.5335 across 48 cases. These results are moderate and should be read carefully. "
        "Real complaints often mention more than one problem at the same time, so a single-label theme assignment is "
        "often a simplification. The current evaluation sample is also small, so the macro-F1 is not fully stable. At "
        "this stage, the theme-routing layer works best as a monitoring and discovery tool rather than as a "
        "high-precision standalone classifier."
    ),
    195: (
        "These results still have practical value. The layer helps organize negative sentiment into interpretable "
        "operational groups, which makes later monitoring and governance steps easier to use."
    ),
    196: "4.4 Time Intelligence and Governance Extensions",
    197: (
        "The time-intelligence layer shows that Booking, Refund, and Reservation problems are the most active theme in "
        "the recent 90-day window. This theme has 1,178 total complaints, 452 unresolved cases, and 277 complaints in "
        "the last 90 days. Its average star rating is 1.119 out of 5. These numbers make it the highest-priority "
        "theme in the current system. Customer support and complaint handling problems carry a moderately rising trend "
        "label. So do service quality, technical and payment problems, and scam and trust problems. Food quality shows "
        "a strongly rising pattern in the recent window, which suggests a newer or growing problem. Cleanliness shows "
        "a strongly declining pattern, which may mean that recent operational changes have helped."
    ),
    198: (
        "Figure 4.3 gives one example of how the monitoring layer summarizes theme movement across time. It does not "
        "make a causal claim. Instead, it shows how the system turns recent complaint activity into a structured watch "
        "signal that managers can inspect and prioritize."
    ),
    201: (
        "The governance layer connects each theme to a responsible team and a recommended action. For Booking, Refund, "
        "and Reservation problems, the system points to the booking management team and the customer support function. "
        "The recommended actions are to check booking status synchronization between the app and the property "
        "management system, to review and shorten refund processing time, and to set up a faster escalation path for "
        "cases where support has not replied after two or more contact attempts. For Scam, Fake listing, and Trust "
        "problems, the governance layer maps to trust, safety, and compliance functions, with recommendations to "
        "improve listing verification and price transparency at the booking stage."
    ),
    202: (
        "These outputs are intended to support operational monitoring and prioritization. They should not be "
        "interpreted as formal forecasting results or as causal claims about tourism performance beyond the observed "
        "review warehouse."
    ),
    203: "4.5 Prototype Integration and System Testing",
    204: (
        "The software testing package reports 40 tests run with 40 passing and none failing. The test types covered "
        "are black-box tests of external behavior under normal inputs (7 tests), white-box tests of internal logic and "
        "data transformations (6 tests), integration tests of the connections between pipeline components (4 tests), "
        "regression tests confirming that recent changes have not broken previously passing behavior (6 tests), data "
        "quality tests checking the integrity of the review warehouse and export files (6 tests), performance tests "
        "measuring processing speed against defined thresholds (4 tests), compatibility tests across different "
        "environments (4 tests), and supervised-model sanity tests (3 tests). The complete pass result supports the "
        "description of this project as a tested research prototype."
    ),
    205: (
        "The prototype includes four application pages. The Home page gives a research overview. The Place "
        "Intelligence page shows per-venue complaint distributions. The Review Intelligence Lab allows exploratory "
        "analysis, including clause-level inspection and complaint-state review. The Governance and Action Center page "
        "shows current priority rankings, stakeholder mappings, and recommended actions. All data is stored in a "
        "SQLite database."
    ),
    206: (
        "The software testing evidence strengthens the system contribution of this project. It shows that the "
        "prototype is not only analytically meaningful but also operationally stable enough to support demonstration, "
        "inspection, and future extension."
    ),
    207: "4.6 Error Analysis and Robustness Checks",
    208: (
        "This section brings together two kinds of evidence that matter for a multilingual sentiment study: robustness "
        "checks and error analysis. The goal is not only to report the best score, but also to show which simple "
        "changes help, which do not help, and where the model still fails."
    ),
    209: (
        "The first robustness check uses a language-balanced training condition for the two traditional baselines. The "
        "result is almost flat. TF-IDF + LinearSVC changes from a test macro-F1 of 0.6593 to 0.6592, and TF-IDF + "
        "MultinomialNB changes from 0.5782 to 0.5776. This means that simple resampling does not solve the "
        "multilingual difficulty by itself. The main gain in this project comes from contextual multilingual "
        "representation, not from naive balancing."
    ),
    210: (
        "The second robustness check compares plain review-level mBERT with clause-level weighted aggregation mBERT. "
        "This comparison matters because long and code-mixed reviews often contain mixed polarity. However, when "
        "clause-level aggregation is used as a direct replacement for whole-review inference, performance drops rather "
        "than improves. On the test set, accuracy falls from 0.9291 to 0.8969, macro-F1 falls from 0.7668 to 0.6671, "
        "and neutral-class F1 falls from 0.4271 to 0.1963. The same pattern appears on the validation split. This "
        "shows that the current clause-level design is useful for interpretive inspection in the Review Intelligence "
        "Lab, but it should not replace the plain review-level mBERT classifier as the main operational sentiment "
        "model."
    ),
    211: (
        "The remaining errors still follow three patterns. The first is sarcasm, where positive surface words hide a "
        "negative intent. The second is mixed-polarity code-mixed text, where one clause is mildly positive and "
        "another is strongly negative. The third is downstream routing confusion, where strong generic words such as "
        "\"worst\" can overshadow more specific transactional cues such as refund or booking. These patterns explain "
        "why neutral reviews remain difficult and why downstream layers still need explicit rule and evidence design."
    ),
    212: "4.7 Prototype Use Case",
    213: (
        "Figure 4.4 shows the prototype interface used to inspect sentiment outputs and downstream review intelligence "
        "layers. The interface supports review-level inspection, complaint-state interpretation, theme identification, "
        "and governance-oriented follow-up. This figure shows that the project moves from model evaluation to a usable "
        "research prototype."
    ),
    216: (
        "This section traces one review through the pipeline to show how the sentiment result becomes a richer "
        "operational signal. The review reads: \"I booked a hotel room through the app three weeks ago. They sent me "
        "a confirmation email. When I arrived at the hotel, the front desk said there was no record of my booking. I "
        "contacted customer support twice. Nobody replied. I still have not received my refund after two weeks.\""
    ),
    217: (
        "The sentiment model first reads the full review and assigns the label negative. The star rating is one. A "
        "clause-level inspection then confirms that the main clauses are all negative, but this clause-level pass is "
        "used here for interpretation rather than for replacing the main review-level classifier. The complaint-state "
        "layer then detects a booking failure, a missing support response, and an unresolved refund claim. It assigns "
        "the label unresolved or escalated. This tells the system that the case is not just negative. It is still "
        "open."
    ),
    218: (
        "The theme-routing layer finds several relevant keywords in the review: \"booked,\" \"booking,\" "
        "\"confirmation,\" \"refund,\" and \"pending.\" These keywords produce a high confidence score for the "
        "Booking, Refund, and Reservation category. The theme is assigned. The time-intelligence layer then checks the "
        "recent 90-day window for this theme. There are currently 277 complaints in that window with 131 still "
        "unresolved, giving an unresolved ratio of about 47%. This review is added to both counts. The trend label "
        "for this theme is active."
    ),
    219: (
        "The governance layer assigns a high priority score to this theme based on its volume, unresolved ratio, and "
        "average star rating of 1.119. The stakeholder mapping points to the booking management team and the customer "
        "support function. The recommended actions are to check booking confirmation synchronization, review the "
        "refund processing SLA, and create a faster escalation channel for cases where support has not replied. The "
        "final output is a structured governance signal that tells a manager which team should respond, what the "
        "problem is, and how urgent the response needs to be."
    ),
    220: "4.8 Discussion",
    221: (
        "The results lead to four main conclusions. The first is that multilingual transformer models are clearly "
        "better than traditional TF-IDF baselines for this task. The gap is largest on the neutral class. This "
        "matters because neutral reviews often carry mixed signals and early warnings that simple bag-of-words models "
        "miss."
    ),
    222: (
        "The second conclusion is that overall model selection and language-specific behavior are not identical. "
        "mBERT is the best overall operational model on the held-out test set, but XLM-R remains competitive and even "
        "slightly stronger on some smaller subsets. This is a useful reminder that published benchmark rankings do not "
        "automatically determine the best model for a specific real-world dataset."
    ),
    223: (
        "The third conclusion comes from the robustness checks. Simple language-balanced retraining does not "
        "materially improve the traditional baselines, and clause-level weighted aggregation reduces rather than "
        "improves overall sentiment performance when it replaces plain review-level mBERT inference. This means the "
        "main gain in this study comes from multilingual contextual representation, not from naive balancing or from a "
        "direct clause-level substitution."
    ),
    224: (
        "The fourth conclusion is that sentiment classification becomes more valuable when it is followed by carefully "
        "bounded downstream layers. The complaint-state layer is the strongest validated extension. The theme-routing, "
        "time-intelligence, and governance layers then turn sentiment outputs into monitoring and service follow-up "
        "signals. These layers should be treated as practical extensions rather than as replacements for the main "
        "sentiment task."
    ),
    226: (
        "This proposal centers on multilingual sentiment analysis for Malaysian tourism reviews and then extends the "
        "sentiment output through several downstream layers."
    ),
    227: (
        "The current study has already produced a strong working prototype and a stable set of sentiment results. "
        "mBERT is the strongest overall sentiment model for this dataset, with a test macro-F1 of 0.7668 and a "
        "neutral-class F1 of 0.4271. The language-specific results are more mixed, which strengthens rather than "
        "weakens the study because it shows why model selection must be tested on the actual data. The robustness "
        "checks add another clear finding: simple language balancing does not materially improve the traditional "
        "baselines, and clause-level weighted aggregation should remain an interpretive layer rather than the main "
        "operational classifier."
    ),
    228: (
        "This study still has five limitations. First, the neutral class remains difficult, especially when a review "
        "mixes praise and complaint. Second, the current language distribution is dominated by English, so the smaller "
        "Chinese, Malay, and mixed subsets still need more coverage. Third, the complaint-state layer uses a hybrid "
        "rule-assisted design that may need adjustment in other domains. Fourth, the theme-routing layer has only "
        "moderate accuracy on a small manual spot-check. Fifth, the governance outputs are monitoring and "
        "prioritization signals, not automatic decisions or causal claims."
    ),
    229: (
        "Five directions are suggested for future work. The first is to strengthen multilingual sentiment data "
        "coverage, especially for Chinese, Malay, and mixed-language reviews. The second is to improve neutral-class "
        "handling through targeted annotation and better calibration. The third is to test stronger clause weighting "
        "or hierarchical aggregation methods instead of the current simple clause-level substitution. The fourth is "
        "to build a larger labeled dataset for supervised theme classification. The fifth is to move the local "
        "prototype to a more persistent deployment and evaluate stability across time."
    ),
    231: (
        "Among the downstream layers, the complaint-state layer is the strongest validated extension beyond the main "
        "sentiment task. It provides a governance-oriented interpretation that is both practically meaningful and "
        "empirically supported by manual evaluation."
    ),
    232: (
        "This study makes six contributions. The first is a multilingual Malaysian tourism review dataset of 21,532 "
        "reviews covering English, Chinese, Malay, and code-mixed text from three public platforms. This is a more "
        "realistic and harder data setting than most existing benchmark datasets in sentiment analysis research."
    ),
    233: (
        "The second contribution is a controlled four-model sentiment comparison conducted under identical "
        "experimental conditions. The comparison shows that mBERT is the strongest overall model for this specific "
        "dataset, while also documenting the continued competitiveness of XLM-R on some smaller language subsets."
    ),
    234: (
        "The third contribution is a language-specific and neutral-class analysis that shows the model ranking is not "
        "fully uniform across English, Chinese, Malay, and mixed-language subsets. This makes the study more "
        "informative than a single overall score."
    ),
    235: (
        "The fourth contribution is a set of robustness findings. The study shows that simple language-balanced "
        "retraining does not materially improve the traditional baselines and that clause-level weighted aggregation, "
        "when used as a direct replacement for whole-review inference, reduces mBERT sentiment performance. This "
        "clarifies where the real gain comes from and how clause-level analysis should be positioned."
    ),
    236: (
        "The fifth contribution is a set of downstream extensions, including complaint-state analysis, theme routing, "
        "time-aware monitoring, and governance-oriented support. These layers show how sentiment outputs can be turned "
        "into more actionable review intelligence."
    ),
    237: (
        "The sixth contribution is a tested research prototype with 40 out of 40 passing software tests, a SQLite "
        "data store, four interactive application pages, and a manual evaluation package. This gives the study both "
        "analytical and implementation value."
    ),
}


def main() -> None:
    doc = Document(str(SRC))
    for idx, new_text in REPLACEMENTS.items():
        doc.paragraphs[idx].text = new_text
    OUT_WORKSPACE.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_WORKSPACE))
    doc.save(str(OUT_DESKTOP))
    print(f"Saved {OUT_WORKSPACE}")
    print(f"Saved {OUT_DESKTOP}")


if __name__ == "__main__":
    main()
