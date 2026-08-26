from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_drafts"
DATE_TAG = "2026-06-24"
BASE_NAME = f"YANG_JIONG_P1_DEFENSE_COMPLETE_QA_BANK_{DATE_TAG}"


SECTIONS = [
    (
        "Part A. Questions You Must Be Able to Answer",
        [
            ("What is the main problem addressed by this study?",
             "The study addresses the gap between large multilingual review collections and useful management information. Sentiment labels show whether a review is positive, neutral, or negative, but they do not show which service problems need action. The study therefore combines multilingual sentiment benchmarking with multi-label complaint topic identification."),
            ("What is the overall aim of the study?",
             "The aim is to build and validate an applied multilingual NLP workflow for Malaysian tourism reviews. The workflow compares sentiment models, adapts XLM-R to Malaysian tourism language, identifies several complaint topics in one review, and connects the output to a research prototype."),
            ("What is the main contribution or novelty?",
             "The contribution is not a new Transformer architecture. It is a complete applied AI study that combines a verified Malaysian multilingual review benchmark, a tourism-adapted XLM-R encoder, a multi-label complaint task, controlled statistical validation, a natural audit split, and a tested Streamlit prototype."),
            ("Is MY-TourXLM-R a new architecture?",
             "No. MY-TourXLM-R keeps the XLM-R architecture. Its encoder weights are adapted through 30,000 steps of masked language model pretraining on a 150,000-sentence language-balanced Malaysian tourism corpus."),
            ("What is MY-TourXLM-R-ML?",
             "MY-TourXLM-R-ML uses the domain-adapted MY-TourXLM-R encoder and a sigmoid multi-label classification head. The sigmoid outputs allow one review to receive several complaint topics instead of forcing one softmax class."),
            ("Why are sentiment analysis and complaint identification both included?",
             "They answer different levels of the same management problem. Sentiment analysis provides broad monitoring, while complaint topics explain what caused dissatisfaction. The sentiment task is the benchmark task, and complaint identification is the main actionable task."),
            ("Why did you change the complaint task from single-label to multi-label?",
             "The Round 4 error analysis showed that many reviews contain more than one valid complaint. Forty-six percent of the sampled errors involved true multi-label content. A single-label target hides valid secondary topics, so the multi-label formulation better matches the review content."),
            ("What is the main numerical result?",
             "On the fixed controlled test split, XLM-R-ML reaches 0.6032 macro-F1 and MY-TourXLM-R-ML reaches 0.6188. The gain is 0.0156, the paired bootstrap 95 percent confidence interval is [0.0026, 0.0294], and all five random seeds favour MY-TourXLM-R-ML."),
            ("What can you claim about the natural audit result?",
             "I can claim comparable performance, not a significant improvement. The audit macro-F1 values are 0.6421 and 0.6423, so the difference is about 0.0002 and its confidence interval crosses zero."),
            ("Why is macro-F1 around 0.62 acceptable when other projects report 0.90 or more?",
             "Scores cannot be compared across different tasks and datasets. This task has seven subjective complaint topics, multilingual and code-mixed text, class imbalance, and multi-label outputs. Macro-F1 also gives equal weight to difficult minority labels, so it is stricter than overall accuracy on an easier binary task."),
            ("Are the research problems, questions, and objectives aligned?",
             "Yes. SP1, RQ1, and RO1 address multilingual sentiment comparison. SP2, RQ2, and RO2 address domain adaptation for actionable complaint topics. SP3, RQ3, and RO3 address the single-label ceiling through multi-label modelling. Statistical validation is a cross-cutting method used across the objectives."),
            ("What is the strongest limitation?",
             "The main limitation is external generalisation. The controlled test gain is statistically supported, but the natural audit gain is not. The audit split also does not cover every language and domain combination, so a new independent audit set is needed before making a broad operational claim."),
        ],
    ),
    (
        "Part B. Slides 1-2: Title and Introduction",
        [
            ("Why did you choose Malaysian tourism reviews?",
             "Tourism is economically important in Malaysia and produces large volumes of public feedback. The collected reviews also contain several languages and code-mixed text, which creates a meaningful applied AI problem rather than a simple English-only benchmark."),
            ("Why is this an Artificial Intelligence project rather than only a tourism study?",
             "The main work concerns dataset construction, multilingual representation learning, Transformer fine-tuning, multi-label classification, statistical evaluation, and system deployment. Tourism is the application domain, while the research methods and technical contribution are in applied AI and NLP."),
            ("Where do the 37.96 million visitors and RM106.8 billion figures come from?",
             "They come from Tourism Malaysia's 2024 tourism statistics. They provide economic context for the study, but they are not used as model inputs or evidence of model performance."),
            ("Why use online reviews as data?",
             "Reviews contain direct descriptions of service experiences at scale. They are available across different tourism services and can reveal recurring complaints that are difficult to identify through manual reading alone."),
            ("Why did you choose Google Play, Tripadvisor, and Google Reviews?",
             "The platforms cover different parts of the tourism experience. Google Play represents booking and travel-service applications, Tripadvisor covers hotels, restaurants, and attractions, and Google Reviews adds place-level feedback. This diversity is useful, but it is also treated as a boundary condition because platform distributions differ."),
            ("Why is Google Play relevant to tourism if it contains app reviews?",
             "Travel applications are part of the tourism service journey. Complaints about booking, payment, support, or access can affect a visitor before and during a trip. I therefore include Google Play as a travel-service source and do not present it as the same type of venue data as Tripadvisor."),
            ("Why are there only 211 Google Reviews rows?",
             "That source was a smaller location-level supplement, while Google Play and Tripadvisor formed the main historical backbone. I report the imbalance openly and do not claim that the three platforms are equally represented."),
            ("Can you generalise the language distribution to all Malaysian tourism reviews?",
             "No. The English, Chinese, Malay, and code-mixed distribution is a descriptive property of the collected dataset. It should not be presented as a population estimate for every Malaysian tourism platform."),
        ],
    ),
    (
        "Part C. Slides 3-5: Problems, RQs, and ROs",
        [
            ("Why are there exactly three research problems?",
             "The three problems form a direct progression. The first concerns multilingual input, the second concerns the limited actionability of sentiment, and the third concerns the loss of information caused by a single-label complaint target. This structure allows one research question and one objective for each problem."),
            ("Why is weak validation not a fourth research problem?",
             "Validation is not a separate application question. It is a methodological requirement used across all three objectives through fixed splits, five seeds, paired bootstrap confidence intervals, inter-annotator agreement, error analysis, an audit set, and prototype checks."),
            ("Should research questions come before research objectives?",
             "Yes. The logic is problem, then research question, then objective. The question states what must be answered, while the objective states the work carried out to answer it."),
            ("What is the difference between RQ2 and RQ3?",
             "RQ2 tests whether tourism-specific continued pretraining improves the encoder for seven-class complaint classification. RQ3 tests whether the complaint task should be multi-label and whether the adapted multi-label model improves over the direct XLM-R-ML baseline."),
            ("Why does RQ3 explicitly ask for statistical significance?",
             "A small score difference may be caused by random seeds or the sampled test rows. RQ3 therefore requires a paired statistical comparison rather than accepting a single higher score as evidence."),
            ("Why is the Streamlit prototype not a separate research objective?",
             "The prototype is an applied output that demonstrates the use of the model. The main research questions concern model comparison, domain adaptation, and multi-label task design. Making the prototype a separate objective would weaken the one-to-one problem-question-objective structure."),
            ("Why is RO1 based on 21,532 reviews if the final sentiment split has 21,141 rows?",
             "The 21,532 figure is the complete source-level warehouse and benchmark collection. After platform, date, language, and validity filtering, 21,141 rows enter the fixed sentiment experiment. I distinguish the collected warehouse from the trainable experiment set when discussing implementation details."),
            ("Why use a 150,000-sentence corpus for adaptation?",
             "It provides enough in-domain text for continued masked language model training while allowing language balancing across English, Chinese, and Malay-related text. The corpus is separate from the supervised test labels, so it adapts language representation rather than memorising test answers."),
            ("Why use 30,000 TAPT steps?",
             "The study evaluated intermediate checkpoints and retained the 30,000-step encoder because it produced the strongest stable downstream result. The architecture and downstream comparison remain unchanged, so the effect comes from the adapted encoder weights."),
            ("What would count as successful completion of the three objectives?",
             "RO1 requires a reproducible multilingual sentiment comparison. RO2 requires a matched comparison between vanilla and tourism-adapted XLM-R. RO3 requires a fixed multi-label benchmark and statistical comparison with the direct XLM-R-ML baseline, including controlled and audit results."),
        ],
    ),
    (
        "Part D. Slides 6-9: Literature Review and Research Gap",
        [
            ("Why are only three papers shown in the presentation?",
             "A ten-minute presentation cannot show the full literature review. The three papers are anchor studies for the three methodological areas: Southeast Asian tourism review mining, Transformer complaint identification, and adaptive pretraining. The report contains the wider reference base."),
            ("Why did you select Nawawi et al. (2024)?",
             "It is a closely related Southeast Asian tourism review study and shows the value of aspect-level analysis. Its limitations also help define this study's gap: it does not provide the same controlled Malaysian trilingual benchmark, verified complaint gold set, or multi-seed multi-label comparison."),
            ("How is aspect-based sentiment analysis different from complaint topic identification?",
             "Aspect-based sentiment links sentiment to an aspect. Complaint topic identification focuses specifically on operational problem categories and can assign several complaint topics to one review. The tasks overlap conceptually, but the label definitions and intended output are different."),
            ("Why did you select Jin and Aletras (2020)?",
             "Their work provides a strong Transformer-based complaint identification reference. It supports using pretrained encoders, while its English social-media and mainly binary or single-label setting shows why a multilingual tourism-specific extension is needed."),
            ("Why did you select Gururangan et al. (2020)?",
             "It provides the methodological basis for continued domain and task-adaptive pretraining. MY-TourXLM-R applies that principle to Malaysian tourism text and then evaluates it on sentiment and complaint tasks."),
            ("What is the difference between DAPT and TAPT?",
             "Domain-adaptive pretraining continues language-model training on broad in-domain text. Task-adaptive pretraining uses text closer to the target task. This study uses a Malaysian tourism corpus designed to be close to the complaint task, so it is described as task-adaptive pretraining."),
            ("How did the literature lead to the research gap?",
             "The literature shows three separate strengths but not their integration. Tourism studies provide domain applications, complaint studies provide classification methods, and adaptive pretraining studies provide representation methods. The gap is a verified multilingual Malaysian tourism benchmark with multi-label complaints and statistically controlled evaluation."),
            ("Can you claim that no previous study exists?",
             "The safe wording is that no equivalent verified trilingual Malaysian tourism complaint benchmark was identified in the reviewed literature. I avoid an absolute worldwide first claim unless it is supported by a formal systematic review."),
            ("Why not use only the newest large language models?",
             "The research needs reproducible, locally trainable baselines and controlled comparisons. Encoder models allow fixed weights, five-seed training, per-row predictions, and paired statistical testing. LLM zero-shot comparisons can be supplementary, but they do not replace the supervised benchmark."),
            ("Is the research gap only low model accuracy?",
             "No. The gap includes task definition, verified labels, multilingual coverage, statistical uncertainty, and deployment evidence. A score increase alone would not solve the problem if the labels or evaluation design were weak."),
        ],
    ),
    (
        "Part E. Slides 10-13: Research Design, Data, and Methods",
        [
            ("Why use a staged research workflow?",
             "The stages keep the evidence traceable. Data construction is separated from model development, model selection is separated from final evaluation, and the prototype is separated from the statistical claim. This reduces the risk of presenting one system score without knowing which design choice caused it."),
            ("What preprocessing is applied?",
             "The pipeline standardises text fields, removes invalid rows, applies source and date filters, controls duplicates, assigns language groups, creates labels, and writes fixed train, validation, test, and audit splits. Transformer tokenisation is applied after these dataset controls."),
            ("Why do you not translate every review into English?",
             "Translation can remove code-mixed cues, introduce errors, and make the model dependent on another system. Multilingual encoders allow the study to preserve the original review text and evaluate cross-language representations directly."),
            ("Why do you not use stemming, lemmatisation, or stop-word removal for the Transformer models?",
             "Subword Transformer tokenisers are designed to use the original sentence context. Aggressive word-level preprocessing can remove negation or phrase structure, so the study uses light cleaning and lets the pretrained tokenizer handle the text."),
            ("How are sentiment labels created?",
             "The sentiment benchmark uses the project's documented rating-to-label mapping for positive, neutral, and negative classes, followed by validity checks and fixed splits. The modelling report should distinguish these operational labels from independently hand-annotated sentiment labels."),
            ("How are complaint labels created?",
             "Complaint topics are verified through a codebook and multiple rounds of annotation refinement. Each multi-label row contains a primary topic, optional additional topics, a complete label set, and seven binary indicators for the final topics."),
            ("Why are there seven complaint labels?",
             "The seven labels cover recurring operational complaints while keeping enough examples per class: food, service, facility condition, cleanliness, value, location access, and other. A more detailed taxonomy would increase sparsity and annotation disagreement."),
            ("Why keep an 'other' class if it is ambiguous?",
             "Some valid complaints do not fit the six operational categories. Removing them would force an incorrect label. The other class preserves coverage, but its ambiguity is reported as a limitation and a future codebook refinement target."),
            ("Why use TF-IDF and Logistic Regression?",
             "They provide a transparent classical baseline. Without a classical baseline, it would be unclear whether the Transformer complexity is justified by the data."),
            ("Why use mBERT and XLM-R?",
             "Both are established multilingual encoders and provide reproducible neural baselines. mBERT performs best on the sentiment task, while XLM-R is the stronger and more suitable backbone for complaint modelling and continued pretraining."),
            ("Why does mBERT win sentiment while XLM-R is used for complaint modelling?",
             "Model ranking is task dependent. Sentiment and complaint classification have different labels, class distributions, and text cues. The backbone for each proposed extension is selected from the relevant task comparison rather than assumed to be universally best."),
            ("Why use a sigmoid head instead of softmax?",
             "Softmax forces all class probabilities to compete and normally returns one class. Sigmoid treats each topic as a separate binary decision, which allows food and service, for example, to be predicted together."),
            ("Why use per-label thresholds?",
             "Different labels have different frequencies and score distributions. A single threshold can over-predict one class and under-predict another. Per-label thresholds are selected only on validation data and then frozen for test and audit evaluation."),
            ("Did you tune thresholds on the test set?",
             "No. Thresholds are selected on the validation split. The selected thresholds are then applied unchanged to the controlled test and natural audit splits to avoid test leakage."),
            ("Why use macro-F1 as the primary metric?",
             "Macro-F1 computes F1 for each label and then gives every label equal weight. It prevents frequent classes from hiding weak performance on minority complaint topics."),
            ("Why also report micro-F1, samples-F1, subset accuracy, and Hamming loss?",
             "Each metric measures a different multi-label property. Micro-F1 measures total label decisions, samples-F1 measures per-review overlap, subset accuracy requires the complete label set to match, and Hamming loss measures wrong label decisions. Together they prevent a one-metric interpretation."),
            ("Why use five random seeds?",
             "Fine-tuning Transformers can change with random initialisation and data order. Five seeds show whether an improvement is consistent rather than caused by one favourable run."),
            ("Why use five seeds instead of five-fold cross-validation?",
             "The study tests training stability on one fixed benchmark split, so seeds are the correct control for optimisation randomness. Cross-validation answers a different question about split variability and is more expensive. It can be added later, but it should not replace the fixed final test and audit sets."),
            ("Why use paired bootstrap confidence intervals?",
             "Both models predict the same rows, so the comparison is paired. Bootstrap resampling estimates the uncertainty of the performance difference without assuming a normal distribution. A significant claim is made only when the interval excludes zero."),
            ("Why use 1,000 bootstrap resamples?",
             "One thousand resamples provide a practical balance between stable interval estimation and computation. The bootstrap seed and prediction files are fixed so the analysis is reproducible."),
            ("What is inter-annotator agreement and why is it needed?",
             "Inter-annotator agreement measures whether independent annotators apply the codebook consistently. The reported Cohen's kappa is about 0.48, which indicates moderate agreement and confirms that complaint boundaries are genuinely subjective."),
            ("Why is Cohen's kappa only moderate?",
             "Reviews can contain several complaints, implied complaints, and overlapping concepts such as value and service. Moderate agreement therefore identifies a real task limitation. The response is codebook refinement, adjudication, and multi-label annotation rather than hiding the disagreement."),
            ("What is the purpose of the natural audit set?",
             "The controlled test set supports matched model comparison under a stratified design. The natural audit set preserves a more realistic distribution and tests whether the conclusion survives outside that controlled balance."),
            ("Why is the audit set not used for model selection?",
             "Using it for threshold selection or training would turn it into another validation set and weaken the robustness claim. It is kept separate so it remains an independent check."),
            ("Does the natural audit set cover all languages and domains?",
             "No. The current audit set mainly contains English and Malay-related reviews from restaurant and hotel domains, and it lacks Chinese and attraction coverage. This limits broad audit generalisation and is reported explicitly."),
            ("How do the raw and processed dataset counts relate?",
             "The source-level warehouse contains 21,532 reviews: 16,327 from Google Play, 4,994 from Tripadvisor, and 211 from Google Reviews. After platform, date, language, and validity filtering, 21,141 rows enter the sentiment experiment and are split into 14,798 training, 3,171 validation, and 3,172 test rows."),
            ("How do 4,787, 2,886, 1,500, and 2,040 relate?",
             "Round 4 contains 4,787 verified complaint rows in the wider pool. The fixed trilingual complaint modelling subset has 2,886 rows: 1,577 train, 523 validation, 528 test, and 258 audit. Round 5 adjudicated 1,500 rows; 1,176 were safe to use, with 713 updating existing rows and 463 appended to training, so the training set increased from 1,577 to 2,040."),
            ("Why can you not add 4,787 and 1,500 as one total?",
             "They describe different annotation stages with overlap. Round 5 updates some existing Round 4 rows and adds some new training rows. Adding both headline counts would double-count records."),
            ("If the panel asks to see the data, what should you open?",
             "I would first show master_all_raw.csv as the 21,532-row consolidated source warehouse. I would then show dashboard_dataset.csv or dataset_master.csv for cleaned text, language groups, sentiment labels, and splits. For complaint modelling, I would show the Round 5 train, validation, test, and audit files with the complete multi-label set and seven binary label columns."),
            ("Did you keep the test set fixed while changing the training data?",
             "Yes. Round 5 expands and repairs the training evidence while the 523-row validation set, 528-row controlled test set, and 258-row natural audit set remain fixed. This is essential for a fair before-and-after comparison."),
            ("Did you run a 30, 50, 70, and 100 percent low-resource experiment?",
             "No. The current ablations do not reduce the amount of training data. If such an experiment is added, only the training subset should change; the validation, test, and audit sets must remain fixed for every condition."),
            ("How did you control data leakage?",
             "For the main Round 5 complaint claim, the split files are fixed, threshold selection uses validation data, and cross-split duplicate text checks are applied. For the sentiment benchmark, a final publication version should additionally rebuild the split using normalised-text groups because a later audit found some normalised overlaps. This does not change the main complaint-model claim, but it is an important benchmark refinement."),
            ("Why use Streamlit and SQLite?",
             "Streamlit supports rapid, reproducible demonstration of an NLP workflow, and SQLite provides a lightweight local database with no external server requirement. They are appropriate for a research prototype, although a production system would require stronger authentication, monitoring, and scalable storage."),
        ],
    ),
    (
        "Part F. Ablations, Negative Findings, and Fair Comparison",
        [
            ("Did you perform an ablation study?",
             "Yes. The cleanest ablation is the Round 5 comparison between XLM-R-ML and MY-TourXLM-R-ML. The data, sigmoid head, thresholds, seeds, splits, and evaluation are held constant; only the encoder changes from vanilla XLM-R to the tourism-adapted encoder."),
            ("What does the main ablation prove?",
             "It isolates the effect of task-adaptive tourism pretraining in the multi-label setting. Macro-F1 increases from 0.6032 to 0.6188, the 95 percent confidence interval excludes zero, and all five seeds favour the adapted encoder."),
            ("Did you ablate the amount of training data?",
             "No. The study does not claim a data-size ablation. The test and audit sets remain fixed, and the main ablation changes the encoder while holding the Round 5 data constant."),
            ("What happened with focal loss?",
             "Replacing weighted cross-entropy with focal loss did not improve the complaint baseline. Its result was lower, so the study keeps the simpler loss and reports focal loss as a negative finding."),
            ("What happened with the hard domain gate?",
             "Domain-Gated v1 fused the encoder representation with a supplied domain identifier, but it performed below the main XLM-R baseline. This suggests that explicit hard domain information did not add useful signal under the current design."),
            ("What happened with the soft domain gate?",
             "DAG-XLM-R v2-lite predicted a soft domain distribution from text and fused it through a gate. Its result was close to the baseline, but the confidence interval crossed zero, so it was not treated as a reliable improvement."),
            ("Why might explicit domain features fail?",
             "A domain-from-text sanity check showed that domain identity was already highly predictable from the review text. The multilingual encoder may therefore already contain most of the available domain signal, making an extra domain gate redundant."),
            ("Did you compare TAPT checkpoints?",
             "Yes. Intermediate checkpoints from the continued pretraining process were evaluated. The 30,000-step checkpoint was retained, while an intermediate checkpoint such as 25,000 steps showed instability. Because some checkpoint checks were single-seed diagnostics, they are supporting evidence rather than the main significance claim."),
            ("Is the hard-voting ensemble an ablation?",
             "No. It is an ensemble experiment because it combines predictions from several trained variants. It can show whether model diversity helps, but it does not isolate one component in the way a controlled ablation does."),
            ("Are the LLM zero-shot comparisons ablations?",
             "No. They are external baselines under a fixed prompt and gateway setting. They compare modelling approaches, but they do not remove one component from MY-TourXLM-R-ML."),
            ("Why report failed extensions?",
             "Negative findings show that the final design was selected through evidence rather than complexity. They also support the conclusion that label quality, task definition, and generalisation are more important bottlenecks than simply adding another gate or loss function."),
            ("Do you need another ablation before the P1 defence?",
             "No additional expensive experiment is required to explain the current P1 claim. The encoder ablation, loss and domain-gate negatives, checkpoint diagnostics, and fixed-split comparison are sufficient for P1. A later publication can add a formal data-size or component-by-component table if needed."),
        ],
    ),
    (
        "Part G. Slide 14: Results and Statistical Interpretation",
        [
            ("Why is mBERT the strongest sentiment model?",
             "The result is empirical rather than assumed. On this three-class sentiment split, plain mBERT reaches the highest test macro-F1 of 0.7668. XLM-R is still selected for complaint modelling because it is stronger and more suitable in that separate task."),
            ("Why is the neutral sentiment class difficult?",
             "Neutral reviews are fewer and often contain mixed or weak sentiment cues. Rating-derived neutral labels can also include factual comments or reviews with both praise and criticism, which makes the boundary less clear than positive versus negative."),
            ("Why not report only accuracy for sentiment?",
             "The sentiment classes are imbalanced, especially the neutral class. Accuracy can be dominated by the positive majority class, while macro-F1 gives equal importance to positive, negative, and neutral performance."),
            ("How is the 0.0156 gain calculated?",
             "It is the direct difference between 0.6188 for MY-TourXLM-R-ML and 0.6032 for XLM-R-ML on the same controlled test rows."),
            ("What does the confidence interval [0.0026, 0.0294] mean?",
             "It is the paired bootstrap interval for the macro-F1 difference. Because the whole interval is above zero, the controlled-test improvement is statistically supported at the stated 95 percent level."),
            ("What does five out of five seed wins mean?",
             "For each of the five matched random seeds, MY-TourXLM-R-ML obtains a higher controlled-test macro-F1 than XLM-R-ML. This supports training stability, although the confidence interval remains the formal uncertainty statement."),
            ("Why is the audit macro-F1 higher than the controlled test macro-F1?",
             "The splits have different natural class, language, domain, and difficulty distributions. A higher absolute score does not mean the audit is a better controlled experiment. The valid comparison is the paired difference between models within the same split."),
            ("Why is an audit difference of 0.0002 not significant?",
             "The difference is extremely small and the bootstrap interval includes both positive and negative values. Therefore the evidence is consistent with no reliable audit improvement."),
            ("Does the non-significant audit result invalidate the study?",
             "No. It limits the scope of the claim. The study demonstrates a controlled-test improvement and also shows that external or natural-distribution generalisation remains unresolved. Reporting both results is more rigorous than hiding the audit result."),
            ("Is a statistically significant gain also practically important?",
             "The gain is modest, so practical importance should not be overstated. Its value is that it is consistent across seeds and obtained under a harder multilingual multi-label task. User and external validation are still needed to establish operational value."),
            ("Can you compare Round 4 and Round 5 scores to prove the multi-label model is better?",
             "Not directly, because the task definition and training labels changed. The strongest causal comparison is within Round 5, where XLM-R-ML and MY-TourXLM-R-ML use the same data, head, thresholds, seeds, and splits."),
            ("Why call these preliminary feasibility results?",
             "They demonstrate that the research design can answer the P1 questions and that the proposed model is trainable. They are not presented as the final complete thesis or final publication validation."),
        ],
    ),
    (
        "Part H. Slides 15-16: Prototype, Contributions, Limits, and Ethics",
        [
            ("What does the prototype actually do?",
             "The Streamlit prototype accepts or retrieves review text, runs the sentiment and complaint pipeline, displays multiple complaint topics, stores results in SQLite, and provides structured management-oriented output for review inspection."),
            ("What software tests were completed for P1?",
             "Four focused checks were completed: model files are available, required database tables exist, prediction examples run, and the Streamlit application launches. These are prototype checks, not a claim of production-grade software certification."),
            ("Why are there only four tests?",
             "P1 tests the feasibility of the research prototype. The four checks cover the critical integration path. A production system would require broader unit, integration, security, performance, and user acceptance testing."),
            ("Did you conduct a user study in P1?",
             "No formal user study is part of the P1 claim. The prototype demonstrates technical feasibility. User evaluation is a later applied validation step and should not be implied by the four software checks."),
            ("How reproducible is the work?",
             "The project fixes data splits, model names, seeds, thresholds, training settings, prediction files, and bootstrap procedures. The prototype also records the model path and database schema. Third-party APIs and source-platform changes remain reproducibility risks and are reported as such."),
            ("What are the main thesis contributions?",
             "The main contributions are a multilingual Malaysian tourism review benchmark, a verified complaint-topic resource, the tourism-adapted MY-TourXLM-R encoder, a multi-label complaint formulation, statistically controlled evaluation, and an applied prototype."),
            ("What are the main limitations?",
             "The labels have subjective boundaries, Chinese and Malay-related samples are smaller than English, platform and domain distributions are uneven, the natural audit lacks some language-domain combinations, and the sentiment split still needs a normalised-text grouped rebuild for a publication-grade benchmark."),
            ("What would you do next?",
             "I would collect a new independent audit-like set, improve low-resource language and domain coverage, refine the other and location-access boundaries, rebuild the sentiment split by normalised text groups, and conduct a structured user study without tuning on the existing audit set."),
            ("Why not keep training until the audit score improves?",
             "Repeatedly selecting models using the same audit set would overfit the evaluation and turn the audit into a validation set. The correct next step is new independent data, not repeated tuning against the same audit."),
            ("What ethical issues apply to public review data?",
             "Public availability does not remove privacy responsibilities. The study should minimise personal identifiers, use review text only for the stated research purpose, document platform constraints, secure stored data, and avoid using predictions to make unsupported decisions about individuals."),
            ("How should you answer a question about AI-assisted writing?",
             "I should answer truthfully according to the university declaration requirements. I remain responsible for the data, experiments, citations, interpretation, and final wording, and I should disclose any required tool use rather than trying to defeat an AI detector."),
            ("Why are only selected references shown on the final slide?",
             "The slide contains the key sources needed to support the ten-minute argument. The full P1 report contains the complete APA reference list and the in-text citations."),
            ("If the demo fails during the defence, what should you do?",
             "I would use saved screenshots and fixed prediction examples, then explain the model path, input, output, and database flow. A live demo is supporting evidence; the research claim is based on saved predictions and statistical evaluation, not on internet or interface availability."),
            ("What is the one-sentence conclusion?",
             "The study shows that a tourism-adapted multilingual encoder can improve controlled multi-label complaint identification, but independent generalisation and difficult label boundaries remain the main problems to solve."),
        ],
    ),
    (
        "Part I. Examiner Stress Questions",
        [
            ("If you reduce training data, should you also reduce the test data?",
             "No. A low-resource experiment should reduce only the training subset. The validation, test, and audit sets must remain identical across 30, 50, 70, and 100 percent training conditions, otherwise the scores are not directly comparable."),
            ("How can you find the problem if the test set changes in every experiment?",
             "You cannot make a clean comparison if the evaluation set changes. The same held-out rows must be used for every model or data-size condition. This study keeps the main controlled test and audit sets fixed."),
            ("What if your labels are wrong?",
             "The study uses a codebook, independent annotation, adjudication, agreement measurement, and error analysis. These controls reduce label noise but do not eliminate it. The moderate kappa is reported as evidence that some boundaries remain subjective."),
            ("How do you know the model is not only memorising platform or domain cues?",
             "The fixed controlled and audit splits test more than training fit, and domain-specific ablations did not provide stable gains. However, platform and domain confounding remains a limitation, so a new cross-platform external set is needed for a stronger answer."),
            ("Why not split the 'other' label into several classes now?",
             "A finer taxonomy may improve interpretability but would require enough examples and a new annotation study. Splitting it without adequate data would create sparse labels and may reduce agreement. It is therefore a justified next study rather than an untested claim in P1."),
            ("Why not use LoRA, pruning, quantisation, or knowledge distillation?",
             "Those methods solve parameter-efficient training or deployment efficiency. The main bottlenecks identified here are task definition, label quality, and external generalisation. Adding compression methods would change the research question and is not necessary to answer the current P1 objectives."),
            ("What result would make you reject your own hypothesis?",
             "If the paired confidence interval included zero or the adapted model lost across seeds, I would not claim an improvement. This is exactly why the audit result is reported as non-significant even though its absolute score is slightly higher."),
            ("What is the difference between a baseline, an ablation, and an extension?",
             "A baseline is a reference model such as TF-IDF, mBERT, XLM-R, or XLM-R-ML. An ablation isolates one component under matched conditions, such as vanilla versus tourism-adapted encoder. An extension adds a different mechanism, such as a domain gate, focal loss, or an ensemble."),
            ("What is the single most defensible claim in the whole presentation?",
             "Under the fixed Round 5 multi-label data, splits, head, thresholds, and five-seed protocol, MY-TourXLM-R-ML improves controlled-test macro-F1 over XLM-R-ML by 0.0156, with a paired bootstrap 95 percent confidence interval of [0.0026, 0.0294]."),
            ("What is the claim you must not make?",
             "I must not claim that the model significantly improves the natural audit split or that it is a new Transformer architecture. I must also not claim universal Malaysian representativeness from the collected platform sample."),
        ],
    ),
]


CLAIMS_TO_AVOID = [
    "Do not call MY-TourXLM-R a new Transformer architecture.",
    "Do not claim a significant natural audit improvement for the P1 Round 5 result.",
    "Do not add Round 4 and Round 5 headline counts as one unique dataset total.",
    "Do not say that the three source platforms are equally represented.",
    "Do not compare 0.6188 macro-F1 directly with accuracy from an unrelated binary task.",
    "Do not say that the audit set covers Chinese reviews or the attraction domain.",
    "Do not say that thresholds were tuned on the test or audit set.",
    "Do not describe LLM baselines or ensembles as clean ablations.",
    "Do not claim a worldwide first; say that no equivalent resource was identified in the reviewed literature.",
    "Do not present the four prototype checks as production-grade software validation.",
    "Do not say that a 30/50/70/100 training-size experiment was completed.",
    "Do not hide the need for a normalised-text grouped sentiment split before publication.",
]


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def configure_document(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.08

    for name, size, color in [
        ("Title", 22, "0A2540"),
        ("Heading 1", 15, "0A2540"),
        ("Heading 2", 12, "007F78"),
    ]:
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")

    if "QA Question" not in [s.name for s in doc.styles]:
        q_style = doc.styles.add_style("QA Question", WD_STYLE_TYPE.PARAGRAPH)
        q_style.font.name = "Arial"
        q_style.font.size = Pt(10.5)
        q_style.font.bold = True
        q_style.font.color.rgb = RGBColor.from_string("0A2540")
        q_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        q_style.paragraph_format.space_before = Pt(6)
        q_style.paragraph_format.space_after = Pt(2)
        q_style.paragraph_format.keep_with_next = True

    if "QA Answer" not in [s.name for s in doc.styles]:
        a_style = doc.styles.add_style("QA Answer", WD_STYLE_TYPE.PARAGRAPH)
        a_style.font.name = "Times New Roman"
        a_style.font.size = Pt(10.5)
        a_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        a_style.paragraph_format.left_indent = Inches(0.18)
        a_style.paragraph_format.space_after = Pt(5)
        a_style.paragraph_format.line_spacing = 1.08
        a_style.paragraph_format.keep_together = True


def add_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("P1 Defence Q&A Bank | Yang Jiong | 24212432")
    run.font.name = "Arial"
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(90, 105, 120)


def build_docx(path):
    doc = Document()
    configure_document(doc)
    add_footer(doc.sections[0])

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("P1 Defence Complete Question and Answer Bank")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(
        "Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews"
    )
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 127, 120)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run("Yang Jiong | 24212432 | Master of Artificial Intelligence\n")
    meta.add_run("Mapped to the final 16-slide P1 presentation | Updated 24 June 2026")

    note = doc.add_table(rows=1, cols=1)
    note.style = "Table Grid"
    set_cell_shading(note.cell(0, 0), "E8F3F8")
    p = note.cell(0, 0).paragraphs[0]
    p.add_run("How to use this bank: ").bold = True
    p.add_run(
        "Memorise Part A first. For the remaining questions, learn the logic rather than every word. "
        "Most answers are designed for 20 to 40 seconds. Stop after the direct answer unless the panel asks for detail."
    )

    doc.add_paragraph()
    summary = doc.add_table(rows=1, cols=3)
    summary.style = "Table Grid"
    headers = ["Defence layer", "What the panel is testing", "Your response rule"]
    for i, h in enumerate(headers):
        cell = summary.cell(0, i)
        cell.text = h
        set_cell_shading(cell, "0A2540")
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.bold = True
    rows = [
        ("Design", "Why each method was selected", "Link the design to one problem or RQ."),
        ("Evidence", "Whether the claim is supported", "Give the metric, comparison, and confidence interval."),
        ("Boundary", "Whether you understand limitations", "State what the result does not prove."),
    ]
    for row_data in rows:
        row = summary.add_row()
        for i, value in enumerate(row_data):
            row.cells[i].text = value
    set_repeat_table_header(summary.rows[0])

    question_number = 1
    for section_title, qas in SECTIONS:
        doc.add_heading(section_title, level=1)
        for question, answer in qas:
            p_q = doc.add_paragraph(style="QA Question")
            p_q.add_run(f"Q{question_number}. {question}")
            p_a = doc.add_paragraph(style="QA Answer")
            lead = p_a.add_run("Recommended answer: ")
            lead.bold = True
            lead.font.color.rgb = RGBColor(0, 127, 120)
            p_a.add_run(answer)
            question_number += 1

    doc.add_heading("Claims and Answers to Avoid", level=1)
    for item in CLAIMS_TO_AVOID:
        p = doc.add_paragraph(style="QA Answer")
        p.style = doc.styles["QA Answer"]
        p.add_run("Avoid: ").bold = True
        p.add_run(item)

    doc.add_heading("Final 30-Second Defence Summary", level=1)
    p = doc.add_paragraph(style="QA Answer")
    p.add_run(
        "This study defines a harder and more useful problem than general sentiment classification. "
        "It builds a multilingual Malaysian tourism benchmark, adapts XLM-R to tourism language, and models several complaint topics in one review. "
        "Under a fixed Round 5 comparison, MY-TourXLM-R-ML improves controlled-test macro-F1 from 0.6032 to 0.6188, with a 95 percent confidence interval of [0.0026, 0.0294] and five out of five seed wins. "
        "The natural audit gain is not significant, so external generalisation remains the main limitation and next research target."
    )

    doc.core_properties.title = "P1 Defence Complete Question and Answer Bank"
    doc.core_properties.subject = "P1 oral defence preparation"
    doc.core_properties.author = "Yang Jiong"
    doc.save(path)
    return question_number - 1


def build_markdown(path):
    lines = [
        "# P1 Defence Complete Question and Answer Bank",
        "",
        "**Candidate:** Yang Jiong | 24212432 | Master of Artificial Intelligence",
        "",
        "**Use:** Memorise Part A first. Most answers are designed for 20 to 40 seconds.",
        "",
    ]
    number = 1
    for section_title, qas in SECTIONS:
        lines.extend([f"## {section_title}", ""])
        for question, answer in qas:
            lines.extend([f"**Q{number}. {question}**", "", f"Recommended answer: {answer}", ""])
            number += 1
    lines.extend(["## Claims and Answers to Avoid", ""])
    for item in CLAIMS_TO_AVOID:
        lines.append(f"- {item}")
    lines.extend([
        "",
        "## Final 30-Second Defence Summary",
        "",
        "This study defines a harder and more useful problem than general sentiment classification. It builds a multilingual Malaysian tourism benchmark, adapts XLM-R to tourism language, and models several complaint topics in one review. Under a fixed Round 5 comparison, MY-TourXLM-R-ML improves controlled-test macro-F1 from 0.6032 to 0.6188, with a 95 percent confidence interval of [0.0026, 0.0294] and five out of five seed wins. The natural audit gain is not significant, so external generalisation remains the main limitation and next research target.",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docx_path = OUT_DIR / f"{BASE_NAME}.docx"
    md_path = OUT_DIR / f"{BASE_NAME}.md"
    count = build_docx(docx_path)
    build_markdown(md_path)
    print(f"Created: {docx_path}")
    print(f"Created: {md_path}")
    print(f"Questions: {count}")


if __name__ == "__main__":
    main()
