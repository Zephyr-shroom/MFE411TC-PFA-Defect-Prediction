from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_TEMPLATE = WORKSPACE_ROOT / "MFE411TC_Coursework_ReportFormat.docx"
DELIVERABLES = PROJECT_ROOT / "deliverables"
FIGURES = PROJECT_ROOT / "artifacts" / "figures"
SUMMARY_DIR = PROJECT_ROOT / "artifacts" / "summary"
FINAL_DOCX = DELIVERABLES / "PFA_Foreign_Material_Defect_Report.docx"


TITLE = (
    "Explainable Machine Learning for\n"
    "PFA Foreign-Material Defect Prediction\n"
    "under Grouped and Ordered Validation"
)

ABSTRACT = (
    "Foreign-material defects in polarizer attachment reduce yield and "
    "increase inspection workload in display manufacturing. This study "
    "converts a confidential 2,798-record process dataset into a leakage-aware "
    "binary prediction problem and evaluates both predictive accuracy and the "
    "stability of factor associations. After removing one constant field and "
    "three identical fields, 19 variables were retained. Grouped "
    "cross-validation kept identical process signatures together, while an "
    "ordered-stage backtest examined performance across the observed "
    "grinding-disc lifetime. A class-weighted all-feature logistic model "
    "achieved 0.921 grouped cross-validated PR-AUC and 0.911 PR-AUC on an "
    "independent grouped holdout, with 0.907 precision and 0.913 recall at a "
    "development-selected threshold of 0.45. TFT-B and CF2-B grinding-disc "
    "usage were consistently influential, but strong model performance did not "
    "remain stable across every ordered operating stage. The results support "
    "maintenance-oriented screening while showing why random validation alone "
    "is insufficient for deployment claims."
)

KEYWORDS = (
    "Keywords—manufacturing analytics, defect prediction, explainable machine "
    "learning, grouped validation, predictive maintenance"
)

INTRODUCTION = [
    (
        "Foreign-material defects create a difficult quality-control problem "
        "because the observed defect location is separated from the physical "
        "mechanisms that introduce particles. In polarizer attachment, grinding "
        "and cleaning operations condition the panel surface before lamination. "
        "Grinding-disc wear, pressure settings and blade or nozzle conditions may "
        "change the probability of contamination, yet operational decisions must "
        "be made with limited and unevenly distributed production records [1]."
    ),
    (
        "The supplied scenario includes an earlier full-factor investigation in "
        "which disc-usage counts were associated with foreign-material outcomes. "
        "That analysis provides valuable engineering context, but its aggregate "
        "sample count and production defect ratios cannot be treated as "
        "interchangeable with the record-level target supplied for this project. "
        "The present study therefore replicates the analytical question rather "
        "than the reported numerical result: can routine process variables "
        "predict record-level defect status, and which associations remain "
        "credible after leakage and operating-stage shifts are considered?"
    ),
    (
        "The contribution is empirical and methodological. First, the data are "
        "audited for redundant columns, duplicate records and non-representative "
        "ordering. Second, a controlled model ladder separates single-factor, "
        "interpretable and nonlinear predictive performance. Third, grouped "
        "validation and ordered backtesting assess different forms of "
        "generalisation. Finally, model explanations are translated into a "
        "cautious monitoring proposal rather than a causal claim."
    ),
    (
        "The industrial value of this framing is practical. A quality engineer "
        "does not need another dashboard that merely restates the defect rate; "
        "the engineer needs a defensible ordering of records for review and a "
        "small set of process signals that can be checked before the next "
        "maintenance decision. The study therefore treats prediction and "
        "explanation as linked deliverables while preserving human ownership of "
        "the final process action."
    ),
]

PROBLEM = [
    (
        "The target Y is binary, with Y=1 denoting a record classified as "
        "containing a PFA foreign-material defect and Y=0 denoting a non-defect "
        "record. The intended user is a process or quality engineer selecting "
        "which production signals deserve investigation or maintenance action. "
        "The decision is therefore not an autonomous accept/reject decision. It "
        "is a risk-screening problem that should prioritise suspicious operating "
        "conditions and support confirmatory inspection."
    ),
    (
        "Four objectives follow from this framing. The first is to construct a "
        "reproducible audit of data quality and target definition. The second is "
        "to compare a simple baseline, a one-variable model, an interpretable "
        "multivariable model, a decision tree and a random forest. The third is "
        "to test whether model conclusions survive grouped validation and shifts "
        "across the ordered process progression. The fourth is to identify "
        "stable factor associations and convert them into feasible engineering "
        "recommendations."
    ),
    (
        "Success is defined by discrimination and operational usefulness rather "
        "than accuracy alone. Because approximately one quarter of records are "
        "positive, a majority classifier already obtains high accuracy while "
        "identifying no defects. Precision-recall area under the curve (PR-AUC) "
        "is therefore the primary threshold-free metric, supported by ROC-AUC, "
        "precision, recall, F1 and probability calibration."
    ),
    (
        "The available data do not identify the financial cost of a false "
        "positive or false negative. A recall-oriented threshold is therefore a "
        "provisional engineering choice rather than a proven cost optimum. It "
        "allows the consequences of missed defects to be discussed explicitly "
        "while avoiding the stronger claim that every positive prediction should "
        "stop production."
    ),
    (
        "The problem is supervised because the supplied target is labelled, but "
        "the intended deployment setting is closer to anomaly prioritisation. "
        "Consequently, the evaluation asks whether known defect records can be "
        "ranked above non-defect records without assuming that every future "
        "defect mechanism is represented in the current sample."
    ),
]

DATASET = [
    (
        "The scenario CSV contains 2,798 records and 24 columns. The original "
        "23 candidate inputs cover TFT and CF2 grinding pressure, speed, "
        "compression or press-in settings, compensation values, multiple air-"
        "knife pressures, post-grinding vacuum and four grinding-disc usage "
        "counts. No cells are missing. The target contains 2,051 negative and "
        "747 positive records, giving a sample positive rate of 26.70%. Fig. 1 "
        "shows this class balance."
    ),
    (
        "The audit identified TFT grinding times as constant and found three "
        "pairs of identical columns. One member of each pair was removed, leaving "
        "19 non-redundant predictors. There are 242 complete duplicate rows and "
        "234 duplicate feature-signature groups. These are not necessarily "
        "export errors because they may represent repeated process conditions. "
        "They are nevertheless retained as the same validation group so that an "
        "identical record cannot appear in both training and test data [2]."
    ),
    (
        "The data are not randomly ordered. CF2-B grinding-disc usage has a "
        "Pearson correlation of 0.969 with row position and a Spearman "
        "correlation of 1.000. The positive rate rises from 1.4% in the first "
        "usage decile to 84.6% in the tenth. At 50,000 uses, the observed rates "
        "are 3.55% below and 46.61% at or above the threshold. This structure "
        "supports lifetime-related screening but also means that random records "
        "are not an adequate proxy for future operating stages. Fig. 2 shows "
        "the resulting shift in positive rate across the supplied record order."
    ),
    (
        "Outliers were retained because high pressure or long disc usage can be "
        "valid production conditions rather than measurement errors. The sample "
        "positive rate is not an estimate of the enterprise production defect "
        "rate, which is based on a different denominator and reporting period. "
        "The data contain no direct personal identifiers. They remain "
        "confidential, are excluded from the public repository, and are used "
        "only for the authorized coursework analysis."
    ),
    (
        "Representativeness is also limited by discretisation. Several settings "
        "have only two to twelve observed values, and some regimes are represented "
        "by far more records than others. This can make tree models learn narrow "
        "setting combinations and can make coefficient signs sensitive to "
        "collinearity. The analysis therefore reports both grouped resampling and "
        "ordered extrapolation instead of assuming that one validation estimate "
        "describes every operating regime."
    ),
]

METHOD = [
    (
        "The analysis used a grouped 20% holdout for final evaluation. The "
        "remaining 2,238 records were used for model development with five-fold "
        "grouped cross-validation. Group identifiers were created from the full "
        "feature vector. A second random stratified cross-validation was run "
        "only as a diagnostic comparison; it was not used for deployment "
        "claims. Scaling and model fitting occurred inside each training fold."
    ),
    (
        "Six analyses form the model ladder. A prior-probability DummyClassifier "
        "establishes the no-skill result. A logistic regression using only CF2-B "
        "usage measures the explanatory value of the dominant lifetime variable. "
        "An all-feature logistic regression tests additive multivariable effects. "
        "A depth-limited decision tree provides explicit rules, and a random "
        "forest captures nonlinear interactions [3]. A final random forest excludes "
        "all four grinding counts, isolating the incremental information in "
        "grinding history. Logistic models use balanced class weights; tree "
        "models use balanced class weights or balanced subsampling."
    ),
    (
        "Ordered validation divided the record sequence into five blocks and "
        "trained successively on earlier blocks to test the next block. The CSV "
        "has no timestamp, so this is a process-progression stress test rather "
        "than proof of temporal causality. The third block is particularly "
        "demanding because the preceding training rate is low while the test "
        "rate rises sharply."
    ),
    (
        "The primary metric is average precision, reported as PR-AUC. ROC-AUC, "
        "precision, recall, F1 and Brier score supplement it. A decision "
        "threshold was selected by maximising F2 on grouped out-of-fold "
        "development predictions, reflecting a higher provisional cost for "
        "missed defects. The selected threshold was then applied once to the "
        "independent holdout. Permutation importance and TreeSHAP were used for "
        "explanation [4]. Python and scikit-learn provided the modelling "
        "environment [5], and fixed random seeds, saved splits and the full "
        "pipeline were retained for reproducibility."
    ),
    (
        "The comparison intentionally omits oversampling and deep learning. "
        "Balanced class weights already permit the linear and tree models to "
        "recognise the minority class, while synthetic minority samples could "
        "distort repeated or discretised process conditions. Deep networks would "
        "add tuning and explainability costs without addressing the central "
        "question of deployment validity. A compact model ladder improves both "
        "fair comparison and auditability."
    ),
]

RESULTS = [
    (
        "Table I summarises grouped cross-validation and holdout performance. "
        "The majority baseline receives PR-AUC equal to target prevalence "
        "(0.267) and no positive recall. CF2-B usage alone raises grouped "
        "PR-AUC to 0.641, confirming that lifetime is informative. The "
        "all-feature logistic model reaches 0.921, showing that additional "
        "process variables provide substantial information beyond disc age. "
        "Fig. 3 gives the corresponding grouped PR-AUC comparison across the "
        "model ladder."
    ),
    (
        "Random and grouped cross-validation produce closely similar results for "
        "the main models. For the selected logistic model, PR-AUC changes from "
        "0.927 to 0.921. Exact duplicate rows therefore do not explain the high "
        "performance, although grouping remains necessary for a defensible "
        "protocol. The decision tree reaches 0.964 grouped PR-AUC, while the "
        "random forest reaches 0.999. Such near-perfect within-range separation "
        "suggests strongly structured setting combinations rather than evidence "
        "that the model will remain equally accurate under future process "
        "changes."
    ),
    (
        "On the grouped holdout, the all-feature logistic model attains 0.911 "
        "PR-AUC, 0.953 ROC-AUC and 0.910 F1. At the development-selected "
        "threshold of 0.45, precision is 0.907 and recall is 0.913. The Brier "
        "score is 0.052. The corresponding confusion matrix contains 137 true "
        "positives, 13 false negatives, 14 false positives and 396 true "
        "negatives. The holdout was not used to select the model or threshold. "
        "Fig. 4 presents these error counts directly."
    ),
    (
        "The random forest achieves 1.000 holdout PR-AUC, but its grouped-CV "
        "score is treated as a warning as well as a strength. Six hundred trees "
        "are not required to support a process decision when a "
        "19-variable additive model reaches 0.911 holdout PR-AUC and offers more "
        "transparent coefficients. Model selection therefore required candidates "
        "to remain within 0.10 PR-AUC of the best grouped result and then "
        "maximised the median ordered-backtest PR-AUC. This selects the "
        "all-feature logistic model. Fig. 5 reports the standardised "
        "coefficients that support its interpretation."
    ),
    (
        "The ordered backtest reveals the principal risk. On the third block, "
        "the logistic model reaches only 0.102 PR-AUC after training on 3.84% "
        "positives and testing on 14.97%. Performance rises to 0.991 on the "
        "fourth block and 0.909 on the fifth. The random forest shows a similar "
        "pattern, increasing from 0.204 to 0.981 and then falling to 0.817. A "
        "model validated only through random or grouped resampling would not "
        "expose this transition-period weakness. Fig. 6 illustrates the "
        "stage-dependent change in PR-AUC."
    ),
    (
        "Permutation on the holdout ranks TFT-B usage first, with a 0.509 "
        "decrease in PR-AUC when its values are shuffled. CF2-B usage is second "
        "at 0.339, followed by Down Feeding knife pressure (0.250), CF2 grinding "
        "length compensation (0.182) and Downwind knife pressure (0.171). "
        "TreeSHAP also places TFT-B and CF2-B at the top. Removing the four "
        "grinding variables reduces random-forest grouped PR-AUC from 0.999 to "
        "0.889, confirming that other settings still carry signal and that age "
        "is not a complete explanation. Fig. 7 cross-checks the leading "
        "associations with TreeSHAP."
    ),
    (
        "The one-variable baseline clarifies the practical meaning of the "
        "multivariable result. Although CF2-B usage is strongly associated with "
        "the ordered target, its 0.641 grouped PR-AUC is well below the 0.921 "
        "obtained from all features. Conversely, the random forest without any "
        "grinding count still reaches 0.889, which means that pressure and "
        "compensation settings contain useful information independent of the "
        "four age fields. These results argue against both the claim that age "
        "alone determines defects and the claim that age can be ignored."
    ),
    (
        "Reproducibility controls include fixed seeds, saved group assignments, "
        "the exact feature list, fitted preprocessing and a separate holdout. "
        "The code removes constant and duplicate columns before fitting and "
        "never uses holdout confusion-matrix results to change the model. These "
        "controls matter because the very high nonlinear scores could otherwise "
        "be interpreted as evidence of a generally superior algorithm, when the "
        "actual evidence supports strong separability only within the observed "
        "setting space."
    ),
]

DISCUSSION = [
    (
        "The evidence supports a two-level process-monitoring concept. First, "
        "grinding-disc usage should trigger earlier review because TFT-B and "
        "CF2-B counts are consistently associated with defect probability. "
        "Second, the remaining pressure and compensation variables should be "
        "used to prioritise which high-usage events require closer inspection. "
        "A single replacement threshold is easier to operate but discards useful "
        "process context. The model should initially run in advisory mode, with "
        "alarms confirmed by engineers and logged against later inspection "
        "outcomes."
    ),
    (
        "Several limitations constrain interpretation. The CSV has no explicit "
        "timestamp, batch identifier or engineering target definition, so "
        "ordered blocks cannot be equated with future time. The record-level "
        "positive rate also cannot be compared directly with the enterprise "
        "production ratio. The variables are discretised and highly correlated, "
        "which can make individual logistic coefficients unstable even when "
        "predictive ranking is strong. Importance denotes model association, not "
        "a causal effect [4]."
    ),
    (
        "The near-perfect random-forest result may reflect near-deterministic "
        "combinations of discretised settings or regime-specific structure. It "
        "should not be used to claim that defect formation is solved. The "
        "ordered-stage drop shows why prospective tests across maintenance "
        "cycles are required. A deployment study should freeze the data schema, "
        "monitor prevalence and calibration, and retrain only within an approved "
        "governance process [1]."
    ),
    (
        "Responsible use requires data minimisation, access control and removal "
        "of confidential records from the public code repository. The repository "
        "contains code, configuration and aggregated outputs, while the source "
        "CSV remains local. Predictions should not be used for individual "
        "disciplinary decisions. Model uncertainty and disagreement between "
        "logistic and nonlinear explanations should be visible to operators."
    ),
    (
        "A staged implementation would first score records without changing "
        "control limits, then compare alarms with subsequent inspection outcomes "
        "over several maintenance cycles. Only after false alarms, missed "
        "defects and operating coverage have been quantified should warning "
        "thresholds be connected to maintenance procedures. This design keeps "
        "the model reversible and makes its business value testable."
    ),
    (
        "Ethically, the model should support rather than replace expert review. "
        "Operators need to know which variables produced an alert, whether those "
        "variables are reliable, and when the model is operating outside its "
        "evidence base. Audit logs should record model version, input range, "
        "alarm threshold and human action without exposing unnecessary "
        "commercially sensitive detail."
    ),
]

CONCLUSION = [
    (
        "This study shows that PFA foreign-material defect status can be "
        "predicted strongly from routine grinding-process variables after "
        "redundant information is removed. The selected logistic model achieved "
        "0.911 grouped-holdout PR-AUC and balanced precision and recall near "
        "0.91. Disc-usage variables, especially TFT-B and CF2-B, were the most "
        "consistent associations, while pressure and compensation settings added "
        "substantial predictive information."
    ),
    (
        "The more important finding is methodological: strong within-range "
        "performance does not guarantee stability across grinding-lifetime "
        "stages. The recommended next step is a controlled advisory pilot that "
        "records alarm, inspection and maintenance outcomes, uses periodic "
        "ordered validation, and updates disc-maintenance rules only after "
        "prospective confirmation."
    ),
    (
        "Future work should obtain time-stamped events and confirmed root causes, "
        "then evaluate calibration and alert delay prospectively."
    ),
]

AI_DECLARATION = (
    "I used OpenAI ChatGPT and Codex to assist with project planning, code "
    "drafting and debugging, result organisation, and language editing. I "
    "executed and verified the code, regenerated the reported figures and "
    "metrics from that code, and reviewed the methods, interpretations and "
    "references. No data, experimental values, results or citations were "
    "fabricated."
)

REFERENCES = [
    [
        ("R. Hill and S. Berry, ", False),
        (
            "Guide to Industrial Analytics: Solving Data Science Problems for "
            "Manufacturing and the Internet of Things",
            True,
        ),
        (
            ". Cham, Switzerland: Springer, 2021, "
            "doi: 10.1007/978-3-030-79104-9.",
            False,
        ),
    ],
    [
        (
            "S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, “Leakage in "
            "data mining: Formulation, detection, and avoidance,” ",
            False,
        ),
        ("ACM Trans. Knowl. Discov. Data", True),
        (
            ", vol. 6, no. 4, pp. 1–21, Dec. 2012, "
            "doi: 10.1145/2382577.2382579.",
            False,
        ),
    ],
    [
        ("L. Breiman, “Random forests,” ", False),
        ("Mach. Learn.", True),
        (
            ", vol. 45, no. 1, pp. 5–32, Oct. 2001, "
            "doi: 10.1023/A:1010933404324.",
            False,
        ),
    ],
    [
        (
            "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting "
            "model predictions,” in ",
            False,
        ),
        ("Proc. Adv. Neural Inf. Process. Syst.", True),
        (
            ", vol. 30, Red Hook, NY, USA: Curran Associates, 2017, "
            "pp. 4765–4774.",
            False,
        ),
    ],
    [
        (
            "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” ",
            False,
        ),
        ("J. Mach. Learn. Res.", True),
        (", vol. 12, pp. 2825–2830, 2011.", False),
    ],
]

MODEL_ORDER = [
    "dummy_prior",
    "logit_cf2b",
    "logit_all",
    "decision_tree",
    "random_forest",
    "random_forest_no_grinding",
]

MODEL_LABELS = {
    "dummy_prior": "Majority",
    "logit_cf2b": "CF2-B LR",
    "logit_all": "Full LR",
    "decision_tree": "Tree",
    "random_forest": "RF",
    "random_forest_no_grinding": "RF w/o age",
}


def set_text_keep_format(paragraph, text: str) -> None:
    """Replace text while retaining the template's first-run formatting."""

    if paragraph.runs:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run._element.getparent().remove(run._element)
    else:
        paragraph.add_run(text)


def set_paragraph_font(paragraph, name: str, size: float | None = None) -> None:
    for run in paragraph.runs:
        run.font.name = name
        if size is not None:
            run.font.size = Pt(size)


def remove_paragraph(paragraph) -> None:
    """Remove a template placeholder paragraph from the document body."""

    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def set_front_matter_style(paragraph, style_name: str) -> None:
    paragraph.style = style_name
    paragraph.paragraph_format.keep_with_next = False


def add_body(document: Document, text: str):
    paragraph = document.add_paragraph(text, style="IEEE Paragraph")
    set_paragraph_font(paragraph, "Times New Roman")
    return paragraph


def add_heading(document: Document, text: str):
    paragraph = document.add_paragraph(text, style="IEEE Heading 1")
    paragraph.paragraph_format.keep_with_next = True
    set_paragraph_font(paragraph, "Times New Roman")
    return paragraph


def add_unnumbered_heading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text, style="IEEE Heading 1")
    paragraph.paragraph_format.keep_with_next = True
    set_paragraph_font(paragraph, "Times New Roman")
    p_pr = paragraph._p.get_or_add_pPr()
    for existing in p_pr.findall(qn("w:numPr")):
        p_pr.remove(existing)
    num_pr = OxmlElement("w:numPr")
    num_id = OxmlElement("w:numId")
    num_id.set(qn("w:val"), "0")
    num_pr.append(num_id)
    p_pr.append(num_pr)


def add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text, style="IEEE Figure Caption Multi-Lines")
    set_paragraph_font(paragraph, "Times New Roman")


def add_figure(document: Document, path: Path, width: float, caption: str) -> None:
    paragraph = document.add_paragraph(style="IEEE Figure")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    add_caption(document, caption)


def set_cell_text(
    cell,
    text: str,
    bold: bool = False,
    size: float = 8.0,
    font_name: str = "Times New Roman",
) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = font_name
    run.font.size = Pt(size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def load_model_rows() -> list[tuple[str, str, str, str, str]]:
    """Read executed model results instead of hardcoding table values."""

    metrics = pd.read_csv(SUMMARY_DIR / "model_metrics_summary.csv")
    grouped = metrics[metrics["validation"].eq("grouped_cv")].set_index("model")
    holdout = metrics[metrics["validation"].eq("grouped_holdout")].set_index("model")
    rows = []
    for model in MODEL_ORDER:
        rows.append(
            (
                MODEL_LABELS[model],
                f"{grouped.loc[model, 'pr_auc_mean']:.3f}",
                f"{grouped.loc[model, 'roc_auc_mean']:.3f}",
                f"{grouped.loc[model, 'f1_mean']:.3f}",
                f"{holdout.loc[model, 'pr_auc_mean']:.3f}",
            )
        )
    return rows


def add_model_table(document: Document) -> None:
    caption = document.add_paragraph(style="IEEE Table Caption")
    caption.paragraph_format.keep_with_next = True
    caption.add_run("TABLE I\nMODEL DISCRIMINATION AND HOLDOUT PERFORMANCE")
    caption.add_run(
        "\n(LR = logistic regression; RF = random forest; age = four grinding-count variables)"
    )
    table = document.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.autofit = True
    headers = [
        "Model",
        "Grouped\nPR-AUC",
        "Grouped\nROC-AUC",
        "Grouped\nF1",
        "Holdout\nPR-AUC",
    ]
    for cell, text in zip(table.rows[0].cells, headers):
        set_cell_text(cell, text, bold=True)
    for row_data in load_model_rows():
        cells = table.add_row().cells
        for index, (cell, value) in enumerate(zip(cells, row_data)):
            set_cell_text(cell, value, bold=index == 0)
    for row in table.rows:
        for cell in row.cells:
            cell.width = Inches(0.65)


def remove_body_after(keyword_paragraph) -> None:
    body = keyword_paragraph._p.getparent()
    remove = False
    for child in list(body.iterchildren()):
        if child is keyword_paragraph._p:
            remove = True
            continue
        if remove and child.tag != qn("w:sectPr"):
            body.remove(child)


def word_count(texts: list[str]) -> int:
    words = []
    for text in texts:
        words.extend(re.findall(r"[A-Za-z][A-Za-z0-9’'-]*", text))
    return len(words)


def compact_cover_section_break(document: Document) -> None:
    """Remove a spare blank line before the first report section break."""
    children = list(document.element.body.iterchildren())
    for index, child in enumerate(children):
        if (
            child.tag == qn("w:p")
            and child.pPr is not None
            and child.pPr.sectPr is not None
        ):
            if index > 0 and children[index - 1].tag == qn("w:p"):
                previous = children[index - 1]
                if not "".join(previous.itertext()).strip():
                    document.element.body.remove(previous)
            spacing = child.pPr.find(qn("w:spacing"))
            if spacing is None:
                spacing = OxmlElement("w:spacing")
                child.pPr.append(spacing)
            spacing.set(qn("w:before"), "0")
            spacing.set(qn("w:after"), "0")
            spacing.set(qn("w:line"), "20")
            spacing.set(qn("w:lineRule"), "exact")
            for run in child.findall(qn("w:r")):
                properties = run.find(qn("w:rPr"))
                if properties is None:
                    properties = OxmlElement("w:rPr")
                    run.insert(0, properties)
                for old_size in properties.findall(qn("w:sz")):
                    properties.remove(old_size)
                size = OxmlElement("w:sz")
                size.set(qn("w:val"), "2")
                properties.append(size)
            return

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the MFE411TC coursework report from the course template."
    )
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=FINAL_DOCX)
    parser.add_argument("--student-name", default="[Student Name]")
    parser.add_argument("--student-id", default="[Student ID]")
    parser.add_argument(
        "--school",
        default="School of Intelligent Manufacturing Ecosystem",
    )
    parser.add_argument("--student-email", default="[Student Email]")
    parser.add_argument(
        "--github-url",
        default="https://github.com/Zephyr-shroom/MFE411TC-PFA-Defect-Prediction",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    template_path = args.template
    final_docx = args.output
    final_docx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_path, final_docx)
    document = Document(final_docx)
    document.styles["Normal"].font.name = "Times New Roman"
    document.styles["Normal"].font.size = Pt(12)
    document.styles["IEEE Paragraph"].font.name = "Times New Roman"
    document.styles["IEEE Heading 1"].font.name = "Times New Roman"
    document.styles["IEEE Reference Item"].font.name = "Times New Roman"
    document.styles["IEEE Reference Item"].font.size = Pt(8)
    document.styles["IEEE Table Caption"].font.name = "Times New Roman"
    document.styles["IEEE Table Caption"].font.size = Pt(8)
    document.styles["IEEE Figure Caption Multi-Lines"].font.name = "Times New Roman"
    document.styles["IEEE Figure Caption Multi-Lines"].font.size = Pt(8)

    # Identity placeholders remain explicit until the student supplies details.
    student_name = args.student_name
    student_id = args.student_id
    school = args.school
    student_email = args.student_email
    github_url = args.github_url

    student_table = document.tables[1]
    set_cell_text(student_table.rows[1].cells[0], student_name, bold=False, size=10, font_name="Georgia")
    set_cell_text(student_table.rows[1].cells[1], student_id, bold=False, size=10, font_name="Georgia")
    set_cell_text(student_table.rows[3].cells[0], school, bold=False, size=10, font_name="Georgia")
    set_cell_text(student_table.rows[3].cells[1], student_email, bold=False, size=10, font_name="Georgia")
    compact_cover_section_break(document)

    template_title = document.paragraphs[41]
    template_abstract = document.paragraphs[47]
    template_keywords = document.paragraphs[49]
    title = document.paragraphs[42]
    author = document.paragraphs[43]
    affiliation = document.paragraphs[44]
    email = document.paragraphs[45]
    abstract = document.paragraphs[48]
    keywords = document.paragraphs[50]

    set_text_keep_format(title, TITLE)
    set_text_keep_format(author, student_name)
    set_text_keep_format(affiliation, school)
    set_text_keep_format(email, student_email)
    set_text_keep_format(abstract, "Abstract— " + ABSTRACT)
    set_text_keep_format(keywords, KEYWORDS)

    set_front_matter_style(title, "Normal")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_front_matter_style(author, "IEEE Author Name")
    set_front_matter_style(affiliation, "IEEE Author Affiliation")
    set_front_matter_style(email, "IEEE Author Email")
    set_front_matter_style(abstract, "IEEE Abtract")
    set_front_matter_style(keywords, "Normal")
    keywords.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    set_paragraph_font(title, "Times New Roman", 24)
    set_paragraph_font(author, "Times New Roman", 11)
    set_paragraph_font(affiliation, "Times New Roman", 10)
    set_paragraph_font(email, "Courier", 9)
    set_paragraph_font(abstract, "Times New Roman", 9)
    set_paragraph_font(keywords, "Times New Roman", 9)

    # The course template includes sample title, abstract and keyword text.
    # Delete those placeholders before adding the project's own body.
    for placeholder in (template_title, template_abstract, template_keywords):
        remove_paragraph(placeholder)

    remove_body_after(keywords)

    add_heading(document, "INTRODUCTION")
    for paragraph in INTRODUCTION:
        add_body(document, paragraph)

    add_heading(document, "PROBLEM DEFINITION AND OBJECTIVES")
    for paragraph in PROBLEM:
        add_body(document, paragraph)

    add_heading(document, "DATASET DESCRIPTION AND AUDIT")
    add_body(document, DATASET[0])
    add_figure(
        document,
        FIGURES / "01_target_distribution.png",
        3.2,
        "Fig. 1. Class distribution. The 747 defect records represent 26.70% "
        "of the supplied record-level sample.",
    )
    for paragraph in DATASET[1:3]:
        add_body(document, paragraph)
    add_figure(
        document,
        FIGURES / "06_ordered_defect_rate.png",
        3.2,
        "Fig. 2. Rolling positive rate across the supplied record order. The "
        "large changes in operating conditions motivate ordered-stage testing.",
    )
    for paragraph in DATASET[3:]:
        add_body(document, paragraph)

    add_heading(document, "METHODOLOGY")
    for paragraph in METHOD:
        add_body(document, paragraph)

    add_heading(document, "EXPERIMENTS AND RESULTS")
    for paragraph in RESULTS[:2]:
        add_body(document, paragraph)
    add_model_table(document)
    add_figure(
        document,
        FIGURES / "08_grouped_pr_auc_comparison.png",
        3.2,
        "Fig. 3. Grouped cross-validation PR-AUC by model. The comparison "
        "shows the gain over the majority and one-variable baselines.",
    )
    add_body(document, RESULTS[2])
    add_figure(
        document,
        FIGURES / "10_primary_holdout_confusion_matrix.png",
        3.0,
        "Fig. 4. Grouped-holdout confusion matrix for the selected all-feature "
        "logistic model at the development-selected threshold of 0.45.",
    )
    add_body(document, RESULTS[3])
    add_figure(
        document,
        FIGURES / "15_logistic_coefficients.png",
        3.2,
        "Fig. 5. Standardised logistic-regression coefficients. Positive values "
        "increase the modelled defect log-odds; the values indicate association, "
        "not causality.",
    )
    add_body(document, RESULTS[4])
    add_figure(
        document,
        FIGURES / "09_ordered_backtest.png",
        3.2,
        "Fig. 6. Ordered-stage backtest for selected models. Performance falls "
        "sharply during the third lifetime block and then recovers.",
    )
    add_body(document, RESULTS[5])
    add_figure(
        document,
        FIGURES / "12_shap_global_importance.png",
        3.2,
        "Fig. 7. TreeSHAP global importance for the random-forest sensitivity "
        "model. TFT-B and CF2-B usage dominate.",
    )
    for paragraph in RESULTS[6:]:
        add_body(document, paragraph)

    add_heading(document, "DISCUSSION, LIMITATIONS AND RESPONSIBLE USE")
    for paragraph in DISCUSSION:
        add_body(document, paragraph)

    add_heading(document, "CONCLUSIONS")
    for paragraph in CONCLUSION:
        add_body(document, paragraph)

    ai_heading = add_heading(document, "GENERATIVE AI USE DECLARATION")
    ai_paragraph = add_body(document, AI_DECLARATION)
    for run in [*ai_heading.runs, *ai_paragraph.runs]:
        run.font.color.rgb = RGBColor(255, 0, 0)

    # Preserve the template's fourth continuous section for the terminal
    # reference and appendix material. This also allows Word to balance the
    # preceding two-column report section.
    document.add_section(WD_SECTION.CONTINUOUS)
    add_unnumbered_heading(document, "REFERENCES")
    for reference in REFERENCES:
        reference_paragraph = document.add_paragraph(style="IEEE Reference Item")
        for text, italic in reference:
            run = reference_paragraph.add_run(text)
            run.italic = italic
        set_paragraph_font(reference_paragraph, "Times New Roman", 8)

    add_unnumbered_heading(document, "APPENDIX")
    document.add_paragraph(
        "GitHub repository: " + github_url,
        style="IEEE Paragraph",
    )

    document.core_properties.title = TITLE.replace("\n", " ")
    document.core_properties.subject = "MFE411TC individual coursework"
    document.core_properties.author = student_name
    document.save(final_docx)

    report_text = [ABSTRACT, KEYWORDS, *INTRODUCTION, *PROBLEM, *DATASET, *METHOD, *RESULTS, *DISCUSSION, *CONCLUSION]
    print(f"Report written to {final_docx}")
    print(f"Approximate report word count: {word_count(report_text)}")


if __name__ == "__main__":
    main()

