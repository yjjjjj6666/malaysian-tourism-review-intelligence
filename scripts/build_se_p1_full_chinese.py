from __future__ import annotations

import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "软件工程" / "final_chinese_p1"
OUT.mkdir(parents=True, exist_ok=True)


TITLE_CN = "面向人机协同 NLP 旅游评论智能系统的可追踪 SDLC 框架设计与评价"
TITLE_EN = "A Traceable SDLC and Human in the Loop Evaluation Framework for an ML Enabled Tourism Review Intelligence System"


REFERENCES = [
    "Giray, G. (2021). A software engineering perspective on engineering machine learning systems: State of the art and challenges. Journal of Systems and Software, 180, 111031. https://doi.org/10.1016/j.jss.2021.111031",
    "Habiba, U., Haug, M., Bogner, J., & Wagner, S. (2024). How mature is requirements engineering for AI-based systems? A systematic mapping study on practices, challenges, and future research directions. Requirements Engineering, 29, 567-600. https://doi.org/10.1007/s00766-024-00432-3",
    "Habibullah, K. M., Gay, G., & Horkoff, J. (2023). Non-functional requirements for machine learning: Understanding current use and challenges among practitioners. Requirements Engineering, 28, 283-316. https://doi.org/10.1007/s00766-022-00395-3",
    "Kreuzberger, D., Kuehl, N., & Hirschl, S. (2023). Machine learning operations (MLOps): Overview, definition, and architecture. IEEE Access, 11, 31866-31879. https://doi.org/10.1109/ACCESS.2023.3262138",
    "Mosqueira-Rey, E., Hernandez-Pereira, E., Alonso-Rios, D., Bobes-Bascaran, J., & Fernandez-Leal, A. (2023). Human-in-the-loop machine learning: A state of the art. Artificial Intelligence Review, 56, 3005-3054. https://doi.org/10.1007/s10462-022-10246-w",
    "Riccio, V., Jahangirova, G., Stocco, A., Humbatova, N., Weiss, M., & Tonella, P. (2020). Testing machine learning based systems: A systematic mapping. Empirical Software Engineering, 25, 5193-5254. https://doi.org/10.1007/s10664-020-09881-0",
    "Serban, A., van der Blom, K., Hoos, H., & Visser, J. (2024). Software engineering practices for machine learning: Adoption, effects, and team assessment. Journal of Systems and Software, 209, 111907. https://doi.org/10.1016/j.jss.2023.111907",
    "Studer, S., Bui, T. B., Drescher, C., Hanuschkin, A., Winkler, L., Peters, S., & Mueller, K. R. (2021). Towards CRISP-ML(Q): A machine learning process model with quality assurance methodology. Machine Learning and Knowledge Extraction, 3(2), 392-413. https://doi.org/10.3390/make3020020",
    "Wu, X., Xiao, L., Sun, Y., Zhang, J., Ma, T., & He, L. (2022). A survey of human-in-the-loop for machine learning. Future Generation Computer Systems, 135, 364-381. https://doi.org/10.1016/j.future.2022.05.014",
]


def set_font(run, size=12, bold=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold


def style_doc(doc: Document) -> None:
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(12)
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "Times New Roman"
        styles[name]._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        styles[name].font.bold = True
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1)


def para(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0.25)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(text)
    set_font(r)


def bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(text)
    set_font(r)


def shade(cell, fill="D9EAF7"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text: str, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.1
    r = p.add_run(str(text))
    set_font(r, 9, bold)


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]):
    p = doc.add_paragraph()
    r = p.add_run(caption)
    set_font(r, 10, True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        set_cell(table.rows[0].cells[i], h, True)
        shade(table.rows[0].cells[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value)
    doc.add_paragraph()


RQ_RO_ROWS = [
    ["RQ1", "如何将 ML enabled 旅游评论智能系统的软件需求明确化，并追踪到系统模块、数据库表、测试用例和系统输出？", "RO1", "建立可追踪的软件需求规格说明，将 stakeholder needs 映射到功能需求、非功能需求、系统模块、数据库表、测试用例和预期输出。"],
    ["RQ2", "如何通过 SDLC 架构将 NLP 预测组件、Streamlit 界面、SQLite 数据库存储、人机反馈流程、部署证据和维护支持整合为一个可工作的软件系统？", "RO2", "设计并实现 SDLC based 系统架构，整合 NLP inference、Streamlit interface、SQLite database、human feedback table、deployment configuration 和 maintenance workflow。"],
    ["RQ3", "该系统在需求覆盖、软件测试通过率、数据库就绪度、部署可复现性、可用性和可维护性方面表现如何？", "RO3", "通过 requirement traceability、software tests、database checks、deployment readiness checks 和 maintainability analysis 评价系统。"],
    ["RQ4", "用户在检查、接受、修改或拒绝 NLP 生成的投诉主题预测时，如何与 human in the loop review workflow 交互？", "RO4", "从 usability、trust、correction behaviour 和 perceived review difficulty 角度评价用户与 human in the loop review workflow 的交互。"],
]


EVIDENCE_ROWS = [
    ["Giray（2021）", "机器学习系统工程不同于传统软件工程，测试受到关注，但设计和组织层面仍不足。", "说明 ML 系统需要系统级工程过程，而不是只关注模型。", "支持 SDLC、系统架构和软件工程评价。"],
    ["Serban 等（2024）", "ML 工程实践在团队中的采用和效果存在差异，生产级 ML 应用需要成熟工程实践。", "说明 ML 应用需要工程实践证据。", "支持 requirement coverage、testing、maintainability。"],
    ["Habiba 等（2024）", "AI based systems 的需求工程仍不成熟，存在需求规格、解释性和用户沟通问题。", "说明本研究需要建立明确需求和追踪关系。", "支持 RQ1/RO1。"],
    ["Habibullah 等（2023）", "ML 系统的非功能需求可能作用于数据、模型或整个系统，且实践中难以定义和测量。", "说明本研究需要评价 testability、maintainability、usability、traceability。", "支持 NFR 和需求追踪矩阵。"],
    ["Riccio 等（2020）", "ML based systems 的测试不同于传统软件测试，因为行为由代码和训练数据共同决定。", "说明需要文件、数据库、模型资产、反馈流程和应用编译等多层测试。", "支持 RQ3/RO3。"],
    ["Kreuzberger 等（2023）", "MLOps 强调 ML 系统开发、部署、运维和生命周期管理。", "说明系统需要部署证据、模型路径、数据库路径、依赖和维护计划。", "支持 RQ2/RO2。"],
    ["Studer 等（2021）", "CRISP-ML(Q) 将质量保证加入机器学习生命周期。", "说明本研究需要把质量保证嵌入 SDLC 流程。", "支持测试、部署和维护计划。"],
    ["Wu 等（2022）", "Human in the loop 可通过人类知识和反馈支持 ML 系统。", "说明系统应支持用户检查和修正预测结果。", "支持 RQ4/RO4。"],
    ["Mosqueira-Rey 等（2023）", "HITL-ML 包含 active learning、interactive ML 和 machine teaching 等交互模式。", "说明 human feedback workflow 是 ML 系统设计的一部分。", "支持 HCI 和后续维护闭环。"],
]


def build_doc() -> Path:
    doc = Document()
    style_doc(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TITLE_CN)
    set_font(r, 16, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TITLE_EN)
    set_font(r, 12, False)
    doc.add_page_break()

    doc.add_heading("摘要", level=1)
    para(doc, "随着机器学习和自然语言处理系统进入实际软件应用，软件工程研究不能只关注模型预测结果。一个可以运行的 ML/NLP prototype 仍然可能缺少明确需求、系统架构、数据库追踪、软件测试、部署证据、用户反馈和维护计划。基于这一问题，本研究以一个面向马来西亚旅游评论的智能分析系统为案例，提出一个可追踪的 SDLC 与人机协同评价框架。该框架将 stakeholder needs 映射到功能需求、非功能需求、系统模块、数据库表、测试用例和系统输出。系统实现包括 Streamlit 用户界面、SQLite 数据库存储、NLP 预测组件、human feedback workflow、软件测试脚本和后续维护导出流程。研究将通过需求覆盖、测试通过率、数据库就绪度、部署可复现性、可用性和可维护性进行评价。该研究的主要贡献不是提出新的 NLP 模型，而是展示如何把 ML enabled 原型工程化为可测试、可部署、可维护和可被用户审查的软件系统。")
    para(doc, "关键词：软件工程；SDLC；机器学习系统；需求追踪；软件测试；MLOps；human in the loop")

    doc.add_heading("第 1 章 绪论", level=1)
    doc.add_heading("1.1 研究背景", level=2)
    para(doc, "机器学习系统已经从实验环境进入实际软件系统。与传统软件不同，ML enabled system 的行为不仅由开发者编写的规则决定，也受训练数据、模型权重、阈值、运行环境和用户反馈影响。Giray（2021）在 Journal of Systems and Software 的综述中指出，机器学习系统工程需要重新考虑传统软件开发方式，因为 ML 系统不是简单的 hard coded software。Serban 等（2024）也指出，机器学习应用需要成熟的软件工程实践，尤其是在开发、部署和维护方面。")
    para(doc, "本研究关注的案例系统是一个旅游评论智能分析系统。系统可以读取评论文本，输出情感和投诉主题结果，并通过 Streamlit dashboard 展示给用户。系统还使用 SQLite 数据库存储评论、预测结果、治理建议和 human feedback。虽然系统内部包含 NLP 预测组件，但本研究不把模型本身作为主要贡献。研究重点是：如何通过软件工程方法把这个 prediction component 放进一个可追踪、可测试、可部署、可维护的人机协同系统。")

    doc.add_heading("1.2 研究动机", level=2)
    para(doc, "许多学生项目或 prototype 能够展示一个模型结果，但缺少软件工程证据。例如，系统是否有明确需求？需求是否映射到模块？数据库是否保存关键过程？测试是否覆盖模型文件、数据库表和用户反馈流程？部署时能否找到正确模型路径和数据库路径？用户发现预测错误时，系统是否允许修正并保存？这些问题都属于软件工程问题。")
    para(doc, "Habiba 等（2024）指出，AI based systems 的需求工程仍然存在需求规格、解释性和开发者与用户之间沟通不足等挑战。Habibullah 等（2023）进一步指出，ML 系统的非功能需求可能作用于数据、模型或整个系统，因此 testability、maintainability、traceability 和 usability 等指标需要被明确处理。因此，本研究选择该主题，是因为文献和实际系统都显示：ML enabled prototype 需要完整的软件生命周期证据。")

    doc.add_heading("1.3 问题陈述", level=2)
    para(doc, "本研究的问题不是模型得分不够高，而是 ML/NLP prototype 缺少可追踪的软件生命周期。一个系统即使可以产生预测，也可能不能证明它满足用户需求，不能说明系统模块如何设计，不能证明数据库如何保存证据，不能证明测试如何覆盖关键流程，也不能说明用户反馈如何进入维护流程。")
    para(doc, "基于文献和案例系统，本研究提出四个具体问题。第一，requirements and traceability gap。Habiba 等（2024）和 Habibullah 等（2023）说明，AI/ML 系统需求和非功能需求难以定义和测量。因此，本研究需要把 stakeholder needs 转换为 FR、NFR、模块、数据库表、测试和输出。第二，architecture and maintainability gap。Giray（2021）和 Serban 等（2024）说明，ML 系统工程需要系统级设计和成熟工程实践。因此，本研究需要建立 SDLC based architecture。第三，testing and deployment gap。Riccio 等（2020）说明 ML based systems 测试困难，Kreuzberger 等（2023）说明 MLOps 需要部署和生命周期管理。因此，本研究需要软件测试和部署证据。第四，human review gap。Wu 等（2022）和 Mosqueira-Rey 等（2023）说明 HITL 可将人类知识与机器学习系统连接起来。因此，本研究需要 human feedback workflow。")

    doc.add_heading("1.4 研究目标", level=2)
    para(doc, "本研究旨在设计、实现并评价一个面向 ML enabled 旅游评论智能系统的可追踪 SDLC 与 human in the loop 框架。该框架用于连接需求、系统架构、数据库、软件测试、部署证据、用户反馈和维护计划。")

    doc.add_heading("1.5 研究问题与研究目标", level=2)
    add_table(doc, "表 1.1 研究问题与研究目标对应表。", ["RQ", "Research Question", "RO", "Research Objective"], RQ_RO_ROWS)

    doc.add_heading("1.6 研究范围", level=2)
    para(doc, "本研究范围包括需求分析、SDLC 设计、系统架构、数据库设计、软件测试、部署准备、人机反馈流程和维护计划。系统使用 Streamlit 作为界面，SQLite 作为本地数据库，NLP prediction component 作为系统内部服务组件。研究不主张提出新的 transformer architecture，也不把模型性能作为软件工程主要贡献。")
    para(doc, "本研究属于 research prototype 级别。云端扩展、大规模并发、企业级权限控制、完整安全审计和生产级监控不属于当前 P1 范围，可作为后续工作。")

    doc.add_heading("1.7 研究意义", level=2)
    para(doc, "对软件工程而言，本研究展示了如何将 ML/NLP 原型转化为有需求、有架构、有数据库、有测试、有部署和有维护流程的软件系统。对应用场景而言，该系统帮助用户检查旅游评论中的投诉主题，并允许用户对模型输出进行修正。对后续研究而言，human feedback table 可以支持未来的数据修复和模型迭代。")

    doc.add_heading("第 2 章 文献综述", level=1)
    doc.add_heading("2.1 软件工程视角下的机器学习系统", level=2)
    para(doc, "Giray（2021）系统回顾了 ML system engineering 的研究状态，并指出 testing 是最受关注的方向，而 design 和 organizational issues 相对不足。这说明 ML 系统不能只用算法或模型视角分析，还需要软件工程视角。Serban 等（2024）从工程实践采用情况出发，说明 ML 应用需要成熟的软件工程实践和团队层面的评估。这些研究支持本论文把系统工程化过程作为研究对象。")

    doc.add_heading("2.2 AI/ML 系统需求工程与非功能需求", level=2)
    para(doc, "Habiba 等（2024）指出，AI based systems 的需求工程成熟度仍然不足，尤其在需求规格、解释性和用户沟通方面存在挑战。Habibullah 等（2023）研究了 ML 系统的非功能需求，指出 NFR 可能作用于数据、模型或整个系统。因此，本研究不仅定义功能需求，也定义 traceability、testability、maintainability、usability 和 deployment readiness 等非功能需求。")

    doc.add_heading("2.3 ML based systems 的测试问题", level=2)
    para(doc, "Riccio 等（2020）在 Empirical Software Engineering 的系统映射研究中指出，ML based systems 的测试不同于传统软件测试，因为系统行为同时受代码和训练数据影响。传统测试通常可以预期固定输出，但 ML 系统输出可能是概率性的。因此，本研究不只检查界面是否存在，还检查模型文件、tokenizer、数据库表、feedback insert/read flow 和应用编译。")

    doc.add_heading("2.4 MLOps 与生命周期管理", level=2)
    para(doc, "Kreuzberger 等（2023）在 IEEE Access 中将 MLOps 描述为支持 ML 系统开发、部署、运维和生命周期管理的实践。Studer 等（2021）提出 CRISP-ML(Q)，强调在机器学习生命周期中加入质量保证。基于这些研究，本论文把 deployment checklist、model path、database path、dependency file 和 maintenance plan 纳入方法设计。")

    doc.add_heading("2.5 Human in the loop 与用户反馈", level=2)
    para(doc, "Wu 等（2022）在 Future Generation Computer Systems 的综述中指出，human in the loop 可以从数据、模型训练和系统应用角度支持机器学习。Mosqueira-Rey 等（2023）也指出 HITL-ML 包括 active learning、interactive machine learning 和 machine teaching 等形式。这说明人类反馈不是附加功能，而是 ML 系统设计和维护的一部分。本研究因此加入用户检查、接受、修改、拒绝或标记不确定的反馈流程。")

    doc.add_heading("2.6 文献综合与研究空白", level=2)
    para(doc, "综上，已有研究从不同角度指出 ML enabled system 的软件工程问题。Giray（2021）和 Serban 等（2024）说明 ML 系统需要成熟工程实践；Habiba 等（2024）和 Habibullah 等（2023）说明需求与 NFR 需要明确；Riccio 等（2020）说明 ML 测试复杂；Kreuzberger 等（2023）和 Studer 等（2021）说明生命周期和质量保证重要；Wu 等（2022）和 Mosqueira-Rey 等（2023）说明 human feedback 在 ML 系统中具有重要作用。")
    para(doc, "本研究的空白是：现有学生级或原型级 ML/NLP 系统通常能展示预测功能，但缺少把需求、架构、数据库、测试、部署、用户反馈和维护连接起来的可追踪 SDLC 证据。因此，本研究将该问题具体化为一个面向旅游评论智能系统的软件工程案例。")
    add_table(doc, "表 2.1 文献证据与本研究问题对应表。", ["文献", "文献中的问题", "本研究使用的问题", "对应解决方式"], EVIDENCE_ROWS)

    doc.add_heading("第 3 章 研究方法", level=1)
    doc.add_heading("3.1 研究设计", level=2)
    para(doc, "本研究采用 case study 与 design science 相结合的方法。研究对象是一个 ML enabled tourism review intelligence system。研究产物不是单一模型，而是一套 traceable SDLC framework 及其在系统中的实现。评价重点包括需求覆盖、系统架构、数据库设计、软件测试、部署可复现性、用户反馈和维护计划。")

    doc.add_heading("3.2 SDLC 阶段设计", level=2)
    para(doc, "本研究采用八个 SDLC 阶段：需求分析、项目规划、系统设计、实现、软件测试、部署准备、维护计划和版本迭代。需求分析阶段识别 stakeholder needs、FR、NFR 和质量属性。系统设计阶段定义界面层、预测层、服务逻辑层、数据库层、测试层和维护层。实现阶段整合 Streamlit、SQLite、prediction component 和 human feedback workflow。测试阶段检查软件资产、数据库表、反馈流程和应用编译。部署阶段记录运行命令、模型路径、数据库路径和依赖。维护阶段说明 human feedback 如何导出并支持后续修复。")

    doc.add_heading("3.3 案例系统与工程资产", level=2)
    para(doc, "案例系统包括升级版 Streamlit 应用、SQLite 数据库、NLP 预测组件、人机反馈表、软件测试脚本和维护导出脚本。数据库中包含评论记录、预测结果、治理信号、模型状态证据和 human_feedback 表。human_feedback 表记录用户决策、修正标签、修正原因、用户角色和时间戳。")

    doc.add_heading("3.4 需求分析方法", level=2)
    para(doc, "需求来自四类 stakeholder：旅游管理者、评论分析员、开发者和系统维护者。旅游管理者需要快速理解投诉主题；评论分析员需要检查和修正预测；开发者需要稳定的模型路径、数据库表和测试脚本；维护者需要导出反馈用于后续修复。")
    bullet(doc, "FR1：系统应接受旅游评论文本输入。")
    bullet(doc, "FR2：系统应生成投诉主题预测。")
    bullet(doc, "FR3：系统应区分 no complaint 与 complaint cases。")
    bullet(doc, "FR4：系统应保存用户修正反馈。")
    bullet(doc, "FR5：系统应支持反馈导出，作为后续维护材料。")
    bullet(doc, "NFR1：系统应支持 traceability。")
    bullet(doc, "NFR2：系统应可测试。")
    bullet(doc, "NFR3：系统应可维护。")
    bullet(doc, "NFR4：系统应可部署和可复现。")
    bullet(doc, "NFR5：系统应支持用户检查和修正。")

    doc.add_heading("3.5 需求追踪方法", level=2)
    para(doc, "本研究使用 requirement traceability matrix。每个 requirement 必须对应到四类证据：implementation evidence、database evidence、test evidence 和 output evidence。比如 FR4 保存用户反馈，对应的实现证据是 Human Review Feedback form 和 review_store.py；数据库证据是 human_feedback 表；测试证据是 feedback insert/read/delete test；输出证据是 corrected feedback record。")

    doc.add_heading("3.6 系统架构设计", level=2)
    para(doc, "系统架构分为六层。输入层接收评论文本；预测层调用 NLP prediction component；服务逻辑层将预测结果转换为结构化输出；数据库层保存评论、预测、治理信号和用户反馈；界面层通过 Streamlit 展示结果；维护层导出 human feedback records 作为未来修复材料。该架构使 prediction component 与界面、数据库、测试和维护流程分离，降低维护风险。")

    doc.add_heading("3.7 数据库设计", level=2)
    para(doc, "本系统使用 SQLite 作为研究原型数据库。主要表包括 raw_reviews、theme_predictions、complaint_state_predictions、governance_signals、thesis_round11_deployment_status 和 human_feedback。SQLite 适合作为本地研究原型，因为它便于复现、备份和展示。未来生产环境可迁移至 PostgreSQL 或其他服务器数据库。")

    doc.add_heading("3.8 软件测试方法", level=2)
    para(doc, "软件测试分为四类。第一类是资产测试，检查 app_upgrade.py、模型权重、tokenizer 和数据库文件是否存在。第二类是数据库测试，检查关键表是否存在并可查询。第三类是 workflow testing，检查 human feedback insert/read/delete flow。第四类是应用测试，检查 app_upgrade.py 是否可以成功编译。当前软件测试脚本包含 19 个检查项。")

    doc.add_heading("3.9 HCI 与用户评价方法", level=2)
    para(doc, "为了增强 empirical study 特征，本研究加入 human in the loop evaluation。用户需要检查模型输出，并选择 accept、correct、reject 或 not sure。评价指标包括 prediction clarity、topic usefulness、correction ease、trust、willingness to use 和 perceived review difficulty。后续可加入 SUS 和简化 NASA-TLX，用于进一步测量 usability 和 cognitive load。")

    doc.add_heading("3.10 部署与维护方法", level=2)
    para(doc, "部署准备包括记录运行命令、依赖文件、数据库路径、模型路径和测试脚本。默认运行命令为 streamlit run app_upgrade.py。维护计划包括三步：第一，保存 human feedback；第二，导出 feedback candidates；第三，经人工审查后作为后续数据修复或模型再训练材料。当前 P1 不声称 human feedback 已经提升模型性能。只有在后续完成重新训练和统计验证后，才能提出此类结论。")

    doc.add_heading("3.11 有效性说明", level=2)
    para(doc, "本研究的 construct validity 来自软件工程评价指标，而不是模型分数。Internal validity 通过 requirement-to-evidence mapping 支撑。External validity 受研究原型限制，当前结果不能直接代表企业生产系统。Reliability 通过保留模型路径、数据库、测试脚本、表格和文档提高。")

    doc.add_heading("References", level=1)
    for ref in REFERENCES:
        para(doc, ref)

    path = OUT / "SE_P1_FULL_CHINESE_LITERATURE_SUPPORTED_FINAL.docx"
    doc.save(path)
    return path


def build_md() -> Path:
    path = OUT / "SE_P1_FULL_CHINESE_LITERATURE_SUPPORTED_FINAL.md"
    lines = [
        f"# {TITLE_CN}",
        "",
        f"英文题目：{TITLE_EN}",
        "",
        "本文件对应 Word 版本：`SE_P1_FULL_CHINESE_LITERATURE_SUPPORTED_FINAL.docx`。",
        "",
        "核心定位：软件工程 + SDLC + requirements traceability + software testing + deployment readiness + maintainability + human in the loop evaluation。",
        "",
        "主要文献均为真实可查的期刊或期刊型来源，包括 Journal of Systems and Software、Requirements Engineering、Empirical Software Engineering、IEEE Access、Machine Learning and Knowledge Extraction、Future Generation Computer Systems 和 Artificial Intelligence Review。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    docx = build_doc()
    md = build_md()
    zip_path = OUT / "SE_P1_FULL_CHINESE_LITERATURE_SUPPORTED_FINAL_PACKAGE.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(docx, arcname=docx.name)
        z.write(md, arcname=md.name)
    print({"docx": str(docx), "md": str(md), "zip": str(zip_path)})


if __name__ == "__main__":
    main()
