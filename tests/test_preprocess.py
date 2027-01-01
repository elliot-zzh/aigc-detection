"""Unit, preservation, corpus-retention, and CLI tests for `aigc_detect.preprocess`."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path

import pytest

from aigc_detect import cli
from aigc_detect.preprocess import (
    PreprocessConfig,
    preprocess_text,
    preprocess_with_report,
)


def test_invalid_mode_and_off_mode() -> None:
    with pytest.raises(ValueError):
        preprocess_text("测试", mode="bogus")

    raw = "\ufeff### 标题\r\n**加粗** [1]\n"
    rep = preprocess_with_report(raw, mode="off")
    assert rep.text == raw
    assert rep.applied == []
    assert rep.orig_chars == len(raw)
    assert rep.clean_chars == len(raw)


def test_unicode_normalization_and_invisibles() -> None:
    # Decomposed NFD character should become NFC; fullwidth indent stripped; NBSP -> space
    nfd = unicodedata.normalize("NFD", "café")
    raw = f"\ufeff\u3000\u3000{nfd}\u200b测\u00a0试\u2060\u00ad\r\n第二行。\u3000"
    rep = preprocess_with_report(raw, mode="auto")
    assert "unicode" in rep.applied
    assert "\ufeff" not in rep.text
    assert "\u200b" not in rep.text
    assert "\u2060" not in rep.text
    assert "\u00ad" not in rep.text
    assert "\u00a0" not in rep.text
    assert "\r" not in rep.text
    assert unicodedata.is_normalized("NFC", rep.text)
    assert rep.text.startswith("café")
    assert "测 试" in rep.text


def test_html_stage() -> None:
    raw = (
        "<!-- comment --><div><p>第一段内容<sup>[1]</sup>。</p>"
        "<script>alert(1)</script><style>.x{}</style>"
        "<table><tr><td>A</td></tr></table>"
        "<p>第二段 &amp; <b>加粗</b><br/>换行。</p></div>"
    )
    rep = preprocess_with_report(raw, mode="auto")
    assert "html" in rep.applied
    assert "alert" not in rep.text
    assert "comment" not in rep.text
    assert "<table>" not in rep.text
    assert "第一段内容。" in rep.text
    assert "第二段 & 加粗" in rep.text
    assert "换行。" in rep.text


def test_latex_stage() -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\usepackage{amsmath}\n"
        "\\begin{document}\n"
        "\\title{中文\\textbf{标题}}\n"
        "\\maketitle\n"
        "\\section{引言}\n"
        "本文研究方法 % 这是注释\n"
        "满足 $E = mc^2$ 与 $x$ 以及 100\\% 的准确率。\n"
        "\\begin{equation}\n"
        "a + b = c\n"
        "\\end{equation}\n"
        "详见 \\cite[p.~3]{wang2025} 与 \\href{https://example.com}{参考链接}。\n"
        "\\begin{figure}[htbp]\\caption{图}\\end{figure}\n"
        "采用\\textbf{\\emph{深度学习}}框架\\label{sec:intro}。\n"
        "\\end{document}\n"
    )
    rep = preprocess_with_report(raw, mode="paper")
    assert "latex" in rep.applied
    assert "documentclass" not in rep.text
    assert "这是注释" not in rep.text
    assert "a + b = c" not in rep.text
    assert "E = mc^2" not in rep.text
    assert "wang2025" not in rep.text
    assert "https://example.com" not in rep.text
    assert "参考链接" in rep.text
    assert "深度学习" in rep.text
    assert "100%" in rep.text
    assert "中文标题" in rep.text


def test_markdown_stage() -> None:
    raw = (
        "### 实验结果\n"
        "> 引用一段说明文字。\n"
        "- 第一条 **核心结论**\n"
        "* 第二条 *补充说明* 与 ~~废弃方案~~ 以及 `code_val`\n"
        "详见 [项目主页](https://example.org/repo) 和 https://bare.example.com/path 。\n"
        "![架构图](img.png)\n"
        "```python\nprint('hello')\n```\n"
        "| 模型 | 分数 |\n"
        "| --- | --- |\n"
        "| A | 0.9 |\n"
        "---\n"
    )
    rep = preprocess_with_report(raw, mode="auto")
    assert "markdown" in rep.applied
    assert "print('hello')" not in rep.text
    assert "img.png" not in rep.text
    assert "https://" not in rep.text
    assert "| --- |" not in rep.text
    assert "###" not in rep.text
    assert "**" not in rep.text
    assert "~~" not in rep.text
    assert "`" not in rep.text
    assert "实验结果" in rep.text
    assert "核心结论" in rep.text
    assert "补充说明" in rep.text
    assert "项目主页" in rep.text
    assert "code_val" in rep.text


def test_paper_boilerplate_and_essay_mode() -> None:
    body = (
        "本研究提出了一种面向中文学术文本的零样本检测框架，通过结合多尺度熵特征与上下文扰动分析，"
        "在多种生成模型和学术领域上均取得了显著的检测效果。实验表明该方法对人工润色文本以及跨领域"
        "学术论文均具有较强的鲁棒性与稳定性，能够有效应对实际检测场景中的多种干扰因素。"
    )
    assert len(body) >= 100
    raw = (
        "DOI: 10.1234/example.2026\n"
        "中图分类号：TP391\n"
        "基金项目：国家自然科学基金（123456）\n"
        "摘要：" + body + "\n"
        "关键词：检测；零样本\n"
        "图 1 系统整体架构示意图\n"
        "表 2 不同模型检测性能对比\n"
        "- 12 -\n"
        "6 参考文献\n"
        "[1] 张三. 示例论文[J]. 计算机学报, 2024.\n"
    )
    paper_rep = preprocess_with_report(raw, mode="paper")
    assert "paper_boilerplate" in paper_rep.applied
    assert "DOI" not in paper_rep.text
    assert "中图分类号" not in paper_rep.text
    assert "基金项目" not in paper_rep.text
    assert "关键词" not in paper_rep.text
    assert "摘要：" not in paper_rep.text
    assert "系统整体架构示意图" not in paper_rep.text
    assert "不同模型检测性能对比" not in paper_rep.text
    assert "示例论文" not in paper_rep.text
    assert body in paper_rep.text

    # Short body (< 100 chars) must NOT trigger terminal section truncation
    short_raw = "本文简述参考文献的整理规范。\n参考文献\n[1] 示例。"
    short_rep = preprocess_with_report(short_raw, mode="paper")
    assert "示例。" in short_rep.text

    # In essay mode, paper_boilerplate stage is disabled
    essay_rep = preprocess_with_report(raw, mode="essay")
    assert "paper_boilerplate" not in essay_rep.applied
    assert "DOI:" in essay_rep.text
    assert "示例论文" in essay_rep.text


def test_citations_stage() -> None:
    raw = "已有研究表明[1]，该方法在多个任务上有效[1,2]，甚至超过基线[1-3][4–6]以及［7］，另见王五¹²的研究。"
    rep = preprocess_with_report(raw, mode="auto")
    assert "citations" in rep.applied
    assert rep.text == "已有研究表明，该方法在多个任务上有效，甚至超过基线以及，另见王五的研究。"

    # Preserve physical area/volume units and prose percentages alongside LaTeX hints
    unit_text = "室内甲醛浓度为0.06–0.07mg/m³，面积约10m²，另见3cm²样本。"
    assert preprocess_with_report(unit_text, mode="auto").text == unit_text

    pct_latex = "恒星每4天变暗1%。其余内容正常保留，公式\\Delta F与\\textbf{重点}。"
    pct_clean = preprocess_text(pct_latex, mode="auto")
    assert "1%。其余内容正常保留" in pct_clean
    assert "重点" in pct_clean


def test_unwrap_lines_and_hyphenation() -> None:
    raw = (
        "本研究在中文学术论文\n"
        "语料上验证了方法的有\n"
        "效性。\n"
        "This model achieves remark-\n"
        "able generalization across\n"
        "domains.\n"
        "\n"
        "1. 第一部分内容\n"
        "2. 第二部分内容\n"
    )
    rep = preprocess_with_report(raw, mode="auto")
    assert "unwrap_lines" in rep.applied
    assert "中文学术论文语料上验证了方法的有效性。" in rep.text
    assert "remarkable generalization across domains." in rep.text
    assert "1. 第一部分内容\n2. 第二部分内容" in rep.text


def test_strict_preservation_and_noop() -> None:
    clean = (
        "这是干净的中文散文——包括“弯引号”、\"直引号\"、（全角括号）、(half-width)，"
        "以及中文 ABC 空格。文中提到参考文献只是普通叙述，价格在 $100 到 $200 之间，"
        "变量名为 foo_bar_baz 与 my__var__name。"
    )
    rep = preprocess_with_report(clean, mode="auto")
    assert rep.applied == []
    assert rep.text == clean


def test_empty_result_fallback() -> None:
    only_noise = "```python\nprint(1)\n```"
    rep = preprocess_with_report(only_noise, mode="auto")
    assert "fallback_empty" in rep.applied
    assert rep.text == only_noise


def test_config_override() -> None:
    raw = "### 标题\n正文 [1]"
    cfg = PreprocessConfig(mode="auto", strip_markdown=False, strip_citations=True)
    out = preprocess_text(raw, config=cfg)
    assert out.startswith("### 标题")
    assert "[1]" not in out


def test_clean_prose_retention_regression() -> None:
    samples = [
        (
            "近年来，大语言模型在中文学术写作与知识综述中的应用愈发广泛。"
            "本文从信息论与局部曲率统计出发，探讨零样本检测方法在不同文体上的稳定性，"
            "并在多组跨领域样本中评估其假阳性率与召回率。实验结果表明，结合上下文对比"
            "能够显著降低对专业术语与规范句式的误判。"
        ),
        (
            "清晨的图书馆总是格外安静，阳光穿过玻璃窗落在长桌上，灰尘在光柱里缓缓浮动。"
            "我翻开那本已经泛黄的笔记，想起去年冬天在校园里反复修改论文提纲的日子。"
            "写作从来不是单纯的信息堆砌，而是在反复斟酌中寻找最贴切的表达方式，"
            "哪怕是一句看似普通的过渡，也常常需要多次推敲。"
        ),
        (
            "在城市轨道交通调度系统中，高峰时段的客流波动具有显著的时空非线性特征。"
            "传统的固定间隔发车策略难以兼顾运力利用效率与乘客候车体验；相比之下，"
            "基于实时刷卡数据与预测控制的动态调度框架能够在不增加车辆投入的前提下，"
            "将换乘站台的峰值拥挤度降低约12%至18%，同时保持全网准点率稳定在98%以上。"
        ),
        (
            "气候变化对农业生产的影响不仅体现在年均气温升高，更体现在极端天气事件频次增加。"
            "以长江中下游稻麦轮作区为例，春季倒春寒与夏季持续高温往往会打乱作物关键生育期，"
            "导致结实率下降和品质波动。因此，培育耐逆性更强的新品种并完善区域气象预警体系，"
            "已成为保障粮食稳产的重要举措。"
        ),
    ]
    empty_count = 0
    total_orig = 0
    total_clean = 0
    for raw in samples:
        rep = preprocess_with_report(raw, mode="auto")
        total_orig += rep.orig_chars
        total_clean += rep.clean_chars
        if not rep.text.strip():
            empty_count += 1
    assert empty_count == 0
    retention = total_clean / total_orig
    assert retention >= 0.995, f"Average char retention {retention:.4%} < 99.5%"


def test_optional_external_corpus_retention() -> None:
    raw_path = os.environ.get("AIGC_CORPUS_PATH", "").strip()
    if not raw_path:
        pytest.skip("Set AIGC_CORPUS_PATH to run external corpus retention check")
    corpus_path = Path(raw_path)
    if not corpus_path.is_file():
        pytest.skip("Set AIGC_CORPUS_PATH to run external corpus retention check")

    empty_count = 0
    total_orig = 0
    total_clean = 0
    n = 0
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            raw = str(rec["text"])
            rep = preprocess_with_report(raw, mode="auto")
            n += 1
            total_orig += rep.orig_chars
            total_clean += rep.clean_chars
            if not rep.text.strip():
                empty_count += 1
    assert n > 0
    assert empty_count == 0
    retention = total_clean / total_orig
    assert retention >= 0.995, f"Average char retention {retention:.4%} < 99.5%"


def test_cli_preprocess_and_flags(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["preprocess", "--text", "### 标题\n正文 [1]", "--mode", "auto", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "auto"
    assert payload["text"] == "标题\n\n正文"
    assert "markdown" in payload["applied"]
    assert "citations" in payload["applied"]

    rc_plain = cli.main(["preprocess", "--text", "纯文本。", "--mode", "essay"])
    assert rc_plain == 0
    assert capsys.readouterr().out.strip() == "纯文本。"

    # Verify --preprocess is accepted on score/eval parsers (without invoking model)
    with pytest.raises(SystemExit):
        cli.main(["score", "--text", "hi", "--preprocess", "invalid"])


def test_control_chars_stripped_keep_tab_and_newline() -> None:
    raw = "前文\x00\x01\x07\x0b\x0c\x0e\x1f\x7f\x80\x9f\t制表符。\n下一行。"
    rep = preprocess_with_report(raw, mode="auto")
    assert "unicode" in rep.applied
    assert "\t" in rep.text
    assert "\n" in rep.text
    for bad in ("\x00", "\x01", "\x07", "\x0b", "\x0c", "\x0e", "\x1f", "\x7f", "\x80", "\x9f"):
        assert bad not in rep.text
    assert "前文\t制表符。" in rep.text
    assert "下一行。" in rep.text


def test_founder_and_supplementary_pua_stripped() -> None:
    # Run of >=3 Founder PUA removed completely; lone \ue5e5 -> space; other Founder PUA & supp PUA removed
    raw = "甲\ue5cc\ue5cd\ue5ce乙\ue5e5丙\ue5d0丁\U000F0001\U0010FFFF戊。"
    rep = preprocess_with_report(raw, mode="auto")
    assert "unicode" in rep.applied
    assert rep.text == "甲乙 丙丁戊。"
    assert not any(0xE5CC <= ord(ch) <= 0xE5E5 for ch in rep.text)
    assert not any(0xF0000 <= ord(ch) <= 0x10FFFF for ch in rep.text)


def test_decorative_glyph_rule_runs_stripped() -> None:
    raw = (
        "正文开始。\n"
        "櫒櫒櫒櫒櫒櫒毃毃\n"
        "檺檿欟檺檿欟檺檿欟檺檿\n"
        "■■■■■■■■■■■\n"
        '!!!!!!!!!!"!!!"\n'
        "正文结束。"
    )
    rep = preprocess_with_report(raw, mode="auto")
    assert "unicode" in rep.applied
    assert "櫒" not in rep.text
    assert "毃" not in rep.text
    assert "檺" not in rep.text
    assert "■" not in rep.text
    assert "!!!!!!!!!!" not in rep.text
    assert "正文开始。" in rep.text
    assert "正文结束。" in rep.text


def test_fullwidth_ascii_boilerplate_and_punctuation_preserved() -> None:
    body = (
        "本文讨论“中文学术文本”的检测问题——尤其是全角标点（如逗号，句号。问号？）"
        "在预处理阶段是否被完整保留。实验表明，采用局部曲率特征与多尺度统计方法"
        "能够在保持原始标点风格不变的前提下，显著提升零样本检测的稳定性与可靠性。"
    )
    assert len(body) >= 100
    raw = (
        "ＤＯＩ：１０．１２３４／ｅｘａｍｐｌｅ．２０２６\n"
        "Ｋｅｙｗｏｒｄｓ：检测；零样本\n"
        "· · １２\n"
        + body
        + "\n"
        "［Ｒｅｆｅｒｅｎｃｅｓ］：\n"
        "[1] Smith J. Example paper.\n"
    )
    rep = preprocess_with_report(raw, mode="paper")
    assert "paper_boilerplate" in rep.applied
    assert "ＤＯＩ" not in rep.text
    assert "Ｋｅｙｗｏｒｄｓ" not in rep.text
    assert "· ·" not in rep.text
    assert "Smith J." not in rep.text
    assert "“中文学术文本”" in rep.text
    assert "——" in rep.text
    assert "（如逗号，句号。问号？）" in rep.text


def test_terminal_headings_spaced_bracketed_bilingual_and_prose_mention() -> None:
    base_body = (
        "本研究提出了一种面向中文学术文本的零样本检测框架，通过结合多尺度熵特征与上下文扰动分析，"
        "在多种生成模型和学术领域上均取得了显著的检测效果。实验表明该方法对人工润色文本以及跨领域"
        "学术论文均具有较强的鲁棒性与稳定性，能够有效应对实际检测场景中的多种干扰因素。"
    )
    assert len(base_body) >= 100

    # Standalone spaced / bracketed / bilingual headings & thanks variants
    for heading in (
        "参 考 文 献",
        "参\u2002考\u2003文\u3000献",
        "［参考文献］",
        "参考文献（References）",
        "参考文献(References):",
        "参考文献/References:",
        "References",
        "致 谢",
        "鸣 谢",
    ):
        raw = f"{base_body}\n{heading}\n[1] 张三. 示例论文[J]. 学报, 2025.\n"
        rep = preprocess_with_report(raw, mode="paper")
        assert "示例论文" not in rep.text, f"Failed to cut on heading: {heading!r}"
        assert base_body in rep.text

    # Prose mention must never be cut
    prose_mention = (
        base_body * 5
        + "此外，实验还统计了参考文献中的检测速度与误报率，结果表明二者之间不存在显著相关性。"
    )
    assert len(prose_mention) >= 500
    rep_prose = preprocess_with_report(prose_mention, mode="paper")
    assert "参考文献中的检测速度" in rep_prose.text

    # Inline bilingual / bracketed trailing bibliography cutoff when acc_chars >= 500
    long_prefix = base_body * 5
    assert len(long_prefix) >= 500
    inline_bilingual = (
        f"{long_prefix}\n"
        "本节总结了主要结论。 参考文献（References） [1] Lee A. Test[J]. 2025.\n"
    )
    rep_bilingual = preprocess_with_report(inline_bilingual, mode="paper")
    assert "本节总结了主要结论。" in rep_bilingual.text
    assert "Lee A." not in rep_bilingual.text

    inline_bracket = (
        f"{long_prefix}\n"
        "[参考文献] [1] Wang B. Another test[J]. 2025.\n"
    )
    rep_bracket = preprocess_with_report(inline_bracket, mode="paper")
    assert "Wang B." not in rep_bracket.text
    assert long_prefix in rep_bracket.text

    # Inline bilingual marker must NOT cut when total text before marker < 500 chars
    short_bilingual = f"{base_body} 参考文献（References） [1] Keep Me."
    assert len(base_body) < 500
    rep_short = preprocess_with_report(short_bilingual, mode="paper")
    assert "Keep Me." in rep_short.text

    # Divider/page lines with centered dots
    with_dots = f"{base_body}\n· ·\n· · 24\n后续正文。"
    rep_dots = preprocess_with_report(with_dots, mode="paper")
    assert "· ·" not in rep_dots.text
    assert "后续正文。" in rep_dots.text


def test_flattened_metadata_prefix_retains_body() -> None:
    intro_prose = (
        "1 引言 近年来，大语言模型在学术论文撰写与编辑中的使用比例持续上升。"
        "为了评估自动检测方法的跨领域可靠性，本文构建了包含多学科论文的评测集，"
        "并系统对比了多种零样本统计特征在中文长文本上的判别能力与抗干扰表现。"
    )
    flattened = (
        "中图分类号：TP391 文献标志码：A 关键词：检测；零样本 "
        + intro_prose
    )
    rep = preprocess_with_report(flattened, mode="paper")
    assert "paper_boilerplate" in rep.applied
    assert "中图分类号" not in rep.text
    assert "关键词" not in rep.text
    assert intro_prose in rep.text

    # Metadata prefix with Chinese sentence stop followed by substantial prose without heading
    no_heading_prose = (
        "基金项目：国家自然科学基金（123456）。"
        "本研究针对现有零样本检测方法在中文学术语料上假阳性偏高的问题，"
        "提出了一种结合上下文对比与局部熵归一化的改进方案，并在多组独立实验中验证了有效性。"
    )
    rep_no_heading = preprocess_with_report(no_heading_prose, mode="paper")
    assert "提出了一种结合上下文对比与局部熵归一化的改进方案" in rep_no_heading.text

    # Pure multi-field metadata ending cleanly is still dropped
    pure_meta = "作者简介：张三（1990—），男，博士。通讯作者：李四（1980—），教授，研究方向为自然语言处理与机器学习。\n" + intro_prose
    rep_pure = preprocess_with_report(pure_meta, mode="paper")
    assert "作者简介" not in rep_pure.text
    assert "通讯作者" not in rep_pure.text
    assert intro_prose in rep_pure.text
