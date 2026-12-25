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
