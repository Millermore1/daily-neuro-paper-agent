#!/usr/bin/env python3
"""
Daily Neuroscience & Single-Cell Analysis Paper Agent.

Fetches recent preprints from bioRxiv (neuroscience & bioinformatics),
filters by domain keywords, scores & summarizes via an OpenAI-compatible LLM,
and pushes a daily morning brief to Feishu (Lark) or WeCom (Enterprise WeChat).
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import smtplib
import ssl
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from openai import OpenAI
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BIORXIV_API_BASE = "https://api.biorxiv.org/details/biorxiv"
CATEGORIES = ["neuroscience", "bioinformatics"]

# Keyword rules: (display_label, compiled_regex)
KEYWORD_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("single-cell", re.compile(r"\bsingle[\s\-]?cell\b", re.IGNORECASE)),
    ("snRNA-seq", re.compile(r"\bsnrna[\s\-]?seq\b", re.IGNORECASE)),
    (
        "spatial transcriptomics",
        re.compile(r"\bspatial\s+transcriptomics?\b", re.IGNORECASE),
    ),
    ("microglia", re.compile(r"\bmicroglia(?:l)?\b", re.IGNORECASE)),
    ("parvalbumin", re.compile(r"\bparvalbumin\b", re.IGNORECASE)),
    ("interneuron", re.compile(r"\binterneurons?\b", re.IGNORECASE)),
    (
        "gamma oscillation",
        re.compile(r"\bgamma[\s\-]?oscillations?\b", re.IGNORECASE),
    ),
    ("Alzheimer", re.compile(r"\balzheimer(?:'s|’s)?\b", re.IGNORECASE)),
    ("EEG", re.compile(r"\bEEG\b", re.IGNORECASE)),
]

BJT = timezone(timedelta(hours=8))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("daily_paper_agent")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class Paper:
    doi: str
    title: str
    authors: str
    date: str
    category: str
    abstract: str
    version: str = "1"
    matched_keywords: List[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        if self.version:
            return f"https://www.biorxiv.org/content/{self.doi}v{self.version}"
        return f"https://doi.org/{self.doi}"


@dataclass
class SummarizedPaper:
    paper: Paper
    score: float
    title_zh: str
    core_findings: str
    tech_highlights: str
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# HTTP Helper
# ---------------------------------------------------------------------------


def build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "DailyNeuroSingleCellPaperAgent/1.0 (+https://api.biorxiv.org)",
            "Accept": "application/json",
        }
    )
    return session


# ---------------------------------------------------------------------------
# Step 1: Fetch bioRxiv Preprints
# ---------------------------------------------------------------------------


def fetch_biorxiv_papers(
    days: int = 1,
    categories: Optional[List[str]] = None,
    session: Optional[requests.Session] = None,
) -> Tuple[List[Paper], str, str]:
    """Fetch preprints posted within the past `days` days from bioRxiv API."""
    categories = categories or CATEGORIES
    http = session or build_http_session()

    now_utc = datetime.now(timezone.utc)
    end_date = now_utc.strftime("%Y-%m-%d")
    start_date = (now_utc - timedelta(days=days)).strftime("%Y-%m-%d")

    papers_by_doi: Dict[str, Paper] = {}
    allowed_categories = {c.lower().replace("_", " ") for c in categories}

    for category in categories:
        cursor = 0
        cat_param = category.lower().replace(" ", "_")
        logger.info(
            "Fetching bioRxiv category='%s' for window %s to %s ...",
            category,
            start_date,
            end_date,
        )

        while True:
            url = f"{BIORXIV_API_BASE}/{start_date}/{end_date}/{cursor}"
            resp = http.get(url, params={"category": cat_param}, timeout=30)
            resp.raise_for_status()
            payload = resp.json()

            messages = payload.get("messages") or []
            collection = payload.get("collection") or []
            meta = messages[0] if messages else {}
            status = str(meta.get("status", "")).lower()

            if status != "ok" or not collection:
                if cursor == 0:
                    logger.info(
                        "No entries returned for category='%s' (status=%s).",
                        category,
                        meta.get("status", "unknown"),
                    )
                break

            total = int(meta.get("total", 0) or 0)
            count = int(meta.get("count", len(collection)) or len(collection))

            for item in collection:
                doi = str(item.get("doi", "")).strip()
                if not doi:
                    continue
                item_cat = str(item.get("category", "")).strip().lower()
                if item_cat and item_cat not in allowed_categories:
                    continue

                version = str(item.get("version", "1")).strip() or "1"
                existing = papers_by_doi.get(doi)
                if existing and _parse_version(existing.version) >= _parse_version(
                    version
                ):
                    continue

                papers_by_doi[doi] = Paper(
                    doi=doi,
                    title=_clean_text(item.get("title", "")),
                    authors=_clean_text(item.get("authors", "")),
                    date=str(item.get("date", "")).strip(),
                    category=str(item.get("category", category)).strip(),
                    abstract=_clean_text(item.get("abstract", "")),
                    version=version,
                )

            cursor += count
            if count == 0 or (total > 0 and cursor >= total):
                break

        logger.info(
            "Finished category='%s' (cumulative unique papers: %d).",
            category,
            len(papers_by_doi),
        )

    papers = sorted(
        papers_by_doi.values(), key=lambda p: (p.date, p.doi), reverse=True
    )
    return papers, start_date, end_date


def _parse_version(ver: str) -> int:
    try:
        return int(ver)
    except (ValueError, TypeError):
        return 0


def _clean_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


# ---------------------------------------------------------------------------
# Step 2: Keyword Initial Screening
# ---------------------------------------------------------------------------


def filter_papers_by_keywords(papers: List[Paper]) -> List[Paper]:
    """Filter papers whose title or abstract matches any configured keyword."""
    matched: List[Paper] = []
    for paper in papers:
        haystack = f"{paper.title}\n{paper.abstract}"
        hits = [
            label
            for label, pattern in KEYWORD_PATTERNS
            if pattern.search(haystack)
        ]
        if hits:
            paper.matched_keywords = hits
            matched.append(paper)

    # Prioritize papers with more keyword hits, then most recent date
    matched.sort(
        key=lambda p: (len(p.matched_keywords), p.date, p.doi),
        reverse=True,
    )
    return matched


# ---------------------------------------------------------------------------
# Step 3: LLM Relevance Scoring & Chinese Summarization
# ---------------------------------------------------------------------------


SYSTEM_PROMPT = """你是一位精通神经科学（Neuroscience）、单细胞与空间转录组学（Single-cell / snRNA-seq / Spatial Transcriptomics）、神经退行性疾病（如阿尔茨海默病）以及电生理/脑电（EEG / Gamma oscillation / PV interneuron）的资深科研顾问。

请根据提供的 bioRxiv 预印本标题和摘要，评估每篇论文与“神经科学 + 单细胞/空间组学 + 小胶质细胞/PV中间神经元/Gamma振荡/阿尔茨海默病/EEG”研究方向的相关性，并输出结构化中文分析。

打分标准（score，1~10 整数或一位小数）：
- 9~10 分：高度契合核心主题（如单细胞/空间转录组解析 AD、小胶质细胞、PV 中间神经元或 Gamma 振荡/EEG 机制，方法或发现极具突破性）。
- 7~8.9 分：强相关，属于目标领域重要进展或有较高参考价值的新方法/工具。
- 5~6.9 分：中等相关，涉及部分关键词但核心问题略有偏离。
- 1~4.9 分：弱相关，仅顺带提及关键词。

请严格返回一个合法 JSON 对象，格式如下（不要包含任何额外解释）：
{
  "papers": [
    {
      "doi": "原样填写输入中的 doi",
      "score": 8.5,
      "title_zh": "论文标题的准确中文翻译",
      "core_findings": "2-3 句话提炼研究背景、核心发现与科学意义（中文）",
      "tech_highlights": "1-2 句话总结关键实验技术、测序/分析方法、算法或模型亮点（中文）",
      "tags": ["标签1", "标签2"]
    }
  ]
}"""


def summarize_papers_with_llm(
    papers: List[Paper],
    api_key: str,
    base_url: str,
    model: str,
    batch_size: int = 8,
) -> List[SummarizedPaper]:
    """Call OpenAI-compatible LLM API to score and summarize papers in Chinese."""
    if not papers:
        return []

    client = OpenAI(api_key=api_key, base_url=base_url)
    paper_map = {p.doi: p for p in papers}
    results: Dict[str, SummarizedPaper] = {}

    for start in range(0, len(papers), batch_size):
        batch = papers[start : start + batch_size]
        user_payload = [
            {
                "doi": p.doi,
                "category": p.category,
                "date": p.date,
                "matched_keywords": p.matched_keywords,
                "title": p.title,
                "abstract": p.abstract[:2500],
            }
            for p in batch
        ]
        user_prompt = (
            "以下是初筛后的 bioRxiv 预印本列表，请逐篇评分并生成中文总结，严格返回 JSON：\n\n"
            + json.dumps(user_payload, ensure_ascii=False, indent=2)
        )

        logger.info(
            "Calling LLM model='%s' for batch %d-%d / %d ...",
            model,
            start + 1,
            start + len(batch),
            len(papers),
        )
        raw_content = _call_chat_completion(client, model, user_prompt)
        parsed = _extract_json_object(raw_content)

        items = parsed.get("papers", []) if isinstance(parsed, dict) else []
        for item in items:
            doi = str(item.get("doi", "")).strip()
            paper = paper_map.get(doi)
            if not paper:
                continue
            try:
                score = float(item.get("score", 5.0))
            except (TypeError, ValueError):
                score = 5.0
            score = max(1.0, min(10.0, score))

            results[doi] = SummarizedPaper(
                paper=paper,
                score=score,
                title_zh=_clean_text(item.get("title_zh")) or paper.title,
                core_findings=_clean_text(item.get("core_findings"))
                or "（暂无核心发现摘要）",
                tech_highlights=_clean_text(item.get("tech_highlights"))
                or "（暂无技术亮点说明）",
                tags=[str(t).strip() for t in (item.get("tags") or []) if str(t).strip()],
            )

    # Ensure every input paper has a fallback entry if LLM omitted any DOI
    for p in papers:
        if p.doi not in results:
            logger.warning("LLM omitted DOI=%s; adding fallback summary.", p.doi)
            results[p.doi] = SummarizedPaper(
                paper=p,
                score=5.0,
                title_zh=p.title,
                core_findings=p.abstract[:220] + ("..." if len(p.abstract) > 220 else ""),
                tech_highlights="命中关键词：" + ", ".join(p.matched_keywords),
                tags=p.matched_keywords[:3],
            )

    ranked = sorted(
        results.values(),
        key=lambda sp: (sp.score, len(sp.paper.matched_keywords), sp.paper.date),
        reverse=True,
    )
    return ranked


def _call_chat_completion(client: OpenAI, model: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        logger.warning(
            "response_format=json_object failed (%s); retrying without response_format.",
            exc,
        )
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
    content = resp.choices[0].message.content if resp.choices else ""
    return content or "{}"


def _extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    return json.loads(cleaned)


def build_mock_summaries(papers: List[Paper]) -> List[SummarizedPaper]:
    """Generate local preview summaries for dry-run when LLM_API_KEY is unset."""
    mocked: List[SummarizedPaper] = []
    for paper in papers:
        pseudo_score = min(9.5, 6.0 + 1.0 * len(paper.matched_keywords))
        snippet = paper.abstract[:200] + ("..." if len(paper.abstract) > 200 else "")
        mocked.append(
            SummarizedPaper(
                paper=paper,
                score=pseudo_score,
                title_zh="[Dry-Run 预览] " + paper.title,
                core_findings=f"[未配置 LLM_API_KEY，展示原文摘要片段] {snippet}",
                tech_highlights="命中关键词：" + "、".join(paper.matched_keywords),
                tags=paper.matched_keywords[:4],
            )
        )
    return mocked


# ---------------------------------------------------------------------------
# Step 4: Format Brief & Push to Feishu / WeCom Webhook
# ---------------------------------------------------------------------------


def score_to_stars(score: float) -> str:
    full_stars = max(1, min(5, round(score / 2.0)))
    return "⭐" * full_stars + f" ({score:.1f}/10)"


def format_report_markdown(
    summaries: List[SummarizedPaper],
    total_fetched: int,
    total_screened: int,
    start_date: str,
    end_date: str,
    top_k: int = 8,
) -> Tuple[str, str]:
    """Build report title and Markdown body."""
    today_bjt = datetime.now(BJT).strftime("%Y-%m-%d")
    title = f"🧠 神经科学与单细胞分析每日早报 | {today_bjt}"

    selected = summaries[:top_k]
    header_lines = [
        f"**检索窗口**：{start_date} ~ {end_date}（bioRxiv neuroscience / bioinformatics）",
        f"**筛选统计**：共抓取 **{total_fetched}** 篇 → 关键词初筛 **{total_screened}** 篇 → 精选推送 **{len(selected)}** 篇",
        "",
    ]

    if not selected:
        header_lines.append(
            "今日暂无符合关键词筛选条件的新预印本（注：bioRxiv 周末或节假日可能暂停更新）。"
        )
        return title, "\n".join(header_lines)

    body_lines: List[str] = list(header_lines)
    for idx, item in enumerate(selected, start=1):
        p = item.paper
        kw_str = " / ".join(p.matched_keywords)
        body_lines.extend(
            [
                "---",
                f"**{idx}. {item.title_zh}**",
                f"> *{p.title}*",
                f"- **推荐指数**：{score_to_stars(item.score)}",
                f"- **分类 / 关键词**：`{p.category}` | {kw_str}",
                f"- **核心发现**：{item.core_findings}",
                f"- **技术亮点**：{item.tech_highlights}",
                f"- **原文链接**：[bioRxiv ({p.doi})]({p.url})",
                "",
            ]
        )

    return title, "\n".join(body_lines).strip()


def detect_webhook_type(webhook_url: str, configured_type: str = "auto") -> str:
    cfg = (configured_type or "auto").strip().lower()
    if cfg in ("feishu", "lark"):
        return "feishu"
    if cfg in ("wecom", "wechat", "qiwei"):
        return "wecom"
    lower = webhook_url.lower()
    if "qyapi.weixin.qq.com" in lower:
        return "wecom"
    if "feishu.cn" in lower or "larksuite.com" in lower:
        return "feishu"
    return "feishu"


def push_to_webhook(
    webhook_url: str,
    title: str,
    markdown_body: str,
    webhook_type: str = "auto",
    session: Optional[requests.Session] = None,
) -> None:
    """Push report to Feishu or WeCom custom robot webhook."""
    http = session or build_http_session()
    target = detect_webhook_type(webhook_url, webhook_type)
    logger.info("Pushing daily brief to %s webhook ...", target)

    if target == "wecom":
        _push_wecom(http, webhook_url, title, markdown_body)
    else:
        _push_feishu(http, webhook_url, title, markdown_body)


def _push_feishu(
    http: requests.Session, webhook_url: str, title: str, markdown_body: str
) -> None:
    payload = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": "blue",
            },
            "elements": [
                {
                    "tag": "markdown",
                    "content": markdown_body,
                }
            ],
        },
    }
    resp = http.post(webhook_url, json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    code = data.get("code", data.get("StatusCode", 0))
    if code != 0:
        raise RuntimeError(f"Feishu webhook error: {data}")
    logger.info("Successfully pushed brief to Feishu.")


def _push_wecom(
    http: requests.Session, webhook_url: str, title: str, markdown_body: str
) -> None:
    # WeCom markdown limit is 4096 UTF-8 bytes per message
    full_content = f"### {title}\n\n{markdown_body}"
    chunks = _split_utf8_chunks(full_content, max_bytes=3900)
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "msgtype": "markdown",
            "markdown": {"content": chunk},
        }
        resp = http.post(webhook_url, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"WeCom webhook error (chunk {idx}): {data}")
    logger.info("Successfully pushed brief to WeCom (%d message(s)).", len(chunks))


def _split_utf8_chunks(text: str, max_bytes: int = 3900) -> List[str]:
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    chunks: List[str] = []
    current: List[str] = []
    current_bytes = 0
    for line in text.splitlines(keepends=True):
        line_bytes = len(line.encode("utf-8"))
        if current and current_bytes + line_bytes > max_bytes:
            chunks.append("".join(current).strip())
            current = [line]
            current_bytes = line_bytes
        else:
            current.append(line)
            current_bytes += line_bytes
    if current:
        chunks.append("".join(current).strip())
    return chunks


# ---------------------------------------------------------------------------
# Step 4B: Format & Send HTML Email via SMTP
# ---------------------------------------------------------------------------

SMTP_PRESETS: Dict[str, Tuple[str, int]] = {
    "qq.com": ("smtp.qq.com", 465),
    "foxmail.com": ("smtp.qq.com", 465),
    "163.com": ("smtp.163.com", 465),
    "126.com": ("smtp.126.com", 465),
    "gmail.com": ("smtp.gmail.com", 465),
    "outlook.com": ("smtp.office365.com", 587),
    "hotmail.com": ("smtp.office365.com", 587),
    "live.com": ("smtp.office365.com", 587),
}


def infer_smtp_settings(
    smtp_user: str, smtp_host: str = "", smtp_port: str = ""
) -> Tuple[str, int]:
    """Infer SMTP host and port from sender email domain when not explicitly set."""
    domain = smtp_user.split("@")[-1].strip().lower() if "@" in smtp_user else ""
    preset_host, preset_port = SMTP_PRESETS.get(domain, ("", 465))
    host = smtp_host.strip() or preset_host
    if smtp_port.strip():
        port = int(smtp_port.strip())
    elif host == "smtp.office365.com":
        port = 587
    else:
        port = preset_port
    if not host:
        raise ValueError(
            "Unable to infer SMTP_HOST from SMTP_USER; please set SMTP_HOST explicitly."
        )
    return host, port


def format_report_html(
    title: str,
    summaries: List[SummarizedPaper],
    total_fetched: int,
    total_screened: int,
    start_date: str,
    end_date: str,
    top_k: int = 8,
) -> str:
    """Build a clean, readable HTML email body."""
    selected = summaries[:top_k]
    cards: List[str] = []

    if not selected:
        cards.append(
            "<p style='color:#555;font-size:14px;'>"
            "今日暂无符合关键词筛选条件的新预印本（注：bioRxiv 周末或节假日可能暂停更新）。"
            "</p>"
        )
    else:
        for idx, item in enumerate(selected, start=1):
            p = item.paper
            kw_badges = "".join(
                f"<span style='display:inline-block;background:#eef4ff;color:#1d4ed8;"
                f"padding:2px 8px;border-radius:10px;font-size:12px;margin-right:6px;'>"
                f"{html.escape(kw)}</span>"
                for kw in p.matched_keywords
            )
            cards.append(
                f"""
                <div style="border:1px solid #e5e7eb;border-radius:10px;padding:16px 18px;margin-bottom:16px;background:#ffffff;">
                  <div style="font-size:16px;font-weight:700;color:#111827;line-height:1.45;">
                    {idx}. {html.escape(item.title_zh)}
                  </div>
                  <div style="font-size:13px;color:#6b7280;font-style:italic;margin:4px 0 10px;">
                    {html.escape(p.title)}
                  </div>
                  <div style="margin-bottom:10px;font-size:13px;color:#374151;">
                    <strong>推荐指数：</strong>{html.escape(score_to_stars(item.score))}
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <strong>分类：</strong><code>{html.escape(p.category)}</code>
                  </div>
                  <div style="margin-bottom:10px;">{kw_badges}</div>
                  <p style="margin:6px 0;font-size:14px;color:#1f2937;line-height:1.65;">
                    <strong>核心发现：</strong>{html.escape(item.core_findings)}
                  </p>
                  <p style="margin:6px 0 12px;font-size:14px;color:#1f2937;line-height:1.65;">
                    <strong>技术亮点：</strong>{html.escape(item.tech_highlights)}
                  </p>
                  <a href="{html.escape(p.url)}" target="_blank"
                     style="display:inline-block;background:#2563eb;color:#ffffff;text-decoration:none;
                            padding:6px 14px;border-radius:6px;font-size:13px;font-weight:600;">
                    阅读 bioRxiv 原文 ({html.escape(p.doi)}) →
                  </a>
                </div>
                """
            )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:20px;background:#f3f4f6;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;">
  <div style="max-width:720px;margin:0 auto;">
    <div style="background:linear-gradient(135deg,#1e3a8a,#2563eb);color:#ffffff;padding:20px 24px;border-radius:12px 12px 0 0;">
      <h1 style="margin:0;font-size:20px;line-height:1.4;">{html.escape(title)}</h1>
      <div style="margin-top:8px;font-size:13px;opacity:0.92;">
        检索窗口：{html.escape(start_date)} ~ {html.escape(end_date)}（bioRxiv neuroscience / bioinformatics）<br/>
        筛选统计：共抓取 <strong>{total_fetched}</strong> 篇 → 关键词初筛 <strong>{total_screened}</strong> 篇 → 精选推送 <strong>{len(selected)}</strong> 篇
      </div>
    </div>
    <div style="background:#f9fafb;padding:20px;border-radius:0 0 12px 12px;border:1px solid #e5e7eb;border-top:none;">
      {"".join(cards)}
      <div style="text-align:center;color:#9ca3af;font-size:12px;margin-top:12px;">
        Powered by Daily Neuroscience &amp; Single-Cell Paper Agent
      </div>
    </div>
  </div>
</body>
</html>"""


def send_email_report(
    smtp_user: str,
    smtp_pass: str,
    recipients: List[str],
    title: str,
    plain_body: str,
    html_body: str,
    smtp_host: str = "",
    smtp_port: str = "",
) -> None:
    """Send daily brief as a multipart HTML + plain-text email via SMTP."""
    host, port = infer_smtp_settings(smtp_user, smtp_host, smtp_port)
    logger.info(
        "Sending email via %s:%d to %s ...", host, port, ", ".join(recipients)
    )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = Header(title, "utf-8")
    msg["From"] = formataddr(
        (str(Header("每日科研早报 Agent", "utf-8")), smtp_user)
    )
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    context = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=30, context=context) as server:
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, recipients, msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, recipients, msg.as_string())

    logger.info("Successfully sent email brief to %d recipient(s).", len(recipients))


# ---------------------------------------------------------------------------
# CLI & Main Pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Daily Neuroscience & Single-Cell Analysis Paper Agent"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=int(os.getenv("LOOKBACK_DAYS", "").strip() or "1"),
        help="Lookback window in days for bioRxiv API (default: 1, i.e., past 24h).",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=int(os.getenv("MAX_PAPERS", "").strip() or "15"),
        help="Maximum number of screened papers sent to LLM (default: 15).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(os.getenv("TOP_K", "").strip() or "8"),
        help="Maximum number of top-ranked papers included in the report (default: 8).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=float(os.getenv("MIN_SCORE", "").strip() or "0.0"),
        help="Minimum LLM relevance score to include in the report (default: 0.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fetch, screening, and summary preview without pushing to webhook.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv()
    args = parse_args(argv)

    llm_api_key = (
        os.getenv("LLM_API_KEY", "").strip()
        or os.getenv("DEEPSEEK_API_KEY", "").strip()
    )
    llm_base_url = (
        os.getenv("LLM_BASE_URL", "").strip()
        or "https://api.deepseek.com/v1"
    )
    llm_model = os.getenv("LLM_MODEL", "").strip() or "deepseek-chat"
    webhook_url = os.getenv("WEBHOOK_URL", "").strip()
    webhook_type = os.getenv("WEBHOOK_TYPE", "").strip() or "auto"
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = os.getenv("SMTP_PORT", "").strip()
    email_to_raw = os.getenv("EMAIL_TO", "").strip() or smtp_user
    email_recipients = [
        addr.strip() for addr in re.split(r"[,;]", email_to_raw) if addr.strip()
    ]

    session = build_http_session()

    # 1. Fetch bioRxiv preprints
    papers, start_date, end_date = fetch_biorxiv_papers(
        days=args.days, categories=CATEGORIES, session=session
    )
    logger.info("Total unique papers fetched: %d", len(papers))

    # 2. Keyword screening
    screened = filter_papers_by_keywords(papers)
    logger.info("Papers matched keywords: %d", len(screened))
    candidates = screened[: args.max_papers]

    # 3. LLM relevance scoring & Chinese summary
    if candidates:
        if llm_api_key:
            summaries = summarize_papers_with_llm(
                papers=candidates,
                api_key=llm_api_key,
                base_url=llm_base_url,
                model=llm_model,
            )
            summaries = [s for s in summaries if s.score >= args.min_score]
        elif args.dry_run:
            logger.warning(
                "LLM_API_KEY is not set; generating local dry-run preview without calling LLM."
            )
            summaries = build_mock_summaries(candidates)
        else:
            logger.error("LLM_API_KEY environment variable is required.")
            return 1
    else:
        summaries = []

    # 4. Format report
    title, report_md = format_report_markdown(
        summaries=summaries,
        total_fetched=len(papers),
        total_screened=len(screened),
        start_date=start_date,
        end_date=end_date,
        top_k=args.top_k,
    )
    report_html = format_report_html(
        title=title,
        summaries=summaries,
        total_fetched=len(papers),
        total_screened=len(screened),
        start_date=start_date,
        end_date=end_date,
        top_k=args.top_k,
    )

    if args.dry_run:
        logger.info("Dry-run mode enabled; skipping webhook and email push.")
        print("\n" + "=" * 72)
        print(title)
        print("=" * 72)
        print(report_md)
        print("=" * 72 + "\n")
        return 0

    # 5. Push to configured channels (Webhook and/or Email)
    email_enabled = bool(smtp_user and smtp_pass and email_recipients)
    webhook_enabled = bool(webhook_url)

    if not webhook_enabled and not email_enabled:
        logger.error(
            "No delivery channel configured. Set WEBHOOK_URL and/or SMTP_USER + SMTP_PASS."
        )
        return 1

    if webhook_enabled:
        push_to_webhook(
            webhook_url=webhook_url,
            title=title,
            markdown_body=report_md,
            webhook_type=webhook_type,
            session=session,
        )

    if email_enabled:
        send_email_report(
            smtp_user=smtp_user,
            smtp_pass=smtp_pass,
            recipients=email_recipients,
            title=title,
            plain_body=report_md,
            html_body=report_html,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
