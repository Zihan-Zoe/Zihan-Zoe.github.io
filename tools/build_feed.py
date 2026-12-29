#!/usr/bin/env python3
"""Generate RSS 2.0 feeds (blog/feed.xml and blog/feed.zh.xml) from blog/posts.json.

Usage:
    python tools/build_feed.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

SITE = "https://zihan-zoe.github.io"
ROOT = Path(__file__).resolve().parent.parent
POSTS_JSON = ROOT / "blog" / "posts.json"


def _rfc822(date_str: str, idx: int) -> str:
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d").replace(hour=12, minute=max(0, 59 - idx), tzinfo=timezone.utc)
    except ValueError:
        dt = datetime.now(timezone.utc)
    return format_datetime(dt)


def _pick(val, lang: str) -> str:
    if isinstance(val, dict):
        return str(val.get(lang) or val.get("en") or val.get("zh") or "")
    return str(val or "")


def build_feed(posts: list[dict], lang: str, filename: str) -> str:
    is_zh = lang == "zh"
    feed_url = f"{SITE}/blog/{filename}"
    blog_url = f"{SITE}/blog/" + ("?lang=zh" if is_zh else "")
    title = "Zihan Jin · 博客与研究笔记 (AI × 脑科学)" if is_zh else "Zihan Jin · Blog & Research Notes (AI × Brain)"
    desc = (
        "关于物理世界模型、计算神经科学、神经接口与智能体系统的中英双语技术笔记与实验复盘。"
        if is_zh
        else "Bilingual research notes and experimental essays on physical world models, computational neuroscience, neural interfaces, and agentic systems."
    )
    rss_lang = "zh-CN" if is_zh else "en-US"
    now_rfc = format_datetime(datetime.now(timezone.utc))

    items = []
    for idx, p in enumerate(posts):
        slug = p["slug"]
        link = f"{SITE}/blog/post.html?slug={slug}" + ("&lang=zh" if is_zh else "")
        item_title = _pick(p.get("title"), lang)
        subtitle = _pick(p.get("subtitle"), lang)
        summary = _pick(p.get("summary"), lang)
        full_desc = f"{subtitle} — {summary}" if subtitle else summary
        pub_date = _rfc822(p.get("date", ""), idx)
        tags = (p.get("tags") or {}).get(lang, []) if isinstance(p.get("tags"), dict) else []
        cats_xml = "".join(f"\n      <category>{escape(str(t))}</category>" for t in tags)
        items.append(
            f"""    <item>
      <title>{escape(item_title)}</title>
      <link>{escape(link)}</link>
      <guid isPermaLink="true">{escape(link)}</guid>
      <pubDate>{pub_date}</pubDate>
      <description>{escape(full_desc)}</description>{cats_xml}
    </item>"""
        )

    items_block = "\n".join(items)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>{escape(title)}</title>
    <link>{escape(blog_url)}</link>
    <description>{escape(desc)}</description>
    <language>{rss_lang}</language>
    <lastBuildDate>{now_rfc}</lastBuildDate>
    <atom:link href="{escape(feed_url)}" rel="self" type="application/rss+xml"/>
{items_block}
  </channel>
</rss>
"""


def main() -> None:
    posts = json.loads(POSTS_JSON.read_text(encoding="utf-8"))
    for lang, fname in (("en", "feed.xml"), ("zh", "feed.zh.xml")):
        xml = build_feed(posts, lang, fname)
        out = ROOT / "blog" / fname
        out.write_text(xml, encoding="utf-8")
        print(f"Wrote {out.relative_to(ROOT)} ({len(posts)} items)")


if __name__ == "__main__":
    main()
