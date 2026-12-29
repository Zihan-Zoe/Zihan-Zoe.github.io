# zihan-zoe.github.io

- **Blog:** https://zihan-zoe.github.io/blog/ (bilingual EN/ZH research blog with Markdown + KaTeX reader at `blog/post.html?slug=<slug>`)
- **Contact card:** https://zihan-zoe.github.io/card/ (QR: `qr/card.png` for screens, `qr/card.svg` for print; uses illustrated IP avatar and `card/zihan-jin.vcf`)
- **Videos:** `https://zihan-zoe.github.io/v/<slug>/` (player with captions; `video.mp4`, `captions.en.vtt`, `poster.jpg`)
- **Posters:** `https://zihan-zoe.github.io/p/<slug>/poster.pdf` (kept next to the paper's redirect page)
- **Papers:** one stable address and one QR code per paper: `https://zihan-zoe.github.io/p/<slug>/` → `qr/<slug>.png`

## Add a paper, or move one (e.g. OpenReview → arXiv)

1. Edit `papers.json`.
2. `pip install segno && python tools/build.py`
3. Commit and push.

The QR code encodes only the stable address, so changing a paper's `url` never changes its QR code.

## Publish a new bilingual blog post

1. Add Markdown files `blog/posts/<slug>.en.md` and `blog/posts/<slug>.zh.md` (supports GitHub-Flavored Markdown, figures, tables, and KaTeX LaTeX math).
2. Add an entry for `<slug>` to `blog/posts.json`.
3. Regenerate RSS feeds: `python tools/build_feed.py` (updates `blog/feed.xml` and `blog/feed.zh.xml`).
4. Commit and push.
