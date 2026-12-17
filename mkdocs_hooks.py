"""MkDocs build hooks for the website.

MkDocs only lists the pages it renders from Markdown in ``sitemap.xml``. The home page
and ``/oakbox/`` are hand-written HTML that MkDocs copies as static files, so they would
be missing from it. After the build, this adds every static ``index.html`` to the sitemap.
"""
import gzip
from datetime import date
from pathlib import Path


def on_post_build(config, **kwargs):
    site_dir = Path(config["site_dir"])
    docs_dir = Path(config["docs_dir"])
    site_url = (config.get("site_url") or "").rstrip("/")
    sitemap = site_dir / "sitemap.xml"
    if not site_url or not sitemap.exists():
        return

    xml = sitemap.read_text(encoding="utf-8")
    today = date.today().isoformat()
    entries = []
    for page in sorted(docs_dir.rglob("index.html")):
        folder = page.parent.relative_to(docs_dir).as_posix()
        loc = f"{site_url}/" if folder == "." else f"{site_url}/{folder}/"
        if f"<loc>{loc}</loc>" in xml:
            continue
        entries.append(
            f"    <url>\n         <loc>{loc}</loc>\n         <lastmod>{today}</lastmod>\n    </url>\n"
        )
    if not entries:
        return

    xml = xml.replace("</urlset>", "".join(entries) + "</urlset>")
    sitemap.write_text(xml, encoding="utf-8")
    gz = site_dir / "sitemap.xml.gz"
    if gz.exists():
        with gzip.open(gz, "wb") as f:
            f.write(xml.encode("utf-8"))
