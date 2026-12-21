"""
Tests for animelore/scraper.py
"""
from animelore.scraper import (
    extract_markdown,
    filter_article_urls,
    is_article_url,
    parse_sitemap_index,
    parse_sitemap_urls,
)


def test_parse_sitemap_index_filters_ns0():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <sitemap><loc>https://example.com/sitemap-NS_0.xml</loc></sitemap>
        <sitemap><loc>https://example.com/sitemap-NS_1.xml</loc></sitemap>
    </sitemapindex>
    """
    assert parse_sitemap_index(xml) == ["https://example.com/sitemap-NS_0.xml"]


def test_parse_sitemap_urls():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <url><loc>https://example.com/wiki/Page_1</loc></url>
        <url><loc>https://example.com/wiki/Page_2</loc></url>
    </urlset>
    """
    assert parse_sitemap_urls(xml) == [
        "https://example.com/wiki/Page_1",
        "https://example.com/wiki/Page_2",
    ]


def test_article_url_filtering():
    urls = [
        "https://example.com/wiki/Page_1",
        "https://example.com/wiki/File:Image.png",
        "https://example.com/wiki/User:Someone",
        "https://example.com/wiki/Page_2?action=edit",
        "https://example.com/wiki/Page_3?oldid=123",
    ]
    assert filter_article_urls(urls) == ["https://example.com/wiki/Page_1"]
    assert is_article_url("https://example.com/wiki/Page_1")
    assert not is_article_url("https://example.com/wiki/File:Image.png")


def test_extract_markdown_strips_boilerplate():
    html = """
    <html>
      <body>
        <div class="mw-parser-output">
          <header>Header</header>
          <p>Main content.</p>
          <aside>Ad</aside>
        </div>
      </body>
    </html>
    """
    markdown = extract_markdown(html)
    assert "Main content." in markdown
    assert "Header" not in markdown
    assert "Ad" not in markdown


def test_expanded_url_filtering():
    urls = [
        "https://example.com/wiki/Monkey_D._Luffy",
        "https://example.com/wiki/File%3ALuffy.png",
        "https://example.com/wiki/Blog:Update",
        "https://example.com/wiki/Module:Helper",
        "https://example.com/wiki/Monkey_D._Luffy/Gallery",
        "https://example.com/wiki/Monkey_D._Luffy/Quotes",
    ]
    assert filter_article_urls(urls) == ["https://example.com/wiki/Monkey_D._Luffy"]


def test_extract_infobox_and_article():
    from animelore.scraper import extract_article, extract_infobox

    html = """
    <html>
      <body>
        <aside class="portable-infobox">
          <h2 class="pi-title">Monkey D. Luffy</h2>
          <div class="pi-data">
            <h3 class="pi-data-label">Epithet</h3>
            <div class="pi-data-value">"Straw Hat" Luffy<sup>[1]</sup></div>
          </div>
          <div class="pi-data">
            <h3 class="pi-data-label">Affiliations</h3>
            <div class="pi-data-value"><ul><li>Straw Hat Pirates</li><li>Straw Hat Grand Fleet</li></ul></div>
          </div>
        </aside>
        <div class="mw-parser-output">
          <p>Luffy wants to be King of the Pirates.</p>
        </div>
      </body>
    </html>
    """
    infobox = extract_infobox(html)
    assert infobox["affiliations"] == ["Straw Hat Pirates", "Straw Hat Grand Fleet"]
    assert infobox["epithet"] == ['"Straw Hat" Luffy']

    article = extract_article(html, url="https://onepiece.fandom.com/wiki/Monkey_D._Luffy")
    assert article.title == "Monkey D. Luffy"
    assert "Straw Hat\" Luffy" in article.aliases[0] or "Straw Hat" in article.aliases[0]
    assert "King of the Pirates" in article.markdown


def test_chunk_markdown_with_sections_and_overlap():
    from animelore.scraper import chunk_markdown

    md = (
        "# History\n\n"
        + "\n\n".join(f"Paragraph {i}. " + ("Luffy sails across the Grand Line. " * 12) for i in range(4))
        + "\n\n## Abilities\n\nLuffy uses Gear Fifth."
    )
    chunks = chunk_markdown(md, max_tokens=150, overlap_tokens=30, article_title="Luffy")
    assert len(chunks) >= 3
    assert all(c.text.startswith("[Article: Luffy | Section:") for c in chunks)
    assert any(c.section == "Abilities" for c in chunks)


def test_scraper_gzip_and_retry():
    import gzip
    from unittest.mock import MagicMock, patch

    from animelore.scraper import FandomSitemapScraper

    xml_gz = gzip.compress(
        b"""<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <url><loc>https://example.com/wiki/Saitama</loc></url>
        </urlset>"""
    )

    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0"}, content=b"")
    resp_ok = MagicMock(status_code=200, headers={}, content=xml_gz)
    resp_ok.raise_for_status.return_value = None

    session = MagicMock()
    session.get.side_effect = [resp_429, resp_ok]

    scraper = FandomSitemapScraper(request_delay=0.0, max_retries=2, backoff_factor=0.01, session=session)
    with patch("animelore.scraper.time.sleep"):
        text = scraper._get("https://example.com/sitemap-NS_0.xml.gz")
    assert "Saitama" in text
    assert session.get.call_count == 2
