
import feedparser
import requests
from bs4 import BeautifulSoup


def fetch_rss(rss_url):
    response = requests.get(
        rss_url,
        timeout=(3, 8),
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()

    feed = feedparser.parse(response.content)

    articles = []

    for entry in feed.entries:
        content = ""

        if hasattr(entry, "content") and entry.content:
            content = entry.content[0].get("value", "")

        if not content:
            content = entry.get("summary", "")

        soup = BeautifulSoup(content, "html.parser")
        clean_content = soup.get_text(" ", strip=True)

        articles.append({
            "title": entry.get("title", ""),
            "link": entry.get("link", ""),
            "published": entry.get("published", ""),
            "summary": clean_content,
            "source": feed.feed.get("title", "Unknown")
        })

    return articles
