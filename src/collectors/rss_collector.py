import re
import html
from html.parser import HTMLParser
from pathlib import Path

import feedparser
import pandas as pd


RSS_URL = "https://www.antaranews.com/rss/terkini.xml"
OUTPUT_PATH = Path("data/raw/rss_news.csv")


class HTMLTextExtractor(HTMLParser):
    """Mengubah HTML menjadi teks biasa."""

    def __init__(self):
        super().__init__()
        self.text_parts = []

    def handle_data(self, data):
        self.text_parts.append(data)

    def get_text(self):
        return " ".join(self.text_parts)


def clean_html(raw_html):
    """Membersihkan tag HTML dan karakter khusus."""
    parser = HTMLTextExtractor()
    parser.feed(raw_html or "")

    text = " ".join(parser.text_parts)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def collect_rss():
    print("Mengambil berita dari RSS ANTARA...")

    feed = feedparser.parse(RSS_URL)

    if feed.get("bozo") and not feed.entries:
        raise RuntimeError(
            f"Gagal membaca RSS: {feed.get('bozo_exception')}"
        )

    if not feed.entries:
        raise RuntimeError("RSS tidak menghasilkan berita.")

    records = []

    for entry in feed.entries:
        title = clean_html(entry.get("title", ""))
        summary = clean_html(entry.get("summary", ""))

        link = entry.get("link", "").strip()

        if not title or not link:
            continue

        records.append({
            "id": link.rstrip("/").split("/")[-1],
            "title": title,
            "summary": summary,
            "published": entry.get("published", ""),
            "link": link,
            "source": "ANTARA",
            "text": f"{title}. {summary}".strip()
        })

    df = pd.DataFrame(records)

    before = len(df)
    df = df.drop_duplicates(subset=["link"], keep="first")
    df = df.reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\nPengambilan RSS selesai.")
    print(f"Jumlah berita awal : {before}")
    print(f"Jumlah berita unik : {len(df)}")
    print(f"File tersimpan     : {OUTPUT_PATH.resolve()}")

    print("\nContoh hasil:")
    for _, row in df.head(3).iterrows():
        print(f"\nJudul     : {row['title']}")
        print(f"Ringkasan : {row['summary'][:200]}")
        print(f"Teks      : {row['text'][:250]}")

    return df


if __name__ == "__main__":
    collect_rss()
