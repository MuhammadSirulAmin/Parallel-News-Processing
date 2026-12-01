
import asyncio
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from services.rss_service import fetch_rss
from src.sentiment.sentiment_analyzer import load_sentiment_model
from src.sentiment.realtime_processor import process_sisd, process_mimd


RSS_URL = "https://www.antaranews.com/rss/terkini"

REFRESH_INTERVAL = 60
MAX_NEWS = 100

templates = Jinja2Templates(directory="templates")

classifier = None
model_lock = threading.Lock()

# Cache data aplikasi
raw_articles = []
cached_results = {}

news_state = {
    "status": "initializing",
    "articles": [],
    "total": 0,
    "positive": 0,
    "negative": 0,
    "neutral": 0,
    "last_checked": None,
    "last_updated": None,
    "refresh_in_progress": False,
    "new_articles": 0,
    "error": None
}


def current_time():
    return datetime.now(timezone.utc).astimezone().isoformat()


def get_model():
    global classifier

    if classifier is None:
        with model_lock:
            if classifier is None:
                print("Memuat model BERT...")
                classifier = load_sentiment_model()
                print("Model BERT berhasil dimuat.")

    return classifier


def get_article_key(article):
    return article.get("link") or article.get("title", "")


def calculate_sentiment_counts(articles):
    return {
        "positive": sum(
            article.get("sentiment") == "positif"
            for article in articles
        ),
        "negative": sum(
            article.get("sentiment") == "negatif"
            for article in articles
        ),
        "neutral": sum(
            article.get("sentiment") == "netral"
            for article in articles
        )
    }


def perform_refresh(previous_results):
    """
    Mengambil RSS dan hanya mengklasifikasikan berita baru.
    Fungsi ini dijalankan di thread terpisah.
    """
    articles = fetch_rss(RSS_URL)

    new_articles = [
        article for article in articles
        if get_article_key(article) not in previous_results
    ]

    updated_results = dict(previous_results)
    processing_metrics = None

    if new_articles:
        print(f"{len(new_articles)} berita baru ditemukan.")

        result = process_sisd(
            new_articles,
            get_model()
        )

        processing_metrics = result["metrics"]

        for article_result in result["results"]:
            key = get_article_key(article_result)
            updated_results[key] = article_result

    display_articles = []

    for article in articles:
        key = get_article_key(article)
        cached = updated_results.get(key)

        if cached:
            display_articles.append({
                **cached,
                **article
            })

    display_articles = display_articles[:MAX_NEWS]

    return {
        "raw_articles": articles,
        "cached_results": updated_results,
        "display_articles": display_articles,
        "new_count": len(new_articles),
        "processing_metrics": processing_metrics
    }


async def refresh_once():
    global raw_articles, cached_results

    if news_state["refresh_in_progress"]:
        return

    news_state["refresh_in_progress"] = True

    try:
        result = await asyncio.to_thread(
            perform_refresh,
            dict(cached_results)
        )

        raw_articles = result["raw_articles"]
        cached_results = result["cached_results"]

        articles = result["display_articles"]
        counts = calculate_sentiment_counts(articles)

        news_state.update({
            "status": "running",
            "articles": articles,
            "total": len(articles),
            **counts,
            "last_checked": current_time(),
            "refresh_in_progress": False,
            "new_articles": result["new_count"],
            "error": None
        })

        if result["new_count"] > 0 or news_state["last_updated"] is None:
            news_state["last_updated"] = current_time()

        if result["new_count"] > 0:
            print(
                f"Refresh selesai: {result['new_count']} berita baru."
            )
        else:
            print("Refresh selesai: tidak ada berita baru.")

    except Exception as error:
        print(f"RSS refresh error: {error}")

        news_state.update({
            "status": "running" if news_state["articles"] else "error",
            "last_checked": current_time(),
            "refresh_in_progress": False,
            "error": str(error)
        })


async def refresh_loop():
    while True:
        await refresh_once()
        await asyncio.sleep(REFRESH_INTERVAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    refresh_task = asyncio.create_task(refresh_loop())

    yield

    refresh_task.cancel()

    try:
        await refresh_task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="Parallel News Processing",
    lifespan=lifespan
)


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


@app.get("/api/status")
def api_status():
    return {
        "status": news_state["status"],
        "last_checked": news_state["last_checked"],
        "last_updated": news_state["last_updated"],
        "refresh_interval_seconds": REFRESH_INTERVAL,
        "refresh_in_progress": news_state["refresh_in_progress"],
        "error": news_state["error"]
    }


@app.get("/api/news")
def get_news():
    return {
        "mode": "SISD",
        "status": news_state["status"],
        "total": news_state["total"],
        "results": news_state["articles"],
        "positive": news_state["positive"],
        "negative": news_state["negative"],
        "neutral": news_state["neutral"],
        "last_checked": news_state["last_checked"],
        "last_updated": news_state["last_updated"],
        "refresh_interval_seconds": REFRESH_INTERVAL,
        "refresh_in_progress": news_state["refresh_in_progress"],
        "new_articles": news_state["new_articles"],
        "error": news_state["error"]
    }

@app.post("/api/refresh")
async def trigger_refresh():
    if news_state["refresh_in_progress"]:
        return {
            "status": "already_running",
            "message": "Pembaruan sedang berlangsung."
        }

    asyncio.create_task(refresh_once())

    return {
        "status": "started",
        "message": "Pembaruan dimulai."
    }

@app.get("/api/process/{mode}")
def process_news(mode: str):
    try:
        selected_mode = mode.lower()

        if selected_mode not in ["sisd", "mimd"]:
            return {"error": "Mode harus SISD atau MIMD."}

        articles = list(raw_articles)

        if not articles:
            return {
                "error": "Berita belum tersedia. Tunggu proses RSS selesai."
            }

        if selected_mode == "sisd":
            result = process_sisd(
                articles,
                get_model()
            )
        else:
            result = process_mimd(
                articles,
                num_workers=2
            )

        counts = calculate_sentiment_counts(result["results"])
        result.update(counts)

        return result

    except Exception as error:
        return {"error": str(error)}


@app.get("/api/compare")
def compare_sisd_mimd():
    try:
        articles = list(raw_articles)

        if not articles:
            return {
                "error": "Berita belum tersedia. Tunggu proses RSS selesai."
            }

        print("Menjalankan perbandingan SISD dan MIMD...")

        sisd_result = process_sisd(
            articles,
            get_model()
        )

        mimd_result = process_mimd(
            articles,
            num_workers=2
        )

        return {
            "total_articles": len(articles),
            "sisd": sisd_result,
            "mimd": mimd_result
        }

    except Exception as error:
        return {"error": str(error)}
