import os
import time
import multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import psutil

from .sentiment_analyzer import load_sentiment_model, predict_sentiment


def process_sisd(articles, classifier):
    process = psutil.Process()
    results = []

    start_time = time.perf_counter()

    for article in articles:
        text = (
            article.get("title", "") + ". " +
            article.get("summary", "")
        )

        start = time.perf_counter()
        prediction = predict_sentiment(classifier, text)
        latency = time.perf_counter() - start

        result = dict(article)
        result.update(prediction)
        result["latency_seconds"] = latency
        result["worker_pid"] = os.getpid()

        results.append(result)

    total_time = time.perf_counter() - start_time

    return {
        "mode": "SISD",
        "total": len(results),
        "results": results,
        "metrics": {
            "inference_time": round(total_time, 4),
            "average_latency": round(
                sum(x["latency_seconds"] for x in results) / len(results), 4
            ) if results else 0,
            "throughput": round(len(results) / total_time, 4)
            if total_time > 0 else 0,
            "ram_mb": round(process.memory_info().rss / (1024 ** 2), 2),
            "workers": 1
        }
    }


classifier = None


def init_worker(ready_queue, warmup_text):
    global classifier

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    load_start = time.perf_counter()
    classifier = load_sentiment_model()
    load_time = time.perf_counter() - load_start

    warmup_start = time.perf_counter()
    predict_sentiment(classifier, warmup_text)
    warmup_time = time.perf_counter() - warmup_start

    ready_queue.put({
        "pid": os.getpid(),
        "load_time": load_time,
        "warmup_time": warmup_time
    })


def predict_worker(article):
    text = (
        article.get("title", "") + ". " +
        article.get("summary", "")
    )

    start = time.perf_counter()
    prediction = predict_sentiment(classifier, text)
    latency = time.perf_counter() - start

    result = dict(article)
    result.update(prediction)
    result["latency_seconds"] = latency
    result["worker_pid"] = os.getpid()

    return result


def process_mimd(articles, num_workers=2):
    if not articles:
        return {
            "mode": "MIMD",
            "total": 0,
            "results": [],
            "metrics": {
                "inference_time": 0,
                "average_latency": 0,
                "throughput": 0,
                "ram_mb": 0,
                "workers": num_workers,
                "worker_ready_time": 0
            }
        }

    ctx = mp.get_context("spawn")
    ready_queue = ctx.Queue()
    parent = psutil.Process()

    pool_start = time.perf_counter()

    with ctx.Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(ready_queue, articles[0].get("title", ""))
    ) as pool:

        worker_info = [
            ready_queue.get()
            for _ in range(num_workers)
        ]

        worker_ready_time = time.perf_counter() - pool_start

        inference_start = time.perf_counter()
        results = pool.map(predict_worker, articles, chunksize=1)
        inference_time = time.perf_counter() - inference_start

        worker_processes = parent.children(recursive=True)
        parent_ram_mb = parent.memory_info().rss / (1024 ** 2)
        worker_ram_mb = [
            process.memory_info().rss / (1024 ** 2)
            for process in worker_processes
            if process.is_running()
        ]
        total_worker_ram_mb = sum(worker_ram_mb)
        total_ram = parent_ram_mb + total_worker_ram_mb

    average_latency = sum(
        x["latency_seconds"] for x in results
    ) / len(results)

    return {
        "mode": "MIMD",
        "total": len(results),
        "results": results,
        "metrics": {
            "inference_time": round(inference_time, 4),
            "average_latency": round(average_latency, 4),
            "throughput": round(len(results) / inference_time, 4)
            if inference_time > 0 else 0,
            "ram_mb": round(total_ram, 2),
            "ram_parent_mb": round(parent_ram_mb, 2),
            "ram_workers_mb": round(total_worker_ram_mb, 2),
            "ram_per_worker_mb": [
                round(ram, 2) for ram in worker_ram_mb
            ],
            "workers": num_workers,
            "worker_ready_time": round(worker_ready_time, 4)
        }
    }
