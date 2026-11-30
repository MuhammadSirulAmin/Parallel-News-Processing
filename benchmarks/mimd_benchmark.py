
import os
import sys
import time
import statistics
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sentiment.sentiment_analyzer import (
    load_sentiment_model,
    predict_sentiment
)

DATA_DIR = ROOT / "data/benchmark"
OUTPUT_DIR = ROOT / "data/processed"
RESULT_PATH = ROOT / "outputs/mimd_scalability.csv"

SIZES = [100, 250, 500]
WORKERS = 2
REPEATS = 5

classifier = None
worker_barrier = None


def initialize_worker(barrier):
    global classifier, worker_barrier

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    worker_barrier = barrier

    print(
        f"Worker PID {os.getpid()} | "
        f"Intra-op: {torch.get_num_threads()} | "
        f"Inter-op: {torch.get_num_interop_threads()}",
        flush=True
    )

    classifier = load_sentiment_model()


def process_text(text):
    global classifier
    return predict_sentiment(classifier, text)


def warmup_worker(text):
    global classifier, worker_barrier

    predict_sentiment(classifier, text)
    worker_barrier.wait(timeout=120)

    return os.getpid()


def benchmark_mimd(size):
    input_path = DATA_DIR / f"news_{size}.csv"

    df = pd.read_csv(input_path)
    texts = df["text"].fillna("").astype(str).tolist()

    if len(texts) < WORKERS:
        raise ValueError("Jumlah teks harus minimal sebanyak jumlah worker.")

    print(f"\n{'=' * 50}")
    print(f"=== MIMD: {size} BERITA ===")
    print("Jumlah worker:", WORKERS)

    barrier = get_context("spawn").Barrier(WORKERS)

    startup_start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=WORKERS,
        initializer=initialize_worker,
        initargs=(barrier,)
    ) as executor:

        warmup_futures = [
            executor.submit(warmup_worker, texts[i])
            for i in range(WORKERS)
        ]

        worker_pids = [
            future.result(timeout=180)
            for future in warmup_futures
        ]

        if len(set(worker_pids)) != WORKERS:
            raise RuntimeError(
                "Warm-up gagal: worker tidak berbeda."
            )

        startup_time = time.perf_counter() - startup_start

        print("PID worker:", worker_pids)
        print("VALIDASI: kedua worker berhasil melakukan warm-up.")
        print(f"Startup dan warm-up: {startup_time:.4f} detik")

        runtimes = []
        final_results = None

        for run in range(1, REPEATS + 1):
            start = time.perf_counter()

            results = list(
                executor.map(process_text, texts, chunksize=1)
            )

            elapsed = time.perf_counter() - start
            runtimes.append(elapsed)

            if run == 1:
                final_results = results

            print(f"Run {run}: {elapsed:.4f} detik")

    result_df = pd.DataFrame(final_results)
    output_df = pd.concat([df, result_df], axis=1)

    output_path = (
        OUTPUT_DIR / f"news_sentiment_mimd_{size}.csv"
    )

    output_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    median_time = statistics.median(runtimes)
    mean_time = statistics.mean(runtimes)
    throughput = len(texts) / median_time

    print(f"Median: {median_time:.4f} detik")
    print(f"Rata-rata: {mean_time:.4f} detik")
    print(f"Throughput: {throughput:.2f} berita/detik")
    print("Output:", output_path)

    return {
        "method": "MIMD",
        "data_size": size,
        "workers": WORKERS,
        "median_time": median_time,
        "mean_time": mean_time,
        "throughput": throughput,
        "startup_time": startup_time
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    benchmark_results = []

    for size in SIZES:
        result = benchmark_mimd(size)
        benchmark_results.append(result)

    result_df = pd.DataFrame(benchmark_results)

    result_df.to_csv(
        RESULT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== HASIL AKHIR MIMD ===")
    print(result_df.to_string(index=False))
    print("\nFile hasil:", RESULT_PATH)


if __name__ == "__main__":
    main()
