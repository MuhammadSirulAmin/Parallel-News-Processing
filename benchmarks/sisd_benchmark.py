
import sys
import time
import statistics
from pathlib import Path

import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sentiment.sentiment_analyzer import (
    load_sentiment_model,
    predict_sentiment
)

DATA_DIR = ROOT / "data/benchmark"
OUTPUT_DIR = ROOT / "outputs"

SIZES = [100, 250, 500]
REPEATS = 5


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    print("Memuat model sentiment...")
    load_start = time.perf_counter()
    classifier = load_sentiment_model()
    model_load_time = time.perf_counter() - load_start

    print(f"Waktu loading model: {model_load_time:.4f} detik")

    benchmark_results = []

    for size in SIZES:
        input_path = DATA_DIR / f"news_{size}.csv"
        df = pd.read_csv(input_path)
        texts = df["text"].fillna("").astype(str).tolist()

        print(f"\n=== SISD: {size} BERITA ===")

        # Warm-up tidak dihitung dalam waktu benchmark.
        predict_sentiment(classifier, texts[0])

        runtimes = []
        final_results = None

        for run in range(1, REPEATS + 1):
            start = time.perf_counter()

            results = [
                predict_sentiment(classifier, text)
                for text in texts
            ]

            elapsed = time.perf_counter() - start
            runtimes.append(elapsed)

            if run == 1:
                final_results = results

            print(f"Run {run}: {elapsed:.4f} detik")

        median_time = statistics.median(runtimes)
        mean_time = statistics.mean(runtimes)

        result_df = pd.DataFrame(final_results)
        output_df = pd.concat([df, result_df], axis=1)

        output_path = (
            ROOT / "data/processed" /
            f"news_sentiment_sisd_{size}.csv"
        )

        output_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        throughput = len(texts) / median_time

        benchmark_results.append({
            "method": "SISD",
            "data_size": size,
            "workers": 1,
            "median_time": median_time,
            "mean_time": mean_time,
            "throughput": throughput
        })

        print(f"Median: {median_time:.4f} detik")
        print(f"Throughput: {throughput:.2f} berita/detik")

    OUTPUT_DIR.mkdir(exist_ok=True)

    result_path = OUTPUT_DIR / "sisd_scalability.csv"

    pd.DataFrame(benchmark_results).to_csv(
        result_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== HASIL AKHIR SISD ===")
    print(pd.DataFrame(benchmark_results).to_string(index=False))
    print("\nFile hasil:", result_path)


if __name__ == "__main__":
    main()
