
import time
import pandas as pd
import psutil

from pathlib import Path
from transformers import pipeline

MODEL_NAME = "dwili/bert-bahasa-sentimen-berita"
INPUT_PATH = "data/benchmark/news_500.csv"
OUTPUT_PATH = "outputs/realtime_sisd_500.csv"

LABEL_MAPPING = {
    "LABEL_0": "negatif",
    "LABEL_1": "netral",
    "LABEL_2": "positif"
}


def main():
    process = psutil.Process()

    print("=" * 55)
    print("REAL-TIME SISD - BASELINE INFERENCE")
    print("=" * 55)

    df = pd.read_csv(INPUT_PATH)

    if df.empty or "text" not in df.columns:
        raise ValueError("Dataset kosong atau kolom text tidak ditemukan.")

    print(f"Jumlah berita: {len(df)}")

    # Load model
    load_start = time.perf_counter()

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1
    )

    load_time = time.perf_counter() - load_start

    print(f"Model loading time: {load_time:.4f} detik")

    # Warm-up, tidak dimasukkan ke pengukuran
    classifier(
        str(df.iloc[0]["text"]),
        truncation=True,
        max_length=512
    )

    results = []

    total_start = time.perf_counter()

    # SISD: proses berita satu per satu
    for _, row in df.iterrows():

        start = time.perf_counter()

        prediction = classifier(
            str(row["text"]),
            truncation=True,
            max_length=512
        )[0]

        latency = time.perf_counter() - start

        results.append({
            "title": row.get("title", ""),
            "text": row["text"],
            "label": prediction["label"],
            "sentiment": LABEL_MAPPING.get(
                prediction["label"],
                "tidak_diketahui"
            ),
            "confidence": float(prediction["score"]),
            "latency_seconds": latency
        })

    total_time = time.perf_counter() - total_start

    result_df = pd.DataFrame(results)

    Path("outputs").mkdir(exist_ok=True)

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # Metrics
    avg_latency = result_df["latency_seconds"].mean()
    throughput = len(result_df) / total_time
    memory_mb = process.memory_info().rss / (1024 ** 2)

    print("\n========== SISD RESULTS ==========")
    print(f"Total berita       : {len(result_df)}")
    print(f"Model loading      : {load_time:.4f} detik")
    print(f"Total inference    : {total_time:.4f} detik")
    print(f"Average latency    : {avg_latency:.4f} detik")
    print(f"Throughput         : {throughput:.4f} berita/detik")
    print(f"RAM process        : {memory_mb:.2f} MB")

    print("\nDistribusi sentimen:")
    print(result_df["sentiment"].value_counts())

    print(f"\nHasil disimpan: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
