
import os

# Batasi thread sebelum mengimpor Transformers/PyTorch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import multiprocessing as mp
from pathlib import Path

import pandas as pd
import psutil
import torch
from transformers import pipeline


MODEL_NAME = "dwili/bert-bahasa-sentimen-berita"
INPUT_PATH = os.getenv(
    "INPUT_PATH",
    "data/processed/news_preprocessed.csv"
)

OUTPUT_PATH = os.getenv(
    "OUTPUT_PATH",
    "outputs/realtime_mimd_50.csv"
)
NUM_WORKERS = 2

LABEL_MAPPING = {
    "LABEL_0": "negatif",
    "LABEL_1": "netral",
    "LABEL_2": "positif"
}

classifier = None


def init_worker(ready_queue, warmup_text):
    global classifier

    # Batasi penggunaan thread pada setiap worker
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    load_start = time.perf_counter()

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1
    )

    load_time = time.perf_counter() - load_start

    # Setiap worker melakukan warm-up sendiri
    warmup_start = time.perf_counter()

    classifier(
        str(warmup_text),
        truncation=True,
        max_length=512
    )

    warmup_time = time.perf_counter() - warmup_start

    ready_queue.put({
        "pid": os.getpid(),
        "load_time": load_time,
        "warmup_time": warmup_time,
        "intra_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads()
    })


def predict_news(item):
    title, text = item

    start = time.perf_counter()

    prediction = classifier(
        str(text),
        truncation=True,
        max_length=512
    )[0]

    latency = time.perf_counter() - start

    return {
        "title": title,
        "text": text,
        "label": prediction["label"],
        "sentiment": LABEL_MAPPING.get(
            prediction["label"],
            "tidak_diketahui"
        ),
        "confidence": float(prediction["score"]),
        "latency_seconds": latency,
        "worker_pid": os.getpid()
    }


def main():
    print("=" * 55)
    print("REAL-TIME MIMD - BASELINE INFERENCE")
    print("=" * 55)

    df = pd.read_csv(INPUT_PATH)

    if df.empty or "text" not in df.columns:
        raise ValueError("Dataset kosong atau kolom text tidak ditemukan.")

    items = list(zip(
        df.get("title", pd.Series([""] * len(df))).fillna(""),
        df["text"].fillna("").astype(str)
    ))

    print("Jumlah berita:", len(items))
    print("Jumlah worker:", NUM_WORKERS)

    ctx = mp.get_context("spawn")
    ready_queue = ctx.Queue()
    process = psutil.Process()

    pool_start = time.perf_counter()

    with ctx.Pool(
        processes=NUM_WORKERS,
        initializer=init_worker,
        initargs=(ready_queue, items[0][1])
    ) as pool:

        # Tunggu setiap worker selesai memuat model dan warm-up
        worker_info = [
            ready_queue.get()
            for _ in range(NUM_WORKERS)
        ]

        ready_time = time.perf_counter() - pool_start

        print("\nInformasi worker:")
        for worker in worker_info:
            print(
                f"PID {worker['pid']} | "
                f"Loading: {worker['load_time']:.4f} detik | "
                f"Warm-up: {worker['warmup_time']:.4f} detik | "
                f"Intra-op: {worker['intra_threads']} | "
                f"Inter-op: {worker['interop_threads']}"
            )

        print(
            f"Worker ready (load + warm-up): "
            f"{ready_time:.4f} detik"
        )

        # Inferensi seluruh berita setelah kedua worker siap
        inference_start = time.perf_counter()

        results = pool.map(
            predict_news,
            items,
            chunksize=1
        )

        total_time = time.perf_counter() - inference_start

        # Hitung RSS parent + seluruh worker
        memory_processes = [process]

        memory_processes.extend(
            process.children(recursive=True)
        )

        total_ram_mb = sum(
            p.memory_info().rss
            for p in memory_processes
            if p.is_running()
        ) / (1024 ** 2)

    result_df = pd.DataFrame(results)

    Path("outputs").mkdir(exist_ok=True)

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    avg_latency = result_df["latency_seconds"].mean()
    throughput = len(result_df) / total_time

    print("\nDistribusi tugas per worker:")
    print(result_df["worker_pid"].value_counts().sort_index())

    print("\n========== MIMD RESULTS ==========")
    print("Total berita       :", len(result_df))
    print("Jumlah worker      :", NUM_WORKERS)
    print(f"Worker ready       : {ready_time:.4f} detik")
    print(f"Total inference    : {total_time:.4f} detik")
    print(f"Average latency    : {avg_latency:.4f} detik")
    print(f"Throughput         : {throughput:.4f} berita/detik")
    print(f"Total RAM          : {total_ram_mb:.2f} MB")

    print("\nDistribusi sentimen:")
    print(result_df["sentiment"].value_counts())

    print("\nHasil disimpan:", OUTPUT_PATH)


if __name__ == "__main__":
    mp.freeze_support()
    main()
