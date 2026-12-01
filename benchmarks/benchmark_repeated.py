
import csv
import multiprocessing as mp
import statistics
import sys
import time
import traceback
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.rss_service import fetch_rss
from src.sentiment.realtime_processor import process_sisd, process_mimd
from src.sentiment.sentiment_analyzer import load_sentiment_model


RSS_URL = "https://www.antaranews.com/rss/terkini"

NUM_RUNS = 5
RAM_SAMPLE_INTERVAL = 0.05

# Lima konfigurasi eksperimen
CONFIGURATIONS = [
    ("SISD", 1),
    ("MIMD", 1),
    ("MIMD", 2),
    ("MIMD", 3),
    ("MIMD", 4),
]

# Batas minimum RAM tersedia sebelum eksperimen dimulai.
# Angka ini adalah pengaman operasional, bukan kebutuhan RAM pasti.
MIN_FREE_RAM_GB = {
    ("SISD", 1): 2.5,
    ("MIMD", 1): 3.0,
    ("MIMD", 2): 4.0,
    ("MIMD", 3): 5.0,
    ("MIMD", 4): 6.0,
}


def run_trial(mode, articles, num_workers, result_queue):
    """Menjalankan satu eksperimen dalam proses terisolasi."""
    try:
        if mode == "SISD":
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)

            classifier = load_sentiment_model()

            # Warm-up tidak masuk waktu inferensi
            process_sisd(articles[:1], classifier)

            result = process_sisd(articles, classifier)

        elif mode == "MIMD":
            # Worker mengatur thread melalui init_worker()
            process_mimd(
                articles[:1],
                num_workers=num_workers
            )

            result = process_mimd(
                articles,
                num_workers=num_workers
            )

        else:
            raise ValueError(f"Mode tidak dikenal: {mode}")

        result_queue.put({
            "success": True,
            "metrics": result["metrics"]
        })

    except Exception:
        result_queue.put({
            "success": False,
            "error": traceback.format_exc()
        })


def get_tree_rss_mb(process):
    """Menghitung RSS proses utama dan seluruh proses turunannya."""
    total_bytes = 0

    try:
        processes = [process] + process.children(recursive=True)

        for proc in processes:
            try:
                total_bytes += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    return total_bytes / (1024 ** 2)


def execute_isolated_trial(mode, articles, num_workers):
    """Menjalankan eksperimen terisolasi dan memantau peak RSS."""
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    process = ctx.Process(
        target=run_trial,
        args=(mode, articles, num_workers, result_queue)
    )

    process.start()

    monitored_process = psutil.Process(process.pid)
    peak_ram_mb = 0.0

    while process.is_alive():
        current_ram = get_tree_rss_mb(monitored_process)
        peak_ram_mb = max(peak_ram_mb, current_ram)

        time.sleep(RAM_SAMPLE_INTERVAL)

    process.join()

    if process.exitcode != 0:
        result_queue.close()
        result_queue.join_thread()

        raise RuntimeError(
            f"Proses {mode} ({num_workers} worker) gagal. "
            f"Exit code: {process.exitcode}"
        )

    try:
        output = result_queue.get(timeout=10)
    except Exception as exc:
        raise RuntimeError(
            f"Tidak menerima hasil dari proses {mode}"
        ) from exc
    finally:
        result_queue.close()
        result_queue.join_thread()

    if not output["success"]:
        raise RuntimeError(output["error"])

    return output["metrics"], round(peak_ram_mb, 2)


def get_available_ram_gb():
    """Mengambil estimasi RAM yang tersedia."""
    return psutil.virtual_memory().available / (1024 ** 3)


def main():
    print("=" * 65)
    print("BENCHMARK SKALABILITAS SISD VS MIMD")
    print("=" * 65)

    print("\nMengambil satu snapshot RSS ANTARA...")
    articles = fetch_rss(RSS_URL)

    if not articles:
        raise RuntimeError("Tidak ada berita yang berhasil diambil.")

    print(f"Jumlah berita: {len(articles)}")

    print("\nKonfigurasi eksperimen:")
    for mode, workers in CONFIGURATIONS:
        name = mode if mode == "SISD" else f"{mode} {workers} worker"
        print(f"- {name}")

    records = []
    skipped = []

    for run in range(1, NUM_RUNS + 1):
        print(f"\n{'=' * 65}")
        print(f"PENGULANGAN {run}/{NUM_RUNS}")
        print("=" * 65)

        # Membalik urutan untuk mengurangi bias urutan pengujian
        configurations = (
            CONFIGURATIONS.copy()
            if run % 2 == 1
            else CONFIGURATIONS[::-1]
        )

        for mode, workers in configurations:
            name = (
                "SISD"
                if mode == "SISD"
                else f"MIMD {workers} worker"
            )

            available_ram = get_available_ram_gb()
            minimum_ram = MIN_FREE_RAM_GB[(mode, workers)]

            print(f"\nMenjalankan {name}")
            print(f"RAM tersedia: {available_ram:.2f} GB")

            if available_ram < minimum_ram:
                message = (
                    f"Run {run} - {name}: "
                    f"RAM {available_ram:.2f} GB "
                    f"< batas {minimum_ram:.2f} GB"
                )

                print(f"SKIP: {message}")
                skipped.append(message)
                continue

            try:
                metrics, peak_ram_mb = execute_isolated_trial(
                    mode,
                    articles,
                    workers
                )

            except Exception as exc:
                print(f"ERROR: {exc}")
                skipped.append(
                    f"Run {run} - {name}: ERROR - {exc}"
                )
                continue

            record = {
                "run": run,
                "mode": mode,
                "configuration": name,
                "total_articles": len(articles),
                "inference_time": metrics["inference_time"],
                "average_latency": metrics["average_latency"],
                "throughput": metrics["throughput"],
                "peak_ram_mb": peak_ram_mb,
                "workers": metrics["workers"],
                "worker_ready_time": metrics.get(
                    "worker_ready_time", ""
                ),
            }

            records.append(record)

            print(
                f"Inference: {record['inference_time']:.4f} s | "
                f"Latency: {record['average_latency']:.4f} s | "
                f"Throughput: {record['throughput']:.4f} berita/s | "
                f"Peak RSS: {record['peak_ram_mb']:.2f} MB"
            )

    if not records:
        raise RuntimeError(
            "Tidak ada eksperimen yang berhasil dijalankan."
        )

    output_dir = ROOT / "outputs" / "benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "benchmark_scalability.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 65)
    print("RINGKASAN HASIL BENCHMARK")
    print("=" * 65)

    for mode, workers in CONFIGURATIONS:
        name = (
            "SISD"
            if mode == "SISD"
            else f"MIMD {workers} worker"
        )

        group = [
            r for r in records
            if r["mode"] == mode and r["workers"] == workers
        ]

        print(f"\n{name} ({len(group)} pengujian)")

        if len(group) == 0:
            print("Tidak ada pengujian yang berhasil.")
            continue

        for metric in [
            "inference_time",
            "average_latency",
            "throughput",
            "peak_ram_mb",
        ]:
            values = [float(r[metric]) for r in group]

            mean_value = statistics.mean(values)
            std_value = (
                statistics.stdev(values)
                if len(values) >= 2
                else 0.0
            )

            print(
                f"{metric}: "
                f"{mean_value:.4f} ± {std_value:.4f}"
            )

    print("\n" + "=" * 65)
    print("STATUS EKSPERIMEN")
    print("=" * 65)

    print(f"Berhasil: {len(records)}")
    print(f"Dilewati/gagal: {len(skipped)}")

    for item in skipped:
        print(f"- {item}")

    print("\nHasil tersimpan di:")
    print(csv_path)


if __name__ == "__main__":
    mp.freeze_support()
    main()
