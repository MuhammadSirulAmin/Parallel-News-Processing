
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data/processed/news_preprocessed.csv"
OUTPUT_DIR = ROOT / "data/benchmark"

SIZES = [100, 250, 500]


def main():
    df = pd.read_csv(INPUT_PATH)

    if len(df) != 50:
        print(f"Peringatan: dataset asli berisi {len(df)} berita.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for size in SIZES:
        benchmark_df = pd.concat(
            [df] * ((size // len(df)) + 1),
            ignore_index=True
        ).iloc[:size].copy()

        benchmark_df["benchmark_id"] = range(1, size + 1)
        benchmark_df["is_synthetic_repeat"] = True

        output_path = OUTPUT_DIR / f"news_{size}.csv"

        benchmark_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"Berhasil: {size} data -> {output_path}")


if __name__ == "__main__":
    main()
