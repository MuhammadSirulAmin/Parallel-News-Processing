
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = [100, 250, 500]

COLUMNS = [
    "sentiment_label",
    "sentiment",
    "confidence"
]


def main():
    all_passed = True

    for size in SIZES:
        sisd_path = (
            ROOT / "data/processed" /
            f"news_sentiment_sisd_{size}.csv"
        )

        mimd_path = (
            ROOT / "data/processed" /
            f"news_sentiment_mimd_{size}.csv"
        )

        sisd = pd.read_csv(sisd_path)
        mimd = pd.read_csv(mimd_path)

        same_length = len(sisd) == len(mimd)
        same_text = (
            sisd["text"].equals(mimd["text"])
        )

        print(f"\n=== VALIDASI {size} DATA ===")
        print("Jumlah SISD:", len(sisd))
        print("Jumlah MIMD:", len(mimd))
        print("Urutan teks identik:", same_text)

        passed = same_length and same_text

        for column in COLUMNS:
            if column == "confidence":
                max_diff = (
                    sisd[column] - mimd[column]
                ).abs().max()

                identical = max_diff == 0

                print(
                    f"Selisih confidence maksimum: {max_diff}"
                )
            else:
                identical = sisd[column].equals(
                    mimd[column]
                )

            print(f"{column} identik:", identical)
            passed = passed and identical

        print(
            "HASIL:",
            "LULUS" if passed else "GAGAL"
        )

        all_passed = all_passed and passed

    print("\n=== VALIDASI KESELURUHAN ===")
    print(
        "LULUS" if all_passed else "GAGAL"
    )


if __name__ == "__main__":
    main()
