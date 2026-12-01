
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATASETS = [100, 250, 500]

def validate(sisd_path, mimd_path, jumlah):
    print(f"\n{'=' * 55}")
    print(f"VALIDASI SISD vs MIMD — {jumlah} BERITA")
    print("=" * 55)

    sisd = pd.read_csv(sisd_path)
    mimd = pd.read_csv(mimd_path)

    print("Jumlah data SISD:", len(sisd))
    print("Jumlah data MIMD:", len(mimd))

    same_length = len(sisd) == len(mimd)
    same_text = sisd["text"].equals(mimd["text"])
    same_label = sisd["label"].equals(mimd["label"])
    same_sentiment = sisd["sentiment"].equals(mimd["sentiment"])

    confidence_diff = (
        sisd["confidence"] - mimd["confidence"]
    ).abs()

    max_diff = confidence_diff.max()

    print("Jumlah data sama:", same_length)
    print("Urutan teks identik:", same_text)
    print("Label identik:", same_label)
    print("Sentimen identik:", same_sentiment)
    print("Selisih confidence maksimum:", max_diff)
    print("Confidence identik:", max_diff < 1e-6)

    valid = (
        same_length
        and same_text
        and same_label
        and same_sentiment
        and max_diff < 1e-6
    )

    print(
        "\nHASIL VALIDASI:",
        "LULUS" if valid else "GAGAL"
    )

    return valid


results = []

for jumlah in DATASETS:
    sisd_path = ROOT / f"outputs/realtime_sisd_{jumlah}.csv"
    mimd_path = ROOT / f"outputs/realtime_mimd_{jumlah}.csv"

    if not sisd_path.exists() or not mimd_path.exists():
        print(f"\nFile untuk {jumlah} berita tidak ditemukan.")
        results.append(False)
        continue

    results.append(
        validate(sisd_path, mimd_path, jumlah)
    )

print("\n" + "=" * 55)
print("RINGKASAN VALIDASI")
print("=" * 55)

for jumlah, result in zip(DATASETS, results):
    print(f"{jumlah} berita:", "LULUS" if result else "GAGAL")

print(
    "\nVALIDASI KESELURUHAN:",
    "LULUS" if all(results) else "GAGAL"
)
