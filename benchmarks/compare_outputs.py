from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SISD_PATH = ROOT / "data/processed/news_sentiment_sisd.csv"
MIMD_PATH = ROOT / "data/processed/news_sentiment_mimd.csv"

sisd = pd.read_csv(SISD_PATH)
mimd = pd.read_csv(MIMD_PATH)

print("Jumlah data SISD:", len(sisd))
print("Jumlah data MIMD:", len(mimd))

# Periksa kesamaan teks dan urutan data
same_text = sisd["text"].equals(mimd["text"])
print("Urutan teks identik:", same_text)

# Periksa kesamaan hasil prediksi
for column in ["sentiment_label", "sentiment"]:
    same = sisd[column].equals(mimd[column])
    print(f"{column} identik:", same)

# Periksa selisih confidence
confidence_diff = (
    sisd["confidence"] - mimd["confidence"]
).abs()

print(
    "Selisih confidence maksimum:",
    confidence_diff.max()
)

print(
    "Confidence identik:",
    confidence_diff.max() == 0
)

# Kesimpulan otomatis
valid = (
    len(sisd) == len(mimd)
    and same_text
    and sisd["sentiment_label"].equals(mimd["sentiment_label"])
    and sisd["sentiment"].equals(mimd["sentiment"])
    and confidence_diff.max() < 1e-6
)

print("\nHASIL VALIDASI:", "LULUS" if valid else "GAGAL")