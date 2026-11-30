import pandas as pd
from transformers import pipeline

MODEL_NAME = "dwili/bert-bahasa-sentimen-berita"

print("Memuat model:", MODEL_NAME)

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1
)

df = pd.read_csv("data/processed/news_preprocessed.csv")

# Gunakan teks asli, bukan hasil lowercase.
# Tokenizer model bertanggung jawab atas normalisasi input.
sample = df.head(5)

print("\n=== HASIL PREDIKSI 5 BERITA ===")

for _, row in sample.iterrows():
    result = classifier(
        str(row["text"]),
        truncation=True,
        max_length=512
    )[0]

    print("\nJudul:", row["title"])
    print("Label:", result["label"])
    print("Skor:", round(result["score"], 4))

print("\nPengujian model selesai.")
