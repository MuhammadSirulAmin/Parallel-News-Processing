import re
import unicodedata


def preprocess_text(text):
    """
    Normalisasi teks berita tanpa mengubah makna kalimat.
    """
    if not isinstance(text, str):
        return ""

    # Normalisasi karakter Unicode
    text = unicodedata.normalize("NFKC", text)

    # Samakan huruf menjadi lowercase
    text = text.lower()

    # Hapus URL jika ada
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Rapikan spasi dan karakter whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


if __name__ == "__main__":
    import pandas as pd

    input_path = "data/raw/rss_news.csv"
    output_path = "data/processed/news_preprocessed.csv"

    df = pd.read_csv(input_path)

    # Pertahankan teks asli untuk audit
    df["processed_text"] = df["text"].apply(preprocess_text)

    # Validasi
    print("Jumlah data:", len(df))
    print("Teks kosong:", df["processed_text"].eq("").sum())
    print("Jumlah teks berubah:", (df["text"] != df["processed_text"]).sum())

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\nDataset preprocessing berhasil disimpan:")
    print(output_path)

    print("\n=== CONTOH HASIL ===")
    for _, row in df.head(3).iterrows():
        print("\nJudul:", row["title"])
        print("Sebelum:", row["text"])
        print("Sesudah:", row["processed_text"])
