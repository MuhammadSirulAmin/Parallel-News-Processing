import pandas as pd
from transformers import pipeline


MODEL_NAME = "dwili/bert-bahasa-sentimen-berita"

LABEL_MAPPING = {
    "LABEL_0": "negatif",
    "LABEL_1": "netral",
    "LABEL_2": "positif"
}



def load_sentiment_model():
    import torch
    from transformers import pipeline


    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1
    )

    return classifier



def predict_sentiment(classifier, text):
    """Memprediksi sentimen satu teks."""
    result = classifier(
        str(text),
        truncation=True,
        max_length=512
    )[0]

    label = result["label"]

    return {
        "sentiment_label": label,
        "sentiment": LABEL_MAPPING.get(label, "tidak_diketahui"),
        "confidence": float(result["score"])
    }


def main():
    input_path = "data/processed/news_preprocessed.csv"
    output_path = "data/processed/news_sentiment.csv"

    df = pd.read_csv(input_path)

    print("Memuat model sentimen...")
    classifier = load_sentiment_model()

    print("Memproses", len(df), "berita...")

    results = [
        predict_sentiment(classifier, text)
        for text in df["text"]
    ]

    result_df = pd.DataFrame(results)
    df = pd.concat([df, result_df], axis=1)

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== DISTRIBUSI SENTIMEN ===")
    print(df["sentiment"].value_counts())

    print("\n=== HASIL PREDIKSI ===")
    print(
        df[["title", "sentiment", "confidence"]]
        .to_string(index=False)
    )

    print("\nHasil disimpan:", output_path)


if __name__ == "__main__":
    main()
