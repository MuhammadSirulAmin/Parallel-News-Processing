from transformers import pipeline

MODEL_NAME = "dwili/bert-bahasa-sentimen-berita"

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1
)

test_cases = {
    "POSITIF": [
        "Tim nasional berhasil meraih kemenangan dan mendapatkan apresiasi dari masyarakat.",
        "Pemerintah berhasil meningkatkan pelayanan publik sehingga masyarakat merasa puas."
    ],
    "NEGATIF": [
        "Korupsi merugikan negara dan menyebabkan masyarakat kehilangan kepercayaan.",
        "Bencana tersebut menimbulkan banyak korban jiwa dan kerugian besar."
    ],
    "NETRAL": [
        "Pemerintah mengadakan rapat koordinasi di Jakarta pada hari Senin.",
        "Pertandingan antara kedua tim dijadwalkan berlangsung pada hari Minggu."
    ]
}

print("=== PENGUJIAN PEMETAAN LABEL ===")

for expected, sentences in test_cases.items():
    print(f"\nContoh sentimen {expected}")

    for sentence in sentences:
        result = classifier(
            sentence,
            truncation=True,
            max_length=512
        )[0]

        print("Kalimat:", sentence)
        print("Prediksi:", result["label"])
        print("Skor:", round(result["score"], 4))
