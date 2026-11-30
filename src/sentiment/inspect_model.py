from transformers import AutoConfig

MODEL_NAME = "dwili/bert-bahasa-sentimen-berita"

print("Memeriksa konfigurasi model...")

config = AutoConfig.from_pretrained(MODEL_NAME)

print("\n=== MODEL CONFIGURATION ===")
print("Model:", MODEL_NAME)
print("Jumlah label:", config.num_labels)

print("\n=== ID2LABEL ===")
print(config.id2label)

print("\n=== LABEL2ID ===")
print(config.label2id)
