import argparse
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# Load Fine-Tuned Model (tokern-small)
model_name = "./tokern-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Create Classification Pipeline
classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

# Classification Labels
LABELS = {0: "Not PII", 1: "PII"}

def classify_text(text):
    results = classifier(text)
    label_id = int(results[0]['label'].split('_')[-1])
    label = LABELS.get(label_id, "Unknown")
    confidence = results[0]['score']
    return label, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify text as PII or Not PII")
    parser.add_argument("--text", type=str, required=True, help="Text to classify")
    args = parser.parse_args()

    label, confidence = classify_text(args.text)
    print(f"tokern-small Classification Results:\nLabel: {label}, Score: {confidence:.2f}")
