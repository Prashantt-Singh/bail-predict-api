from flask import Flask, request, jsonify
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

app = Flask(__name__)

# 🔥 Load model
model = AutoModelForSequenceClassification.from_pretrained("bail_model")
tokenizer = AutoTokenizer.from_pretrained("bail_model")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # 🔥 input fields
    ipc = data.get("ipc")
    bail_type = data.get("bail_type")
    first_offender = data.get("first_offender")
    prior = data.get("prior_record")
    custody = data.get("custody")
    crime = data.get("crime")
    court = data.get("court")
    description = data.get("description")

    # 🔥 convert to text
    text = f"""
    IPC Section: {ipc}
    Bail Type: {bail_type}
    First offender: {first_offender}
    Prior record: {prior}
    Custody: {custody}
    Crime: {crime}
    Court: {court}
    Case: {description}
    """

    # 🔥 tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    # 🔥 prediction
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred].item()

    result = "Granted" if pred == 1 else "Rejected"

    return jsonify({
        "prediction": result,
        "confidence": round(confidence * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)