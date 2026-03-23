from flask import Flask, request, jsonify
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

app = Flask(__name__)

model = AutoModelForSequenceClassification.from_pretrained("bail_model")
tokenizer = AutoTokenizer.from_pretrained("bail_model")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    ipc = data.get("ipc", "")
    bail_type = data.get("bail_type", "")
    first_offender = data.get("first_offender", "")
    prior = data.get("prior_record", "")
    custody = data.get("custody", "")
    crime = data.get("crime", "")
    court = data.get("court", "")
    description = data.get("description", "")

    text = f"""
    The accused has been charged under IPC Section {ipc} 
    for the offense of {crime}. 
    The case is being heard at {court}. 
    The accused has been in custody for {custody} months. 
    First time offender: {first_offender}. 
    Prior criminal record: {prior}. 
    Bail type requested: {bail_type}.
    Facts of the case: {description}.
    The legal issues involved relate to {ipc} under Indian Penal Code.
    Judgment considerations include custody period and criminal history.
    """

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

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
    app.run(host="0.0.0.0", port=7860, debug=False)