import requests

url = "https://bail-predict-api.onrender.com/predict"

test_case = {
    "bail_type": "Regular",
    "court": "High Court",
    "ipc_sections": "302",
    "months_served": 8
}

response = requests.post(url, json=test_case)

print("Status code:", response.status_code)
print("Raw response:", response.text)