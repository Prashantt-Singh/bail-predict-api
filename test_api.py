import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "ipc": "420",
    "bail_type": "regular",
    "first_offender": "yes",
    "prior_record": "no",
    "custody": "30 days",
    "crime": "fraud",
    "court": "district",
    "description": "The accused is a first-time offender with no prior record."
}

response = requests.post(url, json=data)

print(response.json())