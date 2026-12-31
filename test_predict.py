
import json
import requests

with open("sample_request.json") as f:
    input_data = json.load(f)

url = "http://127.0.0.1:8000/predict"

response = requests.post(url, json=input_data)
response.raise_for_status()

print(response.json())
