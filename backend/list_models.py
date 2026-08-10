"""
list_models.py (REST version)
------------------------------
The SDK's client.models.list() hit an unimplemented endpoint, so we call
Google's REST API directly instead -- same information, more reliable.

Run with: python list_models.py
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ["GEMINI_API_KEY"]

url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
response = requests.get(url)
response.raise_for_status()

data = response.json()
for model in data.get("models", []):
    if "generateContent" in model.get("supportedGenerationMethods", []):
        print(model["name"])
