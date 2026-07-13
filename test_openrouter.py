import os
import sys
import requests
from dotenv import load_dotenv

# Set UTF-8 output encoding for Windows terminal compatibility
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Load .env file
load_dotenv(override=True)

api_key = os.getenv("OPENROUTER_API_KEY")
model_name = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")
api_url = "https://openrouter.ai/api/v1/chat/completions"

print("==================================================")
print("[PROBE] OpenRouter API Connectivity Diagnostic")
print("==================================================")
print(f"Model Configured : {model_name}")

if not api_key or api_key == "YOUR_OPENROUTER_API_KEY":
    print("[ERROR] OPENROUTER_API_KEY is missing or set to placeholder in .env!")
    print("Please set your API key in .env e.g. OPENROUTER_API_KEY=sk-or-v1-...")
    sys.exit(1)

masked_key = f"{api_key[:7]}...{api_key[-4:]}" if len(api_key) > 12 else "Loaded"
print(f"API Key Status   : {masked_key}")
print(f"Endpoint URL     : {api_url}")
print("--------------------------------------------------")

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
    "HTTP-Referer": "http://localhost:8501",
    "X-Title": "DataLens AI - Business Intelligence & Data Quality Platform"
}

payload = {
    "model": model_name,
    "messages": [
        {"role": "user", "content": "Hello! Confirm OpenRouter connection status."}
    ],
    "max_tokens": 50,
    "temperature": 0.0
}

try:
    print("Dispatching HTTP request to OpenRouter...")
    response = requests.post(api_url, headers=headers, json=payload, timeout=20.0)
    print(f"HTTP Status Code : {response.status_code}")

    if response.status_code == 200:
        data = response.json()
        choices = data.get("choices", [])
        usage = data.get("usage", {})

        if choices and len(choices) > 0:
            content = choices[0].get("message", {}).get("content", "").strip()
            tokens = usage.get("total_tokens", "N/A")
            print("--------------------------------------------------")
            print("[SUCCESS] OpenRouter Response Verified!")
            print(f"Model Responded : {data.get('model', model_name)}")
            print(f"Total Tokens    : {tokens}")
            print(f"Response Output :\n{content}")
            print("--------------------------------------------------")
        else:
            print("[WARN] Status 200 OK, but empty choices payload returned.")
    else:
        print(f"[ERROR] API Probe Failed with HTTP {response.status_code}")
        print(f"Response Body   : {response.text}")

except Exception as e:
    print(f"[ERROR] Network Exception during probe: {e}")
