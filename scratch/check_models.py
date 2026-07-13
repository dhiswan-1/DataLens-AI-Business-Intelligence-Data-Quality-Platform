import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv(override=True)
api_key = os.getenv("GEMINI_API_KEY")

print("API Key loaded:", api_key[:10] + "..." if api_key else "None")
if api_key:
    try:
        genai.configure(api_key=api_key)
        models = list(genai.list_models())
        print("Available models:")
        for m in models:
            if "generateContent" in m.supported_generation_methods:
                print(" -", m.name)
    except Exception as e:
        print("Error listing models:", e)
