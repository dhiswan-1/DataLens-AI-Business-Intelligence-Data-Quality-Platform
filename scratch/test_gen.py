import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv(override=True)
api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=api_key)

for m_name in ["models/gemini-2.5-flash", "gemini-2.5-flash", "models/gemini-3.5-flash", "models/gemini-2.0-flash", "models/gemini-flash-latest"]:
    try:
        model = genai.GenerativeModel(model_name=m_name)
        res = model.generate_content("Say hello in 5 words.")
        print(f"SUCCESS with '{m_name}':", res.text.strip())
        break
    except Exception as e:
        print(f"FAILED with '{m_name}':", e)
