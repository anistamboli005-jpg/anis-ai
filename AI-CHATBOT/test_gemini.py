
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not api_key:
    print("ERROR: GEMINI_API_KEY not found in .env")
else:
    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=model,
            contents="Say Hello in Marathi."
        )

        print("\nSUCCESS! Gemini API is working.")
        print("Model:", model)
        print("AI:", response.text)

    except Exception as e:
        print("\nGEMINI API ERROR:")
        print(type(e).__name__)
        print(str(e))
