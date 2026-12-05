
import os
import json
import base64
import logging
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    Response,
    stream_with_context,
    jsonify
)
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_INSTRUCTION = """
You are ANIS AI, a helpful and intelligent AI assistant.

Your rules:
1. Be friendly, professional and accurate.
2. Respond in the same language as the user.
3. Support Marathi, Hindi and English.
4. Explain technical topics in beginner-friendly language.
5. For programming requests, provide complete working code.
6. Format answers using headings and lists when useful.
7. Never pretend to have performed an action you did not perform.
8. If you are unsure, be honest.
"""


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "application": "ANIS AI",
        "model": CHAT_MODEL,
        "image_generation": False
    })


def stream_event(event):
    return json.dumps(event, ensure_ascii=False) + "\n"


@app.route("/chat/stream", methods=["POST"])
def chat_stream():

    if client is None:
        return jsonify({
            "error": "Gemini API key is missing. Check your .env file."
        }), 500

    data = request.get_json(silent=True) or {}

    message = str(data.get("message", "")).strip()
    attachments = data.get("files", [])

    if not message and not attachments:
        return jsonify({
            "error": "Please enter a message or attach a file."
        }), 400

    if not isinstance(attachments, list) or len(attachments) > 5:
        return jsonify({
            "error": "Maximum 5 files are allowed."
        }), 400

    parts = []

    for attachment in attachments:

        try:
            filename = str(attachment.get("name", "file"))
            mime_type = str(attachment.get("type", "")).lower()
            data_url = str(attachment.get("data", ""))

            allowed_types = [
                "image/jpeg",
                "image/png",
                "image/webp",
                "application/pdf"
            ]

            if mime_type not in allowed_types:
                return jsonify({
                    "error": f"Unsupported file type: {filename}"
                }), 400

            if "," not in data_url:
                return jsonify({
                    "error": f"Invalid file data: {filename}"
                }), 400

            encoded = data_url.split(",", 1)[1]

            raw_bytes = base64.b64decode(
                encoded,
                validate=True
            )

            if len(raw_bytes) > 5 * 1024 * 1024:
                return jsonify({
                    "error": f"{filename} exceeds 5 MB."
                }), 400

            parts.append(
                types.Part.from_bytes(
                    data=raw_bytes,
                    mime_type=mime_type
                )
            )

            parts.append(
                types.Part.from_text(
                    text=f"Attached file: {filename}"
                )
            )

        except Exception as exc:

            logger.exception("Attachment processing failed")

            return jsonify({
                "error": f"Could not process attachment: {exc}"
            }), 400

    if message:
        parts.append(
            types.Part.from_text(text=message)
        )

    contents = [
        types.Content(
            role="user",
            parts=parts
        )
    ]

    def generate():

        try:

            yield stream_event({
                "type": "start"
            })

            response_stream = client.models.generate_content_stream(
                model=CHAT_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.7
                )
            )

            for chunk in response_stream:

                chunk_text = getattr(chunk, "text", None)

                if chunk_text:

                    yield stream_event({
                        "type": "delta",
                        "text": chunk_text
                    })

            yield stream_event({
                "type": "done"
            })

        except Exception as exc:

            logger.exception("Gemini streaming error")

            yield stream_event({
                "type": "error",
                "message": str(exc)
            })

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Request too large. Keep total upload size below 25 MB."
    }), 413


if __name__ == "__main__":

    print("=" * 45)
    print("             ANIS AI")
    print("=" * 45)

    print("Model:", CHAT_MODEL)
    print("Image Generation: Disabled")
    print("Server: http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )