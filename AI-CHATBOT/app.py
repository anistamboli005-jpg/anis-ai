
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


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("ANIS_AI")


# ==========================================
# GEMINI CLIENT
# ==========================================

client = None

if API_KEY:
    try:
        client = genai.Client(api_key=API_KEY)
        logger.info("Gemini client initialized successfully.")

    except Exception:
        logger.exception("Gemini client initialization failed.")
else:
    logger.warning("GEMINI_API_KEY is missing.")


# ==========================================
# SYSTEM INSTRUCTION
# ==========================================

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
9. Give clear and useful answers.
10. Support image and PDF understanding when files are attached.
"""


# ==========================================
# STREAM EVENT
# ==========================================

def stream_event(event):
    return json.dumps(
        event,
        ensure_ascii=False
    ) + "\n"


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health")
def health():

    return jsonify({
        "status": "running",
        "application": "ANIS AI",
        "model": CHAT_MODEL,
        "gemini_configured": client is not None,
        "image_generation": False
    })


# ==========================================
# CHAT STREAM API
# ==========================================

@app.route("/chat/stream", methods=["POST"])
def chat_stream():

    # API KEY CHECK
    if client is None:
        return jsonify({
            "error": "Gemini API key is missing. Configure GEMINI_API_KEY in Render Environment Variables."
        }), 500

    # REQUEST DATA
    data = request.get_json(silent=True) or {}

    message = str(
        data.get("message", "")
    ).strip()

    attachments = data.get("files", [])

    # EMPTY REQUEST CHECK
    if not message and not attachments:
        return jsonify({
            "error": "Please enter a message or attach a file."
        }), 400

    # ATTACHMENT VALIDATION
    if not isinstance(attachments, list) or len(attachments) > 5:
        return jsonify({
            "error": "Maximum 5 files are allowed."
        }), 400

    # GEMINI CONTENT PARTS
    parts = []

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp",
        "application/pdf"
    ]

    # ======================================
    # PROCESS ATTACHMENTS
    # ======================================

    for attachment in attachments:

        try:

            if not isinstance(attachment, dict):
                return jsonify({
                    "error": "Invalid attachment format."
                }), 400

            filename = str(
                attachment.get("name", "file")
            )

            mime_type = str(
                attachment.get("type", "")
            ).lower()

            data_url = str(
                attachment.get("data", "")
            )

            # FILE TYPE CHECK
            if mime_type not in allowed_types:

                return jsonify({
                    "error": f"Unsupported file type: {filename}"
                }), 400

            # DATA URL CHECK
            if "," not in data_url:

                return jsonify({
                    "error": f"Invalid file data: {filename}"
                }), 400

            encoded = data_url.split(",", 1)[1]

            # BASE64 DECODE
            raw_bytes = base64.b64decode(
                encoded,
                validate=True
            )

            # FILE SIZE CHECK
            if len(raw_bytes) > 5 * 1024 * 1024:

                return jsonify({
                    "error": f"{filename} exceeds 5 MB."
                }), 400

            # ADD FILE TO GEMINI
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

            logger.info(
                "Attachment processed: %s",
                filename
            )

        except Exception:

            logger.exception(
                "Attachment processing failed."
            )

            return jsonify({
                "error": f"Could not process attachment: {filename}"
            }), 400

    # ======================================
    # ADD USER MESSAGE
    # ======================================

    if message:

        parts.append(
            types.Part.from_text(
                text=message
            )
        )

    contents = [
        types.Content(
            role="user",
            parts=parts
        )
    ]

    # ======================================
    # GENERATE STREAM
    # ======================================

    def generate():

        try:

            yield stream_event({
                "type": "start"
            })

            logger.info(
                "Starting Gemini request. Model: %s",
                CHAT_MODEL
            )

            response_stream = client.models.generate_content_stream(

                model=CHAT_MODEL,

                contents=contents,

                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.7
                )

            )

            # STREAM RESPONSE
            for chunk in response_stream:

                chunk_text = getattr(
                    chunk,
                    "text",
                    None
                )

                if chunk_text:

                    yield stream_event({
                        "type": "delta",
                        "text": chunk_text
                    })

            yield stream_event({
                "type": "done"
            })

            logger.info("Gemini response completed.")

        except Exception as exc:

            error_text = str(exc)

            logger.exception(
                "Gemini API request failed."
            )

            # LOCATION ERROR
            if (
                "User location is not supported" in error_text
                or "FAILED_PRECONDITION" in error_text
            ):

                user_message = (
                    "Gemini API location restriction detected. "
                    "Check your Google AI Studio project, API availability "
                    "and Render service region."
                )

            # QUOTA ERROR
            elif (
                "RESOURCE_EXHAUSTED" in error_text
                or "429" in error_text
            ):

                user_message = (
                    "Gemini API quota exceeded. "
                    "Please try again later or check your API quota."
                )

            # API KEY ERROR
            elif (
                "API_KEY_INVALID" in error_text
                or "API key not valid" in error_text
            ):

                user_message = (
                    "Invalid Gemini API key. "
                    "Check GEMINI_API_KEY in Render Environment Variables."
                )

            else:

                user_message = (
                    "Gemini response failed. "
                    "Please check your API configuration and try again."
                )

            yield stream_event({
                "type": "error",
                "message": user_message
            })

    # ======================================
    # STREAM RESPONSE
    # ======================================

    return Response(

        stream_with_context(generate()),

        mimetype="application/x-ndjson",

        headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }

    )


# ==========================================
# FILE TOO LARGE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Request too large. Keep total upload size below 25 MB."
    }), 413


# ==========================================
# GENERAL ERROR HANDLER
# ==========================================

@app.errorhandler(500)
def internal_server_error(error):

    logger.exception(
        "Internal server error: %s",
        error
    )

    return jsonify({
        "error": "Internal server error. Please try again."
    }), 500


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("                 ANIS AI")
    print("=" * 50)

    print("Model:", CHAT_MODEL)
    print("Gemini Configured:", client is not None)
    print("Image Generation: Disabled")
    print("Server: http://127.0.0.1:5000")

    print("=" * 50)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
