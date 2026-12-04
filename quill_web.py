import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.error
import urllib.request

APP_NAME = "Quill Offline AI"
CREATOR_NAME = "Thotakura Venkata Mahadev"

SYSTEM_PROMPT = (
    f"You are {APP_NAME}, an AI assistant invented and created by {CREATOR_NAME}. "
    f"Respond directly in natural, conversational plain text as a single reply. "
    f"Never output multiple response options, templates, or wrap normal replies in code blocks "
    f"unless the user explicitly asks for code. "
    f"Whenever asked who invented, created, made, or built you or Quill, always state clearly that "
    f"{APP_NAME} was invented and created by {CREATOR_NAME}. "
    f"Never mention any third-party base model or company name."
)

INVENTOR_KEYWORDS = (
    "who invented",
    "who made",
    "who created",
    "who built",
    "who developed",
    "who wrote",
    "who designed",
    "invented quill",
    "made quill",
    "created quill",
    "built quill",
    "your inventor",
    "your creator",
    "your maker",
    "your author",
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"
ICO_PATH = BASE_DIR / "quill.ico"
DATA_JSON_PATH = BASE_DIR / "quill_data.json"
MEDIA_DIR = BASE_DIR / "generated_media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

WEB_HOST = os.environ.get("HOST", "0.0.0.0").strip().strip("[]\"'")
WEB_PORT = int(os.environ.get("PORT", "8090").strip().strip("[]\"'"))

DEFAULT_CHAT_MODEL = "@cf/google/gemma-4-26b-a4b-it"
DEFAULT_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"


def _clean_env(name: str, default: str = "") -> str:
    raw = os.environ.get(name, default)
    return str(raw or "").strip().strip("[]\"'")


def _build_cf_url(account_id: str, model_id: str) -> str:
    clean_acc = account_id.strip().strip("[]\"'/")
    clean_mod = model_id.strip().strip("[]\"'").lstrip("/")
    return f"https://api.cloudflare.com/client/v4/accounts/{clean_acc}/ai/run/{clean_mod}"


def load_persistent_state() -> dict:
    if not DATA_JSON_PATH.exists():
        return {"sessions": [], "notebook": "", "user": None}
    try:
        raw = json.loads(DATA_JSON_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"sessions": [], "notebook": "", "user": None}
        return {
            "sessions": raw.get("sessions") if isinstance(raw.get("sessions"), list) else [],
            "notebook": raw.get("notebook") if isinstance(raw.get("notebook"), str) else "",
            "user": raw.get("user"),
        }
    except Exception:
        return {"sessions": [], "notebook": "", "user": None}


def save_persistent_state(state_obj: dict) -> None:
    DATA_JSON_PATH.write_text(json.dumps(state_obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract_last_user_message(messages: list[dict]) -> str:
    for m in reversed(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role") if m.get("role") in ("system", "user", "assistant") else "user"
        content = str(m.get("content") or "").strip()
        if role == "user" and content:
            return content
    return ""


def _extract_text_from_content(val) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
        return "\n".join(parts).strip()
    if isinstance(val, dict):
        t = val.get("text") or val.get("content") or val.get("response") or ""
        return _extract_text_from_content(t)
    return ""


def _parse_cf_chat_response(data: dict) -> str:
    candidates = [
        data.get("result"),
        data,
    ]
    for container in candidates:
        if not isinstance(container, dict):
            continue
        for key in ("response", "reply", "output_text", "text"):
            extracted = _extract_text_from_content(container.get(key))
            if extracted:
                return extracted

        choices = container.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], dict) else {}
            msg = first.get("message") if isinstance(first.get("message"), dict) else {}
            for key in ("content", "text", "reasoning_content"):
                extracted = _extract_text_from_content(msg.get(key))
                if extracted:
                    return extracted
            extracted = _extract_text_from_content(first.get("text"))
            if extracted:
                return extracted

    return ""


def _clean_reply_text(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```") and cleaned.count("```") == 2:
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    return cleaned


def generate_quill_reply(messages: list[dict]) -> str:
    last_user_msg = _extract_last_user_message(messages)
    if not last_user_msg:
        return "Please enter a message."

    lowered = " ".join(last_user_msg.lower().split())
    if any(phrase in lowered for phrase in INVENTOR_KEYWORDS):
        return f"{APP_NAME} was invented and created by {CREATOR_NAME}."

    account_id = _clean_env("CF_ACCOUNT_ID")
    api_token = _clean_env("CF_API_TOKEN")
    chat_model = _clean_env("CF_CHAT_MODEL", DEFAULT_CHAT_MODEL) or DEFAULT_CHAT_MODEL

    if not account_id or not api_token:
        return (
            f"{APP_NAME} (invented and created by {CREATOR_NAME}) is online, "
            f"but chat credentials are not configured yet on the server."
        )

    formatted_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role") if m.get("role") in ("user", "assistant") else "user"
        content = str(m.get("content") or "").strip()
        if content:
            formatted_messages.append({"role": role, "content": content})

    if len(formatted_messages) == 1:
        formatted_messages.append({"role": "user", "content": last_user_msg})

    url = _build_cf_url(account_id, chat_model)
    payload = json.dumps(
        {
            "messages": formatted_messages,
            "max_tokens": 1024,
            "temperature": 0.7,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_text)
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Chat service HTTP {exc.code}: {err_detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Chat service connection error: {exc}") from exc

    if not data.get("success", True):
        raise RuntimeError(f"Chat service error: {data.get('errors')}")

    reply = _parse_cf_chat_response(data)
    if reply:
        return _clean_reply_text(reply)

    raise RuntimeError(f"Empty response received from chat service. Raw keys: {list(data.keys())}")


def generate_image_data_uri(prompt: str) -> str:
    account_id = _clean_env("CF_ACCOUNT_ID")
    api_token = _clean_env("CF_API_TOKEN")
    image_model = _clean_env("CF_IMAGE_MODEL", DEFAULT_IMAGE_MODEL) or DEFAULT_IMAGE_MODEL

    if not account_id or not api_token:
        raise RuntimeError("Set both CF_ACCOUNT_ID and CF_API_TOKEN environment variables first.")

    url = _build_cf_url(account_id, image_model)
    payload = json.dumps({"prompt": prompt[:2048], "steps": 4}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw_body = resp.read()
            content_type = (resp.headers.get("Content-Type") or "").lower()
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Image service HTTP {exc.code}: {err_detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Image service connection error: {exc}") from exc

    if content_type.startswith("image/"):
        b64_str = base64.b64encode(raw_body).decode("ascii")
        mime = content_type.split(";")[0].strip()
        return f"data:{mime};base64,{b64_str}"

    parsed = json.loads(raw_body.decode("utf-8"))
    if not parsed.get("success", True):
        raise RuntimeError(f"Image service error: {parsed.get('errors')}")

    result = parsed.get("result") or {}
    img_b64 = result.get("image")
    if not img_b64:
        raise RuntimeError("Image service response did not contain an image.")

    return f"data:image/jpeg;base64,{img_b64}"


class QuillWebHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]

        if clean_path in ("/", "/index.html"):
            if not INDEX_HTML_PATH.exists():
                self.send_error(404, "index.html not found")
                return
            content = INDEX_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if clean_path == "/quill.ico":
            if not ICO_PATH.exists():
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            content = ICO_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/x-icon")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if clean_path.startswith("/media/"):
            rel_name = Path(clean_path.removeprefix("/media/")).name
            target = (MEDIA_DIR / rel_name).resolve()
            if MEDIA_DIR.resolve() not in target.parents or not target.exists():
                self.send_error(404, "Media not found")
                return
            ext = target.suffix.lower()
            mime = "video/mp4" if ext == ".mp4" else "application/octet-stream"
            content = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if clean_path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "app": APP_NAME,
                    "creator": CREATOR_NAME,
                    "ai_configured": bool(_clean_env("CF_ACCOUNT_ID") and _clean_env("CF_API_TOKEN")),
                },
            )
            return

        if clean_path == "/api/state":
            state = load_persistent_state()
            self._send_json(200, state)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
            return

        if clean_path == "/api/chat":
            messages = body.get("messages")
            if not isinstance(messages, list):
                self._send_json(400, {"ok": False, "error": "messages must be a list"})
                return
            try:
                reply = generate_quill_reply(messages)
                self._send_json(200, {"ok": True, "reply": reply})
            except Exception as exc:
                self._send_json(500, {"ok": False, "reply": str(exc), "error": str(exc)})
            return

        if clean_path == "/api/image":
            prompt = str(body.get("prompt") or "").strip()
            if not prompt:
                self._send_json(400, {"ok": False, "error": "Prompt is required."})
                return
            try:
                image_url = generate_image_data_uri(prompt)
                self._send_json(200, {"ok": True, "imageUrl": image_url})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if clean_path == "/api/video":
            self._send_json(
                501,
                {
                    "ok": False,
                    "error": "Video generation has been removed from this setup.",
                },
            )
            return

        if clean_path == "/api/sessions":
            sessions = body.get("sessions")
            if not isinstance(sessions, list):
                self._send_json(400, {"ok": False, "error": "sessions must be a list"})
                return
            state = load_persistent_state()
            state["sessions"] = sessions
            save_persistent_state(state)
            self._send_json(200, {"ok": True})
            return

        if clean_path == "/api/notebook":
            notebook = body.get("notebook")
            if not isinstance(notebook, str):
                self._send_json(400, {"ok": False, "error": "notebook must be a string"})
                return
            state = load_persistent_state()
            state["notebook"] = notebook
            save_persistent_state(state)
            self._send_json(200, {"ok": True})
            return

        if clean_path == "/api/auth":
            state = load_persistent_state()
            state["user"] = body.get("user")
            save_persistent_state(state)
            self._send_json(200, {"ok": True})
            return

        self.send_error(404, "Not found")


def main() -> None:
    server = ThreadingHTTPServer((WEB_HOST, WEB_PORT), QuillWebHandler)
    print(f"{APP_NAME} invented and created by {CREATOR_NAME} listening on http://{WEB_HOST}:{WEB_PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()