#!/usr/bin/env python3
"""
Orbit chat backend — browser UI + local MLX/PicoClaw bridge.
"""

import json, os, subprocess, re, time, html
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse
import urllib.request
import urllib.parse
from pathlib import Path
from html.parser import HTMLParser

LLM_BASE = os.environ.get("LLAMA_URL", "http://127.0.0.1:8000").rstrip("/")
PORT = int(os.environ.get("MAC_CODE_WEB_PORT", "8080"))
HOST = os.environ.get("MAC_CODE_WEB_HOST", "127.0.0.1")
REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_PORT = int(LLM_BASE.rsplit(":", 1)[-1])
ENGINE_HOST = "127.0.0.1"
ENGINE_PYTHON = os.environ.get("MAC_CODE_ENGINE_PYTHON", str(REPO_ROOT / ".venv" / "bin" / "python"))
ENGINE_SCRIPT = str(REPO_ROOT / "mlx" / "mlx_engine.py")
ENGINE_LOG = os.environ.get("MAC_CODE_ENGINE_LOG", "/tmp/local_llm_mlx.log")
ENGINE_LABEL = os.environ.get("MAC_CODE_ENGINE_LABEL", "com.orbitchat.engine")
WEB_BROWSING_DEFAULT = os.environ.get("MAC_CODE_WEB_BROWSING_DEFAULT", "1") != "0"

try:
    from ddgs import DDGS
    HAS_DDGS = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        HAS_DDGS = True
    except ImportError:
        HAS_DDGS = False


def clean_browse_answer(content):
    text = (content or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text:
        return text
    if text.lower().startswith("thinking process:") or "analyze the request" in text.lower():
        return ""
    return text


def is_weather_query(query):
    lower = query.lower()
    return any(word in lower for word in ["weather", "forecast", "temperature", "rain", "snow"])


def extract_site_target(query):
    match = re.search(r"(https?://[^\s]+|(?:[a-z0-9-]+\.)+[a-z]{2,})(?:/[^\s]*)?", query, re.I)
    if not match:
        return None
    target = match.group(1).rstrip(".,)")
    if not target.startswith("http://") and not target.startswith("https://"):
        target = f"https://{target}"
    return target


class SimpleHTMLTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_title = False
        self.skip_depth = 0
        self.title = ""
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.skip_depth += 1
        elif tag == "title":
            self.in_title = True

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.skip_depth:
            return
        text = " ".join(data.split())
        if not text:
            return
        if self.in_title and not self.title:
            self.title = text
        self.parts.append(text)


def fetch_site_answer(query):
    target = extract_site_target(query)
    if not target:
        return None

    req = urllib.request.Request(target, headers={"User-Agent": "Orbit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        content_type = resp.headers.get("Content-Type", "").lower()
        final_url = resp.geturl()
        raw = resp.read(250000)

    if "text/html" not in content_type:
        snippet = raw.decode("utf-8", errors="ignore")[:4000]
        site_text = snippet
        title = final_url
    else:
        parser = SimpleHTMLTextParser()
        parser.feed(raw.decode("utf-8", errors="ignore"))
        title = parser.title or final_url
        site_text = " ".join(parser.parts[:400])

    site_text = html.unescape(site_text).strip()
    if not site_text:
        return None

    site_text = site_text[:12000]
    payload = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": "You are reviewing a website from fetched page content. Answer directly, briefly, and concretely. Describe what the site appears to be, its likely purpose, and your impression of clarity/quality. If the evidence is limited, say so."},
            {"role": "user", "content": f"User question: {query}\n\nURL: {final_url}\nTitle: {title}\n\nFetched page text:\n{site_text}"},
        ],
        "max_tokens": 280,
        "temperature": 0.2,
    }).encode()
    llm_req = urllib.request.Request(
        f"{LLM_BASE}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(llm_req, timeout=60) as resp:
        data = json.loads(resp.read())
    content = data["choices"][0]["message"]["content"]
    timings = data.get("timings", {})
    cleaned = clean_browse_answer(content)
    return {
        "response": cleaned or content.strip(),
        "speed": timings.get("predicted_per_second", 0),
        "search_results": 1,
        "source": "site-fetch",
        "url": final_url,
    }


def extract_weather_location(query):
    text = query.strip().rstrip("?.! ")
    lowered = text.lower()
    for marker in [" in ", " for ", " at "]:
        if marker in lowered:
            idx = lowered.rfind(marker)
            return text[idx + len(marker):].strip()
    return "San Francisco"


def fetch_weather_answer(query):
    location = extract_weather_location(query)
    encoded = urllib.parse.quote(location)
    req = urllib.request.Request(f"https://wttr.in/{encoded}?format=j1", headers={"User-Agent": "mac-code"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read())

    current = (data.get("current_condition") or [{}])[0]
    nearest = (data.get("nearest_area") or [{}])[0]
    area_name = ((nearest.get("areaName") or [{}])[0].get("value")) or location
    region = ((nearest.get("region") or [{}])[0].get("value")) or ""
    condition = ((current.get("weatherDesc") or [{}])[0].get("value")) or "Unknown conditions"
    temp_f = current.get("temp_F")
    feels_f = current.get("FeelsLikeF")
    humidity = current.get("humidity")
    wind_mph = current.get("windspeedMiles")

    parts = [f"{area_name}{', ' + region if region and region != area_name else ''}: {condition}"]
    if temp_f:
        parts.append(f"{temp_f}F")
    if feels_f and feels_f != temp_f:
        parts.append(f"feels like {feels_f}F")
    if humidity:
        parts.append(f"humidity {humidity}%")
    if wind_mph:
        parts.append(f"wind {wind_mph} mph")

    return {"response": " | ".join(parts), "speed": 0, "search_results": 1}


def summarize_final_answer(query, draft):
    payload = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": "Rewrite the draft into a short, direct final answer for the user. Do not include reasoning, notes, bullet-point analysis, or chain-of-thought. Return only the answer."},
            {"role": "user", "content": f"Question: {query}\n\nDraft:\n{draft}"},
        ],
        "max_tokens": 220,
        "temperature": 0.1,
    }).encode()
    req = urllib.request.Request(
        f"{LLM_BASE}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    content = data["choices"][0]["message"]["content"]
    timings = data.get("timings", {})
    return clean_browse_answer(content) or content.strip(), timings

THREAD_DEFAULTS = {
    "web_browsing": WEB_BROWSING_DEFAULT,
}

MODEL_PRESETS = {
    "0.5b": {
        "id": "0.5b",
        "label": "Qwen 0.5B",
        "model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "description": "Fastest local smoke-test model",
        "browsingRecommended": True,
    },
    "9b": {
        "id": "9b",
        "label": "Qwen 9B",
        "model": "9b",
        "description": "Best general local assistant in this repo",
        "browsingRecommended": True,
    },
}


def quick_search_and_answer(query):
    """Fast path: DuckDuckGo search + single LLM call. ~3s total."""
    if is_weather_query(query):
        try:
            return fetch_weather_answer(query)
        except Exception:
            pass

    site_target = extract_site_target(query)
    if site_target:
        try:
            return fetch_site_answer(query)
        except Exception:
            pass

    if not HAS_DDGS:
        return None

    # Search — append today's date for time-sensitive queries
    from datetime import datetime
    search_query = f"{query} today {datetime.now().strftime('%B %d, %Y')}"

    try:
        results = DDGS().text(search_query, max_results=5)
        search_text = "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    except Exception:
        return None

    if not search_text.strip():
        return None

    from datetime import datetime
    today = datetime.now().strftime("%A, %B %d, %Y")

    # Single LLM call with search context
    payload = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": f"Today is {today}. Answer using the search results below. Extract specific dates, teams, scores, names, and numbers. Even if data is partial or abbreviated, expand it into a clear answer. Be direct and confident. Return only the final answer for the user. Do not show your reasoning or analysis."},
            {"role": "user", "content": f"Web search results:\n\n{search_text}\n\nBased on these results, answer: {query}"},
        ],
        "max_tokens": 1000,
        "temperature": 0.1,
    }).encode()

    req = urllib.request.Request(
        f"{LLM_BASE}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        d = json.loads(resp.read())

    content = d["choices"][0]["message"]["content"]
    timings = d.get("timings", {})
    cleaned = clean_browse_answer(content)
    if not cleaned:
        cleaned, refine_timings = summarize_final_answer(query, content)
        if refine_timings.get("predicted_per_second"):
            timings = refine_timings
    return {
        "response": cleaned or content,
        "speed": timings.get("predicted_per_second", 0),
        "search_results": len(results),
    }

LLM_URL = f"{LLM_BASE}/v1/chat/completions"


def resolve_picoclaw_binary():
    override = os.environ.get("PICOCLAW_BIN")
    candidates = [
        Path(override).expanduser() if override else None,
        REPO_ROOT / "picoclaw" / "build" / "picoclaw-darwin-arm64",
        Path("~/Desktop/qwen/picoclaw/build/picoclaw-darwin-arm64").expanduser(),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return str(candidate)
    return str((REPO_ROOT / "picoclaw" / "build" / "picoclaw-darwin-arm64").resolve())


PICOCLAW = resolve_picoclaw_binary()
ANSI_RE = re.compile(r'\x1b\[[0-9;]*m|\r')

current_model = None  # detected on first request


def normalize_model_id(alias):
    text = (alias or "").lower()
    if "0.5b" in text or "qwen2.5-0.5b" in text:
        return "0.5b"
    if "9b" in text:
        return "9b"
    if "35b" in text:
        return "35b"
    return alias.replace(".gguf", "").split("/")[-1] if alias else None

def get_current_model():
    global current_model
    try:
        req = urllib.request.Request(f"{LLM_BASE}/props")
        with urllib.request.urlopen(req, timeout=3) as r:
            d = json.loads(r.read())
        alias = d.get("model_alias", "") or d.get("model_path", "")
        current_model = normalize_model_id(alias)
    except:
        pass
    return current_model

def get_model_catalog():
    current = get_current_model()
    models = []
    for preset in MODEL_PRESETS.values():
        models.append({
            "id": preset["id"],
            "label": preset["label"],
            "description": preset["description"],
            "active": preset["id"] == current,
            "browsingRecommended": preset["browsingRecommended"],
        })
    return models


def stop_engine():
    subprocess.run(["pkill", "-f", f"{ENGINE_SCRIPT} --model"], capture_output=True)
    subprocess.run(["pkill", "-f", f"mlx_engine.py --model"], capture_output=True)


def swap_model(target):
    global current_model
    cfg = MODEL_PRESETS.get(target)
    if not cfg:
        return False, f"Model not found: {target}"
    stop_engine()
    time.sleep(1)

    cmd = [
        ENGINE_PYTHON,
        ENGINE_SCRIPT,
        "--model", cfg["model"],
        "--port", str(ENGINE_PORT),
    ]
    with open(ENGINE_LOG, "a") as log_file:
        subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=log_file,
            stdin=subprocess.DEVNULL,
            cwd=str(REPO_ROOT),
            start_new_session=True,
        )

    for i in range(30):
        time.sleep(2)
        try:
            req = urllib.request.Request(f"{LLM_BASE}/health")
            with urllib.request.urlopen(req, timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    current_model = target
                    return True, f"Switched to {cfg['label']}"
        except:
            pass
    return False, "Server failed to start"

class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        super().end_headers()

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path

        if path == "/api/chat":
            self._handle_chat()
        elif path == "/api/agent":
            self._handle_agent_fast()
        elif path == "/api/swap":
            self._handle_swap()
        elif path == "/api/preferences":
            self._handle_preferences()
        elif path == "/api/status":
            self._handle_status()
        else:
            self.send_error(404)

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _handle_chat(self):
        """Proxy streaming chat to llama-server."""
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)

        try:
            req = urllib.request.Request(
                LLM_URL, data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                upstream_type = resp.headers.get("Content-Type", "").lower()
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if "application/json" in upstream_type else "text/event-stream")
                self._cors_headers()
                self.end_headers()

                while True:
                    chunk = resp.read(1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()

        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())

    def _handle_agent_fast(self):
        """Fast agent: direct DuckDuckGo search + LLM (~3s), fallback to PicoClaw."""
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        message = body.get("message", "")
        preferences = body.get("preferences") or {}

        if not preferences.get("web_browsing", THREAD_DEFAULTS["web_browsing"]):
            self._handle_agent_picoclaw(body)
            return

        # Try fast path first
        try:
            result = quick_search_and_answer(message)
            if result and result.get("response"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({
                    "response": result["response"],
                    "speed": result.get("speed", 0),
                    "method": "fast",
                }).encode())
                return
        except Exception as e:
            print(f"  Fast search failed: {e}, falling back to PicoClaw")

        # Fallback to PicoClaw
        self._handle_agent_picoclaw(body)

    def _handle_agent_picoclaw(self, body):
        """Fallback: Route through PicoClaw agent."""
        message = body.get("message", "")
        session = body.get("session", f"web-{int(time.time())}")

        try:
            result = subprocess.run(
                [PICOCLAW, "agent", "-m", message, "-s", session],
                capture_output=True, text=True, timeout=120,
            )
            clean = ANSI_RE.sub('', result.stdout)
            parts = clean.split("\U0001f99e")
            response = parts[-1].strip() if len(parts) >= 2 else clean.strip()

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"response": response, "method": "picoclaw"}).encode())

        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())

    def _handle_agent_old(self):
        """Route through PicoClaw agent with live log streaming via SSE."""
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        message = body.get("message", "")
        session = body.get("session", f"web-{int(time.time())}")

        # Log patterns to detect phases
        PHASE_MAP = {
            "processing message": "reading message",
            "llm_request": "thinking",
            "tool_call": "calling tool",
            "web_search": "searching the web",
            "duckduckgo": "searching DuckDuckGo",
            "web_fetch": "fetching page",
            "tool_result": "got results",
            "context_compress": "compressing context",
            "turn_end": "finishing up",
        }

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._cors_headers()
            self.end_headers()

            # Run PicoClaw with debug flag for live logs
            proc = subprocess.Popen(
                [PICOCLAW, "agent", "-m", message, "-s", session, "-d"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )

            all_output = []
            for line in proc.stdout:
                all_output.append(line)
                clean = ANSI_RE.sub('', line).strip()

                # Detect phase from log line
                lower = clean.lower()
                for keyword, phase in PHASE_MAP.items():
                    if keyword in lower:
                        # Send log event to browser
                        event = json.dumps({"type": "log", "phase": phase, "detail": clean[:80]})
                        self.wfile.write(f"data: {event}\n\n".encode())
                        self.wfile.flush()
                        break

            proc.wait(timeout=120)

            # Parse final response
            full = "".join(all_output)
            clean = ANSI_RE.sub('', full)
            parts = clean.split("\U0001f99e")
            if len(parts) >= 2:
                response = parts[-1].strip()
            else:
                response = ""

            # Send final response
            event = json.dumps({"type": "response", "response": response, "session": session})
            self.wfile.write(f"data: {event}\n\n".encode())
            self.wfile.write("data: [DONE]\n\n".encode())
            self.wfile.flush()

        except subprocess.TimeoutExpired:
            proc.kill()
            event = json.dumps({"type": "error", "error": "Agent timeout"})
            self.wfile.write(f"data: {event}\n\n".encode())
            self.wfile.write("data: [DONE]\n\n".encode())
            self.wfile.flush()

        except Exception as e:
            try:
                event = json.dumps({"type": "error", "error": str(e)})
                self.wfile.write(f"data: {event}\n\n".encode())
                self.wfile.write("data: [DONE]\n\n".encode())
                self.wfile.flush()
            except:
                pass

    def _handle_swap(self):
        """Swap to a different model."""
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        target = body.get("model", "")

        if target not in MODEL_PRESETS:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"Unknown model: {target}."}).encode())
            return

        cur = get_current_model()
        if cur == target:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "message": f"Already on {MODEL_PRESETS[target]['label']}", "model": target}).encode())
            return

        print(f"  Swapping to {MODEL_PRESETS[target]['label']}...")
        ok, msg = swap_model(target)

        self.send_response(200 if ok else 500)
        self.send_header("Content-Type", "application/json")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"ok": ok, "message": msg, "model": target}).encode())

    def _handle_preferences(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"defaults": THREAD_DEFAULTS}).encode())

    def _handle_status(self):
        """Return current model and server status."""
        cur = get_current_model()
        active = MODEL_PRESETS.get(cur)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({
            "model": cur,
            "name": active["label"] if active else (cur or "unknown"),
            "ctx": 0,
            "models": get_model_catalog(),
            "defaults": THREAD_DEFAULTS,
        }).encode())

    def do_GET(self):
        """Serve static files from web/ directory or lightweight status JSON."""
        if self.path == "/api/status":
            self._handle_status()
            return
        if self.path == "/" or self.path == "":
            self.path = "/index.html"
        return SimpleHTTPRequestHandler.do_GET(self)

    def log_message(self, format, *args):
        """Minimal logging."""
        msg = format % args
        if "favicon" not in msg:
            print(f"  {msg}")

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"\n  🍎 mac code web server")
    print(f"  http://{HOST}:{PORT}")
    print(f"  LLM:   {LLM_BASE}")
    print(f"  Agent: PicoClaw ({PICOCLAW})")
    print()
    HTTPServer((HOST, PORT), Handler).serve_forever()
