"""Shared helpers: atomic writes, append-only records, the response cache and
the provenance-logging API wrappers. See README.
"""

import os
import json
import time
import hashlib
from datetime import datetime, timezone

# ---------- hashing / prompts ----------
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def load_prompt(path: str):
    """Read a prompt file; return (text, checksum) so the checksum is meaningful."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return text, sha256_text(text)

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

# ---------- atomic writes ----------
def atomic_write_text(path: str, text: str):
    """Write a file in one step, so a crash cannot leave it half written."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass          # nothing useful to do if cleanup itself fails

def atomic_write_json(path: str, obj):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))

# ---------- append-only records with resume ----------
class JsonlSink:
    """Append-only record store. On open it reads existing ids, so a re-run
    skips finished work. One flush+fsync per record: a crash costs one line."""

    def __init__(self, path: str, id_key: str = "id"):
        self.path = path
        self.id_key = id_key
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._seen = self._load_seen_ids()

    def _load_seen_ids(self):
        seen = set()
        if not os.path.exists(self.path):
            return seen
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if self.id_key in rec:
                        seen.add(rec[self.id_key])
                except json.JSONDecodeError:
                    continue  # tolerate a torn last line from a past crash
        return seen

    def has(self, record_id) -> bool:
        return record_id in self._seen

    def append(self, record: dict):
        rid = record.get(self.id_key)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if rid is not None:
            self._seen.add(rid)

    def count(self) -> int:
        return len(self._seen)

# ---------- raw-response cache ----------
class ResponseCache:
    """Disk cache of raw API responses keyed by the exact request.
    Delete the folder to force fresh calls."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _key(self, request: dict) -> str:
        return sha256_text(json.dumps(request, sort_keys=True, ensure_ascii=False))

    def get(self, request: dict):
        """The cached entry for this request, or None."""
        p = os.path.join(self.cache_dir, self._key(request) + ".json")
        if not os.path.exists(p):
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def put(self, request: dict, response: dict, max_stored_chars: int = 2000):
        """Key on the FULL request, store a redacted copy. See README."""
        key = self._key(request)
        stored = json.loads(json.dumps(request))  # deep copy
        for msg in stored.get("messages", []):
            content = msg.get("content")
            if isinstance(content, str) and len(content) > max_stored_chars:
                msg["content"] = {
                    "_redacted": True,
                    "sha256": sha256_text(content),
                    "chars": len(content),
                    "head": content[:400],
                }
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        url = part.get("image_url", {}).get("url")
                        if isinstance(url, str) and len(url) > max_stored_chars:
                            part["image_url"] = {"_redacted": True,
                                                 "sha256": sha256_text(url),
                                                 "chars": len(url)}
                        t = part.get("text")
                        if isinstance(t, str) and len(t) > max_stored_chars:
                            part["text"] = {"_redacted": True,
                                            "sha256": sha256_text(t),
                                            "chars": len(t),
                                            "head": t[:400]}
        p = os.path.join(self.cache_dir, key + ".json")
        atomic_write_json(p, {"request": stored, "response": response,
                              "cached_at": utc_now()})

# ---------- chat wrapper (cache + retry + provenance) ----------
def chat_completion(client, *, model, system, user, temperature, seed,
                    max_tokens, cache: ResponseCache = None,
                    max_backoff_retries: int = 6):
    """Call the chat API; return (text, provenance). Retries on failure."""
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,   # not max_completion_tokens: ignored here
        "temperature": temperature,
        "seed": seed,
    }

    if cache is not None:
        hit = cache.get(request)
        if hit is not None:
            resp = hit.get("response") or {}
            if "text" in resp:
                return resp["text"], resp.get("provenance", {})

    delay = 2.0
    last_err = None
    for _ in range(max_backoff_retries):
        try:
            r = client.chat.completions.create(**request)
            text = (r.choices[0].message.content or "").strip()
            provenance = {
                "model": model,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
                "prompt_system_sha256": sha256_text(system),
                "prompt_user_sha256": sha256_text(user),
                "response_id": getattr(r, "id", None),
                "system_fingerprint": getattr(r, "system_fingerprint", None),
                "finish_reason": r.choices[0].finish_reason,
                "usage": r.usage.model_dump() if getattr(r, "usage", None) else None,
                "created_at": utc_now(),
            }
            if cache is not None:
                cache.put(request, {"text": text, "provenance": provenance})
            return text, provenance
        except Exception as e:
            # A wrong API key, an unknown model name, or a malformed request
            # will never succeed on retry. Rate limits and server errors will.
            if getattr(e, "status_code", None) in (400, 401, 403, 404, 422):
                raise
            last_err = e
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"chat_completion failed after retries: {last_err}")

# ---------- drop / statistics logger ----------
class DropLog:
    """Append-only log of every discarded item, with its stage and reason.
    This is where the construction statistics come from."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def record(self, item_id, stage, role, reason, extra=None):
        entry = {"id": item_id, "stage": stage, "role": role,
                 "reason": reason, "extra": extra or {}, "at": utc_now()}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

# ---------- vision wrapper (cache + retry + provenance) ----------
def vision_completion(client, *, model, system, user_text, image_b64=None,
                      temperature, seed, max_tokens, cache: ResponseCache = None,
                      kind="vision", max_backoff_retries: int = 6):
    """Call the vision API with an optional page image; return (text, finish_reason).
    length means the reading was cut off, not wrong."""
    content = [{"type": "text", "text": user_text}]
    if image_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
        })

    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "kind": kind,            # cache key only; removed before sending
    }

    if cache is not None:
        hit = cache.get(request)
        if hit is not None:
            resp = hit.get("response", {})
            if isinstance(resp, dict) and "text" in resp:
                return resp["text"], resp.get("finish_reason")

    payload = {k: v for k, v in request.items() if k != "kind"}

    delay = 3.0
    last_err = None
    for _ in range(max_backoff_retries):
        try:
            r = client.chat.completions.create(**payload)
            text = (r.choices[0].message.content or "").strip()
            finish_reason = r.choices[0].finish_reason

            provenance = {
                "model": model,
                "kind": kind,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
                "prompt_system_sha256": sha256_text(system),
                "prompt_user_sha256": sha256_text(user_text),
                "image_sha256": sha256_text(image_b64) if image_b64 else None,
                "response_id": getattr(r, "id", None),
                "system_fingerprint": getattr(r, "system_fingerprint", None),
                "finish_reason": finish_reason,
                "usage": r.usage.model_dump() if getattr(r, "usage", None) else None,
                "created_at": utc_now(),
            }

            if cache is not None:
                cache.put(request, {
                    "text": text,
                    "finish_reason": finish_reason,
                    "provenance": provenance,
                })
            return text, finish_reason
        except Exception as e:
            if getattr(e, "status_code", None) in (400, 401, 403, 404, 422):
                raise   # client errors never resolve on retry
            last_err = e
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"vision_completion({kind}) failed after retries: {last_err}")