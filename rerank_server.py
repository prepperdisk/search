#!/usr/bin/env python3
"""Prepper Disk reranking service.

Scores how well each passage answers a question, using the same MiniLM
cross-encoder the search page runs in the browser. The page sends work here
when the visitor's browser can't run the model at full speed itself (Safari 27
and every iPhone/iPad browser turn their fast compilers off on plain-http
pages, which makes in-browser scoring about 20 times slower).

One search is scored at a time, so a crowd can't take over the Pi: a request
that can't start within BUSY_WAIT seconds gets HTTP 503 {"busy": true}, and
the page then keeps its keyword order.

  POST /rerank/score   {"question": "...", "passages": ["...", ...]}
                    -> {"scores": [...], "ms": 812}
  GET  /rerank/health -> {"ok": true, ...}

Listens on 127.0.0.1 only; nginx passes /rerank/ through to it.
Settings come from environment variables (see the systemd unit).
"""
import json, os, sys, threading, time, unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort

MODEL_DIR = os.environ.get("RERANK_MODEL_DIR", "/opt/prepper-rerank/model")
HOST = os.environ.get("RERANK_HOST", "127.0.0.1")
PORT = int(os.environ.get("RERANK_PORT", "8899"))
THREADS = int(os.environ.get("RERANK_THREADS", "3"))       # leave a core for nginx and kiwix-serve
BUSY_WAIT = float(os.environ.get("RERANK_BUSY_WAIT", "3"))  # seconds to wait for a turn before saying busy
BATCH = 8           # passages per model call, as in the browser
MAX_LEN = 256       # tokens per question+passage pair, as in the browser
MAX_PASSAGES = 32
MAX_PASSAGE_CHARS = 1500
MAX_QUESTION_CHARS = 400
MAX_BODY = 128 * 1024


class BertTokenizer:
    """The model's tokenizer (BERT WordPiece), in plain Python, read from the
    model's tokenizer.json. Written out here so the service needs no tokenizer
    package: it gives the same token ids as the Hugging Face one."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        model = cfg["model"]
        self.vocab = model["vocab"]
        self.unk = self.vocab[model.get("unk_token", "[UNK]")]
        self.prefix = model.get("continuing_subword_prefix", "##")
        self.max_word = model.get("max_input_chars_per_word", 100)
        norm = cfg.get("normalizer") or {}
        self.lower = norm.get("lowercase", True)
        strip = norm.get("strip_accents")
        self.strip_accents = self.lower if strip is None else strip
        self.clean = norm.get("clean_text", True)
        self.cjk = norm.get("handle_chinese_chars", True)
        self.cls, self.sep = self.vocab["[CLS]"], self.vocab["[SEP]"]
        self.pad = self.vocab.get("[PAD]", 0)

    @staticmethod
    def _is_cjk(cp):
        return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or
                0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B920 <= cp <= 0x2CEAF or
                0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)

    @staticmethod
    def _is_punct(ch):
        cp = ord(ch)
        if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
            return True
        return unicodedata.category(ch).startswith("P")

    def _normalize(self, text):
        out = []
        for ch in text:
            cp = ord(ch)
            if self.clean:
                if cp == 0 or cp == 0xFFFD:
                    continue
                if ch in "\t\n\r" or ch.isspace():
                    out.append(" ")
                    continue
                if unicodedata.category(ch) in ("Cc", "Cf", "Cn", "Co"):
                    continue
            if self.cjk and self._is_cjk(cp):
                out.append(" " + ch + " ")
            else:
                out.append(ch)
        text = "".join(out)
        if self.strip_accents:
            text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        return text.lower() if self.lower else text

    def _words(self, text):
        for chunk in text.split():
            word = []
            for ch in chunk:
                if self._is_punct(ch):
                    if word:
                        yield "".join(word)
                        word = []
                    yield ch
                else:
                    word.append(ch)
            if word:
                yield "".join(word)

    def _pieces(self, word):
        if len(word) > self.max_word:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end = len(word)
            found = None
            while end > start:
                piece = word[start:end] if start == 0 else self.prefix + word[start:end]
                found = self.vocab.get(piece)
                if found is not None:
                    break
                end -= 1
            if found is None:
                return [self.unk]
            ids.append(found)
            start = end
        return ids

    def ids(self, text):
        out = []
        for word in self._words(self._normalize(text)):
            out.extend(self._pieces(word))
        return out


tok = BertTokenizer(os.path.join(MODEL_DIR, "tokenizer.json"))
PAD_ID = tok.pad

if hasattr(ort, "disable_telemetry_events"):
    try:
        ort.disable_telemetry_events()   # an offline device has nowhere to send any
    except Exception:
        pass

opts = ort.SessionOptions()
opts.intra_op_num_threads = THREADS
opts.inter_op_num_threads = 1
session = ort.InferenceSession(os.path.join(MODEL_DIR, "onnx", "model_quantized.onnx"), opts,
                               providers=["CPUExecutionProvider"])
INPUTS = {i.name for i in session.get_inputs()}

turn = threading.Lock()       # one search at a time
stats = {"served": 0, "busy": 0, "last_ms": None, "started": time.time()}


def encode_pair(question, passage):
    """Token ids and segment ids for [CLS] question [SEP] passage [SEP], cut to
    MAX_LEN by trimming the end of the passage."""
    q = tok.ids(question)[:MAX_LEN // 2]
    p = tok.ids(passage)[:max(0, MAX_LEN - len(q) - 3)]
    ids = [tok.cls] + q + [tok.sep] + p + [tok.sep]
    types = [0] * (len(q) + 2) + [1] * (len(p) + 1)
    return ids, types


def score(question, passages):
    out = []
    for i in range(0, len(passages), BATCH):
        pairs = [encode_pair(question, p) for p in passages[i:i + BATCH]]
        width = max(len(ids) for ids, _ in pairs)
        input_ids = np.full((len(pairs), width), PAD_ID, dtype=np.int64)
        mask = np.zeros((len(pairs), width), dtype=np.int64)
        types = np.zeros((len(pairs), width), dtype=np.int64)
        for row, (ids, tt) in enumerate(pairs):
            input_ids[row, :len(ids)] = ids
            mask[row, :len(ids)] = 1
            types[row, :len(tt)] = tt
        feeds = {"input_ids": input_ids, "attention_mask": mask, "token_type_ids": types}
        logits = session.run(None, {k: v for k, v in feeds.items() if k in INPUTS})[0]
        out.extend(float(x) for x in logits[:, 0])
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "prepper-rerank"

    def log_message(self, fmt, *args):
        pass  # requests are summarised in stats; nginx keeps the access log

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/health"):
            return self.reply(200, {"ok": True, "threads": THREADS, "served": stats["served"],
                                    "busy_replies": stats["busy"], "last_ms": stats["last_ms"],
                                    "uptime_s": round(time.time() - stats["started"])})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/score"):
            return self.reply(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                return self.reply(413, {"error": "request too large or empty"})
            req = json.loads(self.rfile.read(length))
            question = str(req.get("question", ""))[:MAX_QUESTION_CHARS].strip()
            passages = req.get("passages")
            if not question or not isinstance(passages, list) or not passages:
                return self.reply(400, {"error": "need a question and a list of passages"})
            passages = [str(p)[:MAX_PASSAGE_CHARS] for p in passages[:MAX_PASSAGES]]
        except (ValueError, TypeError):
            return self.reply(400, {"error": "bad JSON"})
        if not turn.acquire(timeout=BUSY_WAIT):
            stats["busy"] += 1
            return self.reply(503, {"busy": True})
        try:
            t0 = time.perf_counter()
            scores = score(question, passages)
            ms = round((time.perf_counter() - t0) * 1000)
        except Exception as e:  # keep serving; the page falls back to keyword order
            return self.reply(500, {"error": str(e)[:200]})
        finally:
            turn.release()
        stats["served"] += 1
        stats["last_ms"] = ms
        self.reply(200, {"scores": scores, "ms": ms})


def main():
    t0 = time.perf_counter()
    score("warm up", ["This first run loads the model into memory."] * 2)
    print(f"prepper-rerank: onnxruntime {ort.__version__}, numpy {np.__version__}, vocabulary {len(tok.vocab)} tokens", flush=True)
    print(f"prepper-rerank: model ready in {time.perf_counter() - t0:.1f} s, {THREADS} threads, "
          f"listening on {HOST}:{PORT}", flush=True)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
