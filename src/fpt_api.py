"""Chat backend for the FPT AI Marketplace (OpenAI-compatible API), used by src/llm_asqp.py and src/llm_views.py with --backend fpt.

Safety rules:
- the key is read from FPT_API_KEY (environment or .env) and is never printed, logged or stored;
- the price of the model is read from the public model list before the first call and every PRICE_EVERY seconds. The run stops when the price is not 0,
  unless FPT_MAX_USD (default 0) allows spending; then the tokens of this ledger times the listed price are held below that cap;
- every call is written to outputs/_fpt_ledger.tsv (time, model, prompt and completion tokens, listed USD);
- calls are spaced to stay below the request limit (--rpm); after a refusal for the limit (HTTP 429) no call is sent for LIMIT_PAUSE seconds;
- answers are streamed, because a request can wait more than a minute in the queue of the server and a proxy would cut a silent connection;
- seed and top_k are not sent: the server ignored both when tested on 2026-12-26 (top_k 1 gave different answers), so the runs are not reproducible call by call;
- an answer with reasoning tokens stops the run: thinking must be off, as for every other labeller of the study.
Answers are handed back one by one as they arrive, so the caller can cache each of them and a stopped run continues where it was.
"""
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aug.quadra import load_env  # noqa: E402

BASE = "https://mkp-api.fptcloud.com/v1"
LEDGER = ROOT / "outputs/_fpt_ledger.tsv"
PRICE_EVERY = 120
LIMIT_PAUSE, LIMIT_TRIES = 60, 60  # the server asks for 60 s after a 429; a request gives up after this many of them
RETRY = (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524)
HEAD = {"Content-Type": "application/json", "User-Agent": "python-client"}
CONNECT_S = 5  # some connections to the host are dropped without an answer; the default would wait 75 s for each of them
_local = threading.local()


def _read_stream(r):
    """The server-sent events of one streamed answer put together as the JSON text of a normal answer."""
    out, finish, reasoning, res = {}, {}, "", {"usage": None, "model": None}
    for line in r:
        line = line.decode(errors="replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        if "error" in d:
            raise OSError(f"error inside the stream: {str(d['error'])[:200]}")
        res["usage"], res["model"] = d.get("usage") or res["usage"], d.get("model") or res["model"]
        for c in d.get("choices") or []:
            delta = c.get("delta") or {}
            out[c["index"]] = out.get(c["index"], "") + (delta.get("content") or "")
            reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
            finish[c["index"]] = c.get("finish_reason") or finish.get(c["index"])
    if not out or not all(finish.get(i) for i in out) or not res["usage"]:
        raise OSError("the stream ended before the answer was complete")
    res["choices"] = [{"index": i, "finish_reason": finish[i], "message": {"content": out[i], "reasoning_content": reasoning}} for i in sorted(out)]
    return json.dumps(res)


def http_json(method, path, timeout, body=None, headers=None):
    """(status, body text) over one kept-alive connection per thread; opening it is tried up to 6 times, CONNECT_S seconds each. OSError when the request fails."""
    u = urllib.parse.urlsplit(BASE)
    for fresh in (False, True):  # a kept connection may have been closed by the server: then one try with a new one
        conn = getattr(_local, "conn", None)
        reused = conn is not None and not fresh
        if not reused:
            for i in range(6):
                conn = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.netloc, timeout=CONNECT_S)
                try:
                    conn.connect()
                    break
                except OSError:
                    conn.close()
                    if i == 5:
                        raise
            _local.conn = conn
        conn.sock.settimeout(timeout)
        try:
            conn.request(method, u.path + path, body, {**HEAD, **(headers or {})})
            r = conn.getresponse()
            if r.status == 200 and body and b'"stream": true' in body:
                text = _read_stream(r)
            else:
                text = r.read().decode(errors="replace")
            if r.will_close:
                conn.close()
                _local.conn = None
            return r.status, text
        except (http.client.HTTPException, OSError) as e:
            conn.close()
            _local.conn = None
            if not (reused and isinstance(e, (http.client.RemoteDisconnected, ConnectionError, BrokenPipeError))):
                raise OSError(f"{type(e).__name__}: {e}") from e


FATAL, TIME_UP, TRANSIENT = 3, 4, 5  # exit codes: do not try again (price, key, refused request) / FPT_DEADLINE reached / server trouble, worth another try


class Stop(Exception):
    """A reason to end the run; what has been answered so far stays in the cache."""

    def __init__(self, msg, code=FATAL):
        super().__init__(msg)
        self.code = code


def listed_price(model, tries=5):
    """(USD per input token, USD per output token) from the public model list."""
    for i in range(tries):
        try:
            data = json.loads(http_json("GET", "/models", 60)[1])["data"]
            hit = [m for m in data if m["id"] == model]
            if not hit:
                raise Stop(f"{model} is not in the model list any more")
            return float(hit[0]["pricing"]["prompt"]), float(hit[0]["pricing"]["completion"])
        except (OSError, ValueError, KeyError) as e:
            err = e
            time.sleep(5 * (i + 1))
    raise Stop(f"the price of {model} could not be read ({type(err).__name__}): not calling without knowing it", TRANSIENT)


def spent(model):
    if not LEDGER.exists():
        return 0.0
    return sum(float(p[4]) for p in (line.rstrip("\n").split("\t") for line in open(LEDGER, encoding="utf-8")) if len(p) == 5 and p[1] == model)


class Client:
    def __init__(self, model, rpm=90, workers=16, timeout=300):
        load_env(ROOT / ".env")
        self.key = os.environ.get("FPT_API_KEY", "")
        if not self.key:
            raise SystemExit("FPT_API_KEY is not set")
        self.model, self.gap, self.workers, self.timeout = model, 60.0 / rpm, workers, timeout
        self.cap = float(os.environ.get("FPT_MAX_USD", "0"))
        self.lock, self.next_t, self.stop = threading.Lock(), 0.0, threading.Event()
        self.usd, self.price, self.price_t = spent(model), (0.0, 0.0), 0.0
        self.deadline = float(os.environ.get("FPT_DEADLINE", "inf"))  # unix time after which no new request is sent
        self.stats = {"calls": 0, "retries": 0, "limited": 0, "prompt_tokens": 0, "completion_tokens": 0, "cut_at_cap": 0, "served_as": []}
        try:
            self.check_price()
        except Stop as e:
            print(f"fpt: {e}", flush=True)
            sys.exit(e.code)
        print(f"fpt: {model}, listed price {self.price[0] * 1e6:g} / {self.price[1] * 1e6:g} USD per million tokens, cap {self.cap:g} USD", flush=True)

    def check_price(self):
        if time.time() > self.deadline:
            raise Stop("time limit of this job", TIME_UP)
        if time.time() - self.price_t > PRICE_EVERY:
            self.price, self.price_t = listed_price(self.model), time.time()
        if any(self.price) and self.usd >= self.cap:
            raise Stop(f"{self.model} is no longer free (USD per token {self.price}) and FPT_MAX_USD={self.cap:g} is reached: stopped")

    def _wait_turn(self):
        while True:
            if self.stop.is_set():
                raise Stop("stopped")
            with self.lock:
                now = time.time()
                if now >= self.next_t:
                    self.next_t = now + self.gap
                    return
                d = self.next_t - now
            time.sleep(min(d, 1))

    def chat(self, prompt, temperature, max_tokens, n=1, top_p=None):
        """One request; returns {outputs, finish, usage, model}."""
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens, "n": n,
                "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
        if top_p is not None:
            body["top_p"] = top_p
        err, attempt, limited = "", 0, 0
        while attempt < 8 and limited < LIMIT_TRIES:
            self._wait_turn()
            code = 0
            try:
                code, text = http_json("POST", "/chat/completions", self.timeout, json.dumps(body).encode(), {"Authorization": f"Bearer {self.key}"})
                if code != 200:
                    err = f"HTTP {code}: {text[:200].replace(self.key, '<key>')}"
                    if code not in RETRY:
                        raise Stop(f"the API refused the request ({err})")
                    raise OSError(err)
                d = json.loads(text)
                outs = [c["message"].get("content") or "" for c in sorted(d["choices"], key=lambda c: c["index"])]
                if len(outs) != n or (not all(outs) and attempt < 3):  # an answer that stays empty is kept: it counts as an answer without labels
                    raise ValueError(f"{sum(map(bool, outs))} answers with text instead of {n}")
                break
            except (OSError, ValueError, KeyError) as e:  # timeouts and dropped connections are OSErrors
                err = f"{type(e).__name__}: {e}"
                print(f"fpt: retry {attempt + limited + 1} after {err[:160]}", flush=True)
            with self.lock:
                self.stats["retries"] += 1
                if code == 429:  # the limit is shared: every thread waits, and the request does not count as failed
                    self.stats["limited"] += 1
                    self.next_t = max(self.next_t, time.time() + LIMIT_PAUSE)
            if code == 429:
                limited += 1
                continue
            attempt += 1
            for _ in range(min(120, 4 * 2 ** (attempt - 1))):
                if self.stop.is_set():
                    raise Stop("stopped")
                time.sleep(1)
        else:
            raise Stop(f"a request failed {attempt + limited} times (last: {err})", TRANSIENT)
        u = d.get("usage") or {}
        pin, pout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        usd = pin * self.price[0] + pout * self.price[1]
        finish = [c.get("finish_reason") for c in sorted(d["choices"], key=lambda c: c["index"])]
        with self.lock:
            self.usd += usd
            s = self.stats
            s["calls"] += 1
            s["prompt_tokens"] += pin
            s["completion_tokens"] += pout
            s["cut_at_cap"] += finish.count("length")
            if d.get("model") not in s["served_as"]:
                s["served_as"].append(d.get("model"))
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with open(LEDGER, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{self.model}\t{pin}\t{pout}\t{usd:.6f}\n")
        if (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or any(c["message"].get("reasoning_content") for c in d["choices"]) or any("<think>" in o for o in outs):
            raise Stop("the answer holds reasoning tokens although thinking is off", TRANSIENT)
        return {"outputs": outs, "finish": finish, "usage": u, "model": d.get("model")}

    def run(self, jobs, label=""):
        """jobs = [(name, kwargs of chat)]; yields (name, answer) as the answers arrive. On a Stop, the answers in flight are still yielded, then it is raised."""
        t0, done, todo, stopped = time.time(), 0, iter(jobs), None
        with ThreadPoolExecutor(self.workers) as pool:
            fut = {}
            while True:
                while stopped is None and len(fut) < 2 * self.workers and (j := next(todo, None)) is not None:
                    fut[pool.submit(self.chat, **j[1])] = j[0]
                if not fut:
                    break
                for f in wait(fut, return_when=FIRST_COMPLETED).done:
                    name = fut.pop(f)
                    try:
                        ans = f.result()
                    except Stop as e:
                        if stopped is None:
                            stopped = e
                            self.stop.set()
                        continue
                    done += 1
                    yield name, ans
                    if done % 50 == 0 or done == len(jobs):
                        print(f"fpt {label}: {done}/{len(jobs)} calls, {time.time() - t0:.0f}s, {self.stats['retries']} retries, {self.stats['cut_at_cap']} cut", flush=True)
                if stopped is None:
                    try:
                        self.check_price()
                    except Stop as e:
                        stopped = e
                        self.stop.set()
        if stopped is not None:
            print(f"fpt: {stopped} ({done}/{len(jobs)} calls of this part are cached)", flush=True)
            sys.exit(stopped.code)
