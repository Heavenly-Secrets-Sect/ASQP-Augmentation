"""Chat backend for FPT Token Factory, the former FPT AI Marketplace (OpenAI-compatible API), used by src/llm_asqp.py and src/llm_views.py with --backend fpt.

Safety rules:
- the key is read from FPT_API_KEY (environment or .env) and is never printed, logged or stored;
- the price of the model is read before the first call and every PRICE_EVERY seconds: the public model list, and, because that list gives the price before
  discount, the public page of the model, which must show 100% OFF with an input and an output price of $0.00. The offer ends at 00:00 on 2026-12-29
  (Vietnam), so no call is made after FREE_UNTIL whatever the page says. The run stops when the price is not 0,
  unless FPT_MAX_USD (default 0) allows spending; then the tokens of this ledger times the listed price are held below that cap;
- a second key may be given in FPT_API_KEY_B (FPT agreed on 2026-12-27 to the use of two accounts for this work): each key has its own rate, and a key
  that the server refuses (401, 402, 403) is left out while the other one goes on;
- every call is written to outputs/_fpt_ledger.tsv (time, model, prompt and completion tokens, listed USD);
- calls are spaced to stay below the request limit of the key, which the server changes without notice (100, then 15 per minute on 2026-12-26): see Rate;
- answers are streamed, because a request can wait more than a minute in the queue of the server and a proxy would cut a silent connection;
- seed and top_k are not sent: the server ignored both when tested on 2026-12-26 (top_k 1 gave different answers), so the runs are not reproducible call by call;
- an answer with reasoning tokens stops the run: thinking must be off, as for every other labeller of the study.
Answers are handed back one by one as they arrive, so the caller can cache each of them and a stopped run continues where it was.
"""
import fcntl
import html
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aug.quadra import load_env  # noqa: E402

BASE = "https://token-api.fpt.ai/v1"  # until 2026-12-27 00:14: https://mkp-api.fptcloud.com/v1 (the account was moved to the new platform of FPT)
OFFER = "https://factory.fpt.ai/models/"  # + model id in lower case
FREE_UNTIL = 1798476300  # 2026-12-28 23:45 in Vietnam
LEDGER = ROOT / "outputs/_fpt_ledger.tsv"
RATE_FILE = ROOT / "outputs/_fpt_rate.json"
PRICE_EVERY = 120
LIMIT_PAUSE, LIMIT_TRIES = 60, 60  # the server asks for 60 s after a 429; a request gives up after this many of them
HOLD, HOLD_MAX = 900, 1800  # seconds after a refusal before the rate jumps up again: at first / at most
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


def free_now(model):
    """True when the page of the model shows a discount of 100 % and $0.00 for input and output."""
    req = urllib.request.Request(OFFER + model.lower(), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as f:
        text = f.read().decode(errors="replace")
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<(script|style).*?</\1>", "", text))).split())
    return bool(re.search(r"Pricing 100% OFF (?:Cached \$[\d.]+ \$0\.00/M tokens )?Input \$[\d.]+ \$0\.00/M tokens Output \$[\d.]+ \$0\.00/M tokens", text))


def listed_price(model, tries=5):
    """(USD per input token, USD per output token) from the public model list, or (0, 0) while the page of the model offers it for nothing."""
    for i in range(tries):
        try:
            data = json.loads(http_json("GET", "/models", 60)[1])["data"]
            hit = [m for m in data if m["id"] == model]
            if not hit:
                raise Stop(f"{model} is not in the model list any more")
            price = float(hit[0]["pricing"]["prompt"]), float(hit[0]["pricing"]["completion"])
            return (0.0, 0.0) if any(price) and time.time() < FREE_UNTIL and free_now(model) else price
        except (OSError, ValueError, KeyError) as e:
            err = e
            time.sleep(5 * (i + 1))
    raise Stop(f"the price of {model} could not be read ({type(err).__name__}): not calling without knowing it", TRANSIENT)


def spent(model):
    if not LEDGER.exists():
        return 0.0
    return sum(float(p[4]) for p in (line.rstrip("\n").split("\t") for line in open(LEDGER, encoding="utf-8")) if len(p) == 5 and p[1] == model)


class Rate:
    """The request rate of the key, shared by every process through RATE_FILE.

    Down: a refusal (HTTP 429) stops all calls for LIMIT_PAUSE seconds and sets the rate to 94 % of the limit named in the message (80 % of the present
    rate when no limit is named or the rate was already below it). Refusals of calls sent before the last change only prolong the pause.
    Up: successful answers do not tell the limit, a refusal names it. So after HOLD seconds without a refusal the rate jumps to `top`: either the limit was
    raised and the rate stays there, or one refusal tells the present limit and the rate goes to 94 % of it (back to the rate before the jump when no limit
    is named). A jump that finds no higher limit doubles the wait before the next one (HOLD_MAX at most); one that does resets it. A jump costs one pause.
    """

    def __init__(self, model, top, number=1):
        self.name = f"{BASE} {model}" + (f" key {number}" if number > 1 else "")
        self.number, self.top = number, float(top)

    def _update(self, f):
        """f(state) under a lock that holds across processes; the state is written back."""
        RATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(RATE_FILE, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0)
            try:
                every = json.loads(fh.read() or "{}")
            except ValueError:
                every = {}
            s = every.setdefault(self.name, {"rpm": self.top, "limit": None, "next": 0.0, "changed": time.time(), "hold": HOLD, "before": None})
            out = f(s)
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps(every))
        return out

    def _slot(self, s):
        """0 when a call may go now, else the seconds to wait."""
        now = time.time()
        if now < s["next"]:
            return s["next"] - now
        if s["rpm"] > self.top:
            s["rpm"] = self.top
        elif s["rpm"] < self.top and now - s["changed"] >= min(s["hold"], HOLD_MAX):
            print(f"fpt rate, key {self.number}: {s['rpm']:.3g} -> {self.top:.3g} per minute (no refusal for {now - s['changed']:.0f} s)", flush=True)
            s.update(before=s["rpm"], rpm=self.top, changed=now)
        s["next"] = now + 60 / s["rpm"]
        return 0

    def refused(self, sent, message):
        """A call sent at `sent` was refused with HTTP 429."""
        m = re.search(r"(\d+)\s*RPM", message)

        def f(s):
            now = time.time()
            s["next"] = max(s["next"], now + LIMIT_PAUSE)
            if sent < s["changed"]:
                return
            if m:
                s["limit"] = int(m[1])
            before = s.get("before")  # the rate before a jump, None when this is not the answer to a jump
            known = 0.94 * int(m[1]) if m else 0
            if 0 < known < s["rpm"]:
                new = min(self.top, known)
            elif before:
                new = before
            else:
                new = max(0.8 * s["rpm"], min(3.0, s["rpm"]))
            s["hold"] = min(HOLD_MAX, 2 * s["hold"]) if before and new <= before else HOLD
            print(f"fpt rate, key {self.number}: {s['rpm']:.3g} -> {new:.3g} per minute (refused, limit named: {m[1] if m else 'none'}); next jump in {s['hold'] / 60:.0f} min", flush=True)
            s.update(rpm=new, changed=now, before=None)
        self._update(f)

    def now(self):
        return self._update(lambda s: s["rpm"])


class Client:
    def __init__(self, model, rpm=90, workers=16, timeout=300):
        load_env(ROOT / ".env")
        self.key = os.environ.get("FPT_API_KEY", "")
        if not self.key:
            raise SystemExit("FPT_API_KEY is not set")
        self.model, self.workers, self.timeout = model, workers, timeout
        second = os.environ.get("FPT_API_KEY_B", "")
        self.keys = [self.key] + ([second] if second and second != self.key else [])
        self.rates = {i: Rate(model, rpm, i + 1) for i in range(len(self.keys))}  # the keys in use
        self.turn = threading.Lock()
        self.cap = float(os.environ.get("FPT_MAX_USD", "0"))
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.usd, self.price, self.price_t = spent(model), (0.0, 0.0), 0.0
        self.deadline = float(os.environ.get("FPT_DEADLINE", "inf"))  # unix time after which no new request is sent
        self.stats = {"calls": 0, "retries": 0, "limited": 0, "prompt_tokens": 0, "completion_tokens": 0, "cut_at_cap": 0, "served_as": []}
        try:
            self.check_price()
        except Stop as e:
            print(f"fpt: {e}", flush=True)
            sys.exit(e.code)
        print(f"fpt: {model}, listed price {self.price[0] * 1e6:g} / {self.price[1] * 1e6:g} USD per million tokens, cap {self.cap:g} USD", flush=True)

    def wait_turn(self):
        """Blocks until one of the keys may send a call; returns (time of sending, number of the key), or (0, 0) when the run stops."""
        while not self.turn.acquire(timeout=1):
            if self.stop.is_set():
                return 0, 0
        try:
            while not self.stop.is_set():
                waits = []
                for i, rate in list(self.rates.items()):
                    d = rate._update(rate._slot)
                    if not d:
                        return time.time(), i
                    waits.append(d)
                time.sleep(min(*waits, 1))
            return 0, 0
        finally:
            self.turn.release()

    def drop_key(self, i, err):
        """Leaves key i out after the server refused it; False when no other key is left."""
        with self.lock:
            if i in self.rates and len(self.rates) > 1:
                del self.rates[i]
                print(f"fpt: key {i + 1} is not accepted any more ({err}); going on with the other key", flush=True)
            return i not in self.rates

    def check_price(self):
        if time.time() > self.deadline:
            raise Stop("time limit of this job", TIME_UP)
        if time.time() > FREE_UNTIL and not self.cap:
            raise Stop("the free period of the model is over and FPT_MAX_USD is 0")
        if time.time() - self.price_t > PRICE_EVERY:
            self.price, self.price_t = listed_price(self.model), time.time()
        if any(self.price) and self.usd >= self.cap:
            raise Stop(f"{self.model} is no longer free (USD per token {self.price}) and FPT_MAX_USD={self.cap:g} is reached: stopped")

    def chat(self, prompt, temperature, max_tokens, n=1, top_p=None):
        """One request; returns {outputs, finish, usage, model}."""
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens, "n": n,
                "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
        if top_p is not None:
            body["top_p"] = top_p
        err, attempt, limited = "", 0, 0
        while attempt < 8 and limited < LIMIT_TRIES:
            (sent, i), code, text = self.wait_turn(), 0, ""
            if not sent:
                raise Stop("stopped")
            try:
                code, text = http_json("POST", "/chat/completions", self.timeout, json.dumps(body).encode(), {"Authorization": f"Bearer {self.keys[i]}"})
                if code != 200:
                    for k in self.keys:
                        text = text.replace(k, "<key>")
                    err = f"HTTP {code}: {text[:200]}"
                    if code in (401, 402, 403) and self.drop_key(i, err):
                        continue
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
                if code != 429:
                    print(f"fpt: retry {attempt + 1} after {err[:160]}", flush=True)
            with self.lock:
                self.stats["retries"] += 1
                self.stats["limited"] += code == 429
            if code == 429:  # not a failure of this request
                if i in self.rates:
                    self.rates[i].refused(sent, text)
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
                        print(f"fpt {label}: {done}/{len(jobs)} calls, {time.time() - t0:.0f}s, {self.stats['retries']} retries ({self.stats['limited']} for the limit), {self.stats['cut_at_cap']} cut, {sum(r.now() for r in list(self.rates.values())):.3g} per minute", flush=True)
                if stopped is None:
                    try:
                        self.check_price()
                    except Stop as e:
                        stopped = e
                        self.stop.set()
        if stopped is not None:
            print(f"fpt: {stopped} ({done}/{len(jobs)} calls of this part are cached)", flush=True)
            sys.exit(stopped.code)
