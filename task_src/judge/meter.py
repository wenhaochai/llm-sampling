"""The judge's token meter: an HTTP proxy in front of vLLM's /v1/completions, reachable by the submission only
through a Unix socket. It holds one pooled budget for the whole run and charges every generated token and every
prompt token whose log-probability it returns. A request reserves n * max_tokens (+ scored prompt tokens) before it is
forwarded and is refunded the unused part after; a request that does not fit the remaining budget gets 429.

Usage (judge side): python meter.py --socket /run/lm.sock --upstream http://127.0.0.1:8000 --budget 1234567 --log usage.jsonl
"""
import argparse, asyncio, json, time

from aiohttp import ClientSession, ClientTimeout, web

ALLOWED = {"prompt", "n", "temperature", "top_p", "top_k", "min_p", "max_tokens", "logprobs", "prompt_logprobs",
           "stop", "stop_token_ids", "seed", "skip_special_tokens", "include_stop_str_in_output", "return_tokens_as_token_ids"}
MAX_LOGPROBS = 20


class Meter:
    def __init__(self, budget, upstream, model, max_tokens_cap, log_path):
        self.budget, self.reserved, self.used = budget, 0, 0
        self.upstream, self.model, self.cap = upstream, model, max_tokens_cap
        self.lock = asyncio.Lock()
        self.log = open(log_path, "a") if log_path else None
        self.requests = 0

    def state(self):
        return {"budget": self.budget, "used": self.used, "reserved": self.reserved,
                "remaining": self.budget - self.used - self.reserved, "requests": self.requests}

    async def complete(self, req):
        body = await req.json()
        bad = set(body) - ALLOWED
        if bad:
            return web.json_response({"error": f"fields not allowed: {sorted(bad)}"}, status=400)
        prompt = body.get("prompt")
        if not (isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt)):
            return web.json_response({"error": "prompt must be a non-empty list of token ids"}, status=400)
        n = int(body.get("n", 1))
        max_tokens = int(body.get("max_tokens", 16))
        lp = body.get("logprobs")
        plp = body.get("prompt_logprobs")
        if n < 1 or n > 256 or max_tokens < 0 or max_tokens > self.cap:
            return web.json_response({"error": f"need 1<=n<=256 and 0<=max_tokens<={self.cap}"}, status=400)
        if (lp is not None and not 0 <= int(lp) <= MAX_LOGPROBS) or (plp is not None and not 0 <= int(plp) <= MAX_LOGPROBS):
            return web.json_response({"error": f"logprobs and prompt_logprobs are at most {MAX_LOGPROBS}"}, status=400)
        scored = len(prompt) - 1 if plp is not None else 0
        hold = n * max_tokens + scored
        async with self.lock:
            if hold > self.budget - self.used - self.reserved:
                return web.json_response({"error": "budget", **self.state()}, status=429)
            self.reserved += hold
            self.requests += 1
        body["model"] = self.model
        body["return_tokens_as_token_ids"] = True
        t0 = time.time()
        try:
            async with ClientSession(timeout=ClientTimeout(total=None)) as s:
                async with s.post(self.upstream + "/v1/completions", json=body) as r:
                    out = await r.json()
                    status = r.status
        except Exception as e:  # upstream failure: refund, report
            async with self.lock:
                self.reserved -= hold
            return web.json_response({"error": f"upstream {type(e).__name__}"}, status=502)
        gen = int((out.get("usage") or {}).get("completion_tokens", 0))
        cost = gen + scored if status == 200 else 0
        async with self.lock:
            self.reserved -= hold
            self.used += cost
        if self.log:
            self.log.write(json.dumps({"t": t0, "dt": time.time() - t0, "n": n, "max_tokens": max_tokens,
                                       "prompt": len(prompt), "gen": gen, "scored": scored, "status": status}) + "\n")
            self.log.flush()
        out["meter"] = self.state()
        return web.json_response(out, status=status)

    async def budget_view(self, req):
        return web.json_response(self.state())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--max_tokens_cap", type=int, default=32768)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    m = Meter(a.budget, a.upstream, a.model, a.max_tokens_cap, a.log)
    app = web.Application(client_max_size=64 * 2**20)
    app.add_routes([web.post("/v1/completions", m.complete), web.get("/budget", m.budget_view)])
    web.run_app(app, path=a.socket, print=None)


if __name__ == "__main__":
    main()
