"""The model client a sampler uses. Every call goes to the judge's metered vLLM server (Inkling 2 Mini); the run has
one pooled budget of tokens, charged for every generated token and every prompt token whose log-probability is
returned. A call that does not fit the remaining budget raises BudgetExceeded. This file is not part of the edit scope.
"""
import asyncio, json, os
from dataclasses import dataclass

import aiohttp
from transformers import AutoTokenizer


class BudgetExceeded(Exception):
    pass


@dataclass
class Sample:
    text: str
    token_ids: list
    logprobs: list        # per generated token: {token_id: logprob} (top-k plus the sampled token), or None
    finish_reason: str


class LM:
    def __init__(self, socket_path=None, tokenizer_path=None):
        self.socket = socket_path or os.environ["LM_SOCKET"]
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or os.environ["LM_TOKENIZER"])
        self._session = None

    async def _post(self, path, body):
        if self._session is None:
            self._session = aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=self.socket),
                                                  timeout=aiohttp.ClientTimeout(total=None))
        async with self._session.post("http://lm" + path, json=body) as r:
            out = await r.json()
            if r.status == 429:
                raise BudgetExceeded(out)
            if r.status != 200:
                raise RuntimeError(f"lm error {r.status}: {out}")
            return out

    def chat_prompt(self, problem, reasoning=True):
        """Token ids of the chat-formatted problem, ready for generation."""
        return self.tokenizer.apply_chat_template([{"role": "user", "content": problem}], add_generation_prompt=True,
                                                  tokenize=True)

    async def generate(self, prompt_ids, n=1, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=32768, logprobs=None,
                       stop=None, seed=None):
        body = dict(prompt=list(prompt_ids), n=n, temperature=temperature, top_p=top_p, top_k=top_k,
                    max_tokens=max_tokens, skip_special_tokens=False)
        if logprobs is not None:
            body["logprobs"] = logprobs
        if stop:
            body["stop"] = stop
        if seed is not None:
            body["seed"] = seed
        out = await self._post("/v1/completions", body)
        res = []
        for c in out["choices"]:
            lp = c.get("logprobs") or {}
            toks = [int(t.split(":")[1]) for t in lp.get("tokens", [])] if lp.get("tokens") else None
            tops = None
            if lp.get("top_logprobs"):
                tops = [{int(k.split(":")[1]): v for k, v in d.items()} for d in lp["top_logprobs"]]
            res.append(Sample(c["text"], toks, tops, c.get("finish_reason")))
        return res

    async def score(self, token_ids, top=0):
        """Log-probabilities of token_ids[1:] under the model (charged len(token_ids)-1 tokens)."""
        out = await self._post("/v1/completions", dict(prompt=list(token_ids), max_tokens=1, prompt_logprobs=top, n=1))
        plp = out["choices"][0].get("prompt_logprobs") or []
        return [None if d is None else {int(k): v["logprob"] for k, v in d.items()} for d in plp]

    async def budget(self):
        async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=self.socket)) as s:
            async with s.get("http://lm/budget") as r:
                return await r.json()

    async def close(self):
        if self._session:
            await self._session.close()
