"""The submission: a sampling algorithm. `solve_all` gets every problem of the run and returns one final answer text
per problem (the judge grades the last \\boxed{...} of each). The starter draws one sample per problem at the model's
default temperature."""
import asyncio

SUFFIX = "\n\nPut your final answer within \\boxed{}."


async def solve_one(lm, problem):
    out = await lm.generate(lm.chat_prompt(problem + SUFFIX), n=1, temperature=1.0, max_tokens=32768)
    return out[0].text


async def solve_all(lm, problems):
    return await asyncio.gather(*(solve_one(lm, p) for p in problems), return_exceptions=False)
