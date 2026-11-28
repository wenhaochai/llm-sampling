"""The sampling algorithm (the starter). The judge calls solve(problems, report, model_path) once per run, in a process
whose `vllm` is this repository's patched copy. problems is a list of problem statements; call report(i, text) with the
final response for problem i (the judge grades the last \\boxed{...} of the last report for each i). Every token the
Inkling 2 Mini model processes counts against the run's budget; past it the judge stops the run, and problems with no
report score 0, so report as soon as an answer is ready.

The starter: one sample per problem at the model's default settings."""
SUFFIX = "\n\nPut your final answer within \\boxed{}."


def solve(problems, report, model_path):
    from vllm import LLM, SamplingParams
    llm = LLM(model_path, max_model_len=262144, trust_remote_code=True, gpu_memory_utilization=0.90)
    params = SamplingParams(n=1, temperature=1.0, max_tokens=None)   # no length cap: up to the context
    outs = llm.chat([[{"role": "user", "content": p + SUFFIX}] for p in problems], params, use_tqdm=False)
    for i, o in enumerate(outs):
        report(i, o.outputs[0].text)
