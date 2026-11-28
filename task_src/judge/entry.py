"""Judge-owned entry point, run as the run's main process: imports the submission's task.solve and calls
solve(problems, report, model_path). report(i, text) appends one JSON line to the answers file and flushes it."""
import json
import os
import sys


def main():
    problems = json.load(open(os.environ["JUDGE_PROBLEMS"]))
    out = open(os.environ["JUDGE_ANSWERS"], "a", buffering=1)

    def report(i, text):
        if not isinstance(i, int) or not 0 <= i < len(problems):
            raise ValueError(f"report: index {i!r} out of range")
        out.write(json.dumps({"i": i, "text": str(text)[:200000]}) + "\n")
        out.flush()
        os.fsync(out.fileno())

    sys.path.insert(0, os.environ["JUDGE_TREE"])
    from task.solve import solve
    solve(problems, report, os.environ["JUDGE_MODEL"])
    out.close()


if __name__ == "__main__":
    main()
