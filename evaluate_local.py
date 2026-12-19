"""Small deterministic smoke suite for both GGUF presets. No remote judge."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median

from engine import PRESETS, REVISION, Engine, prepare
from local_chat import ChatRequest

TASKS = [
    ("geography", "What is the capital of Japan? Return just the city name.", "Tokyo"),
    ("arithmetic", "A box has 7 rows of 8 screws each. Return only the total number of screws.", "56"),
    ("copy", "Copy exactly the order ID from this note: Ship order ZX-2047 on Friday. Return only the ID.", "ZX-2047"),
    ("classification", "Classify as delayed or on-time. Reply with only the label. Expected March 1, delivered March 5.", "delayed"),
    ("extraction", "Extract product and quantity as JSON from this request: We need 24 valves.",
     {"product": "valves", "quantity": 24}),
    ("conversion", "Return JSON with the key grams and an integer value. Convert 2.5 kilograms to grams.",
     {"grams": 2500}),
]


def run(engine, model, prompt, structured=False, fields=None):
    request = ChatRequest(model=model, messages=[{"role": "user", "content": prompt}],
                          max_tokens=64, response_format={"type": "json_object" if structured else "text", "fields": fields})
    timing, source = engine.plan(request)
    text = "".join(source)
    return text, timing, timing.report()


def measure(engine, name):
    _, _, warmup = run(engine, name, "Reply with just OK.")
    results = []
    for task, prompt, expected in TASKS:
        structured = isinstance(expected, dict)
        answer, timing, usage = run(engine, name, prompt, structured)
        try:
            correct = (json.loads(answer) == expected if structured
                       else answer.strip().casefold() == expected.casefold())
        except json.JSONDecodeError:
            correct = False
        results.append({"task": task, "prompt": prompt, "expected": expected, "response": answer,
                        "pass": correct and timing.reason == "stop", "finish_reason": timing.reason, **usage})
    typed = []
    for task, prompt, expected in TASKS:
        if not isinstance(expected, dict):
            continue
        fields = {k: "integer" if isinstance(v, int) else "string" for k, v in expected.items()}
        text, timing, usage = run(engine, name, prompt, structured=True, fields=fields)
        try:
            passed = json.loads(text) == expected and timing.reason == "stop"
        except json.JSONDecodeError:
            passed = False
        typed.append({"task": task, "fields": fields, "response": text, "pass": passed, **usage})

    # Use longer plain-text outputs to avoid speed estimates from one-token answers.
    probes = []
    for topic in ("paper recycling", "a bicycle repair", "a train station"):
        _, _, usage = run(engine, name, f"Write a paragraph of at least 100 words about {topic}.")
        probes.append(usage)
    return {
        "bytes": engine.paths[name].stat().st_size, "warmup": warmup,
        "passed": sum(item["pass"] for item in results), "checks": results, "probes": probes, "typed_checks": typed,
        "median_first_token_ms": median(p["metrics"]["first_token_ms"] for p in probes),
        "median_decode_tps": median(p["metrics"]["decode_tokens_per_second"] for p in probes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-results.json"))
    args = parser.parse_args()
    engine = Engine({name: prepare(name) for name in PRESETS})
    report = {"revision": REVISION, "threads": engine.threads, "platform": platform.system(),
              "python": platform.python_version(), "models": {}}
    try:
        for name in PRESETS:
            result = measure(engine, name)
            print(name, result["passed"], "of", len(TASKS), result["median_decode_tps"], "tokens/s")
            report["models"][name] = result
    finally:
        engine.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
