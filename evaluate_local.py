"""Matched text and JSON checks for local GGUF models. No remote judge."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median

from engine import PRESETS, Engine, prepare
from local_chat import DIRECT_INSTRUCTION, ChatRequest

TASKS = [
    ("geography", "What is the capital of Japan? Return just the city name.", "Tokyo"),
    ("arithmetic", "A box has 7 rows of 8 screws each. Return only the total number of screws.", "56"),
    (
        "copy",
        "Copy exactly the order ID from this note: Ship order ZX-2047 on Friday. Return only the ID.",
        "ZX-2047",
    ),
    (
        "classification",
        "Classify as delayed or on-time. Reply with only the label. Expected March 1, delivered March 5.",
        "delayed",
    ),
    (
        "extraction",
        "Extract product and quantity as JSON from this request: We need 24 valves.",
        {"product": "valves", "quantity": 24},
    ),
    (
        "conversion",
        "Return JSON with the key grams and an integer value. Convert 2.5 kilograms to grams.",
        {"grams": 2500},
    ),
]


# Additional cases are scored separately. Never mix these into the original denominator.
TRANSFER = [
    (
        "date_early",
        "Return only delayed or on-time. The parcel arrived on 2025-04-08. It was due 2025-04-10.",
        "on-time",
    ),
    (
        "date_boundary",
        "Reply only with late or punctual. Deadline: 2025-01-31. Arrival: 2025-02-01.",
        "late",
    ),
    (
        "credit",
        "A customer bought 12 items for $7 each and used a $9 coupon. Output the final cost in dollars as digits only.",
        "75",
    ),
    (
        "quote",
        "For 20 units, A asks $9 each plus $12 shipping. B asks $10 each including shipping. Which is cheaper? Reply only A or B.",
        "A",
    ),
    (
        "copy_revision",
        "Old batch: L-109. Replacement batch: L-019. Return only the replacement ID.",
        "L-019",
    ),
    (
        "unknown",
        "Invoice 422 lists a total of 36 EUR. What is its due date? Return YYYY-MM-DD, or UNKNOWN if missing. Return only the answer.",
        "UNKNOWN",
    ),
    (
        "sorting",
        "Sort these integers in ascending order: 12, 2, 20, 1. Output only comma-separated digits without spaces.",
        "1,2,12,20",
    ),
    (
        "negation",
        "Reply with only approved, rejected or pending. The reviewer has not yet made a decision.",
        "pending",
    ),
    (
        "units",
        "Return only a JSON object with the integer field minutes. Duration: 2 hours 15 minutes.",
        {"minutes": 135},
    ),
    (
        "reference",
        "Return a JSON object with id (string) and units (integer). Invoice 0072 covers 14 units.",
        {"id": "0072", "units": 14},
    ),
    (
        "stock",
        "Start with 35 pens, receive 10 and ship 8. Return only a JSON object with one integer key remaining.",
        {"remaining": 37},
    ),
    (
        "address",
        "Ship to Lyon, France. Bill to Lima, Peru. Return JSON with city and country for the shipping address only.",
        {"city": "Lyon", "country": "France"},
    ),
]


def run(engine, model, prompt, structured=False, fields=None, style="standard"):
    request = ChatRequest(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=64,
        response_style=style,
        response_format={"type": "json_object" if structured else "text", "fields": fields},
    )
    timing, source = engine.plan(request)
    text = "".join(source)
    return text, timing, timing.report()


def matches(answer, expected, reason):
    """Require a complete response. Score strings literally and objects by key, value and type."""
    if reason != "stop":
        return False
    if isinstance(expected, str):
        return answer.strip().casefold() == expected.casefold()

    def unique_object(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("Ambiguous duplicate key")
        return dict(pairs)

    try:
        obj = json.loads(answer, object_pairs_hook=unique_object)
    except ValueError:
        return False
    return obj == expected and all(type(obj[k]) is type(v) for k, v in expected.items())


def score_cases(engine, name, tasks, style="standard"):
    results = []
    for task, prompt, expected in tasks:
        structured = isinstance(expected, dict)
        answer, timing, usage = run(engine, name, prompt, structured, style=style)
        correct = matches(answer, expected, timing.reason)
        results.append(
            {
                "task": task,
                "prompt": prompt,
                "expected": expected,
                "response": answer,
                "pass": correct,
                "finish_reason": timing.reason,
                **usage,
            }
        )
    return results


def measure(engine, name):
    _, _, warmup = run(engine, name, "Reply with just OK.")
    results = score_cases(engine, name, TASKS)
    transfer = score_cases(engine, name, TRANSFER)
    direct = score_cases(engine, name, TASKS, "direct")
    direct_extra = score_cases(engine, name, TRANSFER, "direct")
    typed = []
    for task, prompt, expected in TASKS:
        if not isinstance(expected, dict):
            continue
        fields = {k: "integer" if isinstance(v, int) else "string" for k, v in expected.items()}
        text, timing, usage = run(engine, name, prompt, structured=True, fields=fields)
        passed = matches(text, expected, timing.reason)
        typed.append({"task": task, "fields": fields, "response": text, "pass": passed, **usage})

    # Use longer plain-text outputs to avoid speed estimates from one-token answers.
    probes = []
    for topic in ("paper recycling", "a bicycle repair", "a train station"):
        _, _, usage = run(engine, name, f"Write a paragraph of at least 100 words about {topic}.")
        probes.append(usage)
    return {
        "repo": PRESETS[name].repo,
        "revision": PRESETS[name].revision,
        "filename": PRESETS[name].filename,
        "direct": {
            "passed": sum(item["pass"] for item in direct),
            "checks": direct,
            "additional_passed": sum(item["pass"] for item in direct_extra),
            "additional_checks": direct_extra,
        },
        "additional_passed": sum(item["pass"] for item in transfer),
        "additional_checks": transfer,
        "bytes": engine.paths[name].stat().st_size,
        "warmup": warmup,
        "passed": sum(item["pass"] for item in results),
        "checks": results,
        "probes": probes,
        "typed_checks": typed,
        "median_first_token_ms": median(p["metrics"]["first_token_ms"] for p in probes),
        "median_decode_tps": median(p["metrics"]["decode_tokens_per_second"] for p in probes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", choices=PRESETS, default=list(PRESETS))
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(
            "local-results.json" if set(args.models) == set(PRESETS) else "selected-results.json"
        )
    engine = Engine({})
    report = {
        "direct_instruction": DIRECT_INSTRUCTION,
        "max_tokens": 64,
        "temperature": 0,
        "threads": engine.threads,
        "platform": platform.system(),
        "python": platform.python_version(),
        "models": {},
    }
    try:
        for name in args.models:
            engine.paths[name] = prepare(name)
            result = measure(engine, name)
            engine.close()
            print(
                name,
                result["passed"],
                "of",
                len(TASKS),
                result["additional_passed"],
                "of",
                len(TRANSFER),
                result["median_decode_tps"],
                "tokens/s",
                "direct",
                result["direct"]["passed"],
                result["direct"]["additional_passed"],
                flush=True,
            )
            report["models"][name] = result
            partial = args.output.with_suffix(".partial.json")
            partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        engine.close()
    partial.replace(args.output)


if __name__ == "__main__":
    main()
