"""Measure request latency and model generation time on a running inference API."""

import argparse
import json
import math
import os
import statistics
import time

import requests


class LLMClient:
    def __init__(self, base_url="http://127.0.0.1:8000", api_key="demo-key-12345", timeout=30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"

    def request(self, method, path, **kwargs):
        response = self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
        response.raise_for_status()
        return response

    def health_check(self):
        return self.request("GET", "/health").json()

    def get_model_info(self):
        return self.request("GET", "/model/info").json()

    def generate_text(self, prompt, max_tokens=100, temperature=0.7):
        return self.request("POST", "/generate", json={
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }).json()

    def get_metrics(self):
        return self.request("GET", "/metrics").text

    def benchmark_performance(self, prompts, iterations=3, max_tokens=24):
        if iterations < 1 or not prompts:
            raise ValueError("Select at least one prompt and one measured iteration.")
        self.generate_text(prompts[0], max_tokens=max_tokens)

        results = []
        for _ in range(iterations):
            for prompt in prompts:
                start = time.perf_counter()
                output = self.generate_text(prompt, max_tokens=max_tokens)
                results.append({
                    "request_seconds": time.perf_counter() - start,
                    "generation_seconds": float(output["generation_time"]),
                })

        elapsed = sorted(result["request_seconds"] for result in results)
        return {
            "requests": len(results),
            "max_new_tokens_per_request": max_tokens,
            "request_p50_seconds": round(statistics.median(elapsed), 4),
            "request_p95_seconds": round(elapsed[math.ceil(.95 * len(elapsed)) - 1], 4),
            "mean_generation_seconds": round(statistics.mean(row["generation_seconds"] for row in results), 4),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--prompt", default="Efficient inference on a CPU starts with")
    args = parser.parse_args()
    if args.requests < 1 or not 1 <= args.max_tokens <= 256 or not args.prompt.strip():
        parser.error("Use a nonempty prompt, at least one request and 1 to 256 tokens.")
    client = LLMClient(args.url, os.environ.get("LLM_API_KEY", "demo-key-12345"))
    try:
        result = {
            "health": client.health_check(),
            "model": client.get_model_info(),
            "benchmark": client.benchmark_performance([args.prompt], args.requests, args.max_tokens),
        }
    except (requests.RequestException, KeyError, ValueError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
