# CPU LLM Inference API

[Workflow overview](#workflow-overview) · [Quick check](#quick-check)

A FastAPI project for running a small causal language model on CPU. The current service uses DistilGPT2 by default and lets callers set generation length and temperature. The repository also preserves the original quantization experiment and a simulated API for testing integrations without model weights.

## Run locally

![CPU LLM Inference API showing local inference console](docs/screenshots/readme-preview.jpg)

Use Python 3.11 or 3.12. The first run downloads the model from Hugging Face. The API key is a local value you choose.

```bash
python -m pip install -r requirements.txt
export LLM_API_KEY=local-demo-key
python -m uvicorn working_service:app --host 127.0.0.1 --port 8000
```

In PowerShell, use `$env:LLM_API_KEY = 'local-demo-key'` in place of the `export` command. Set `LLM_MODEL` to select another compatible Hugging Face causal language model or local model directory.

Open the [inference console](http://127.0.0.1:8000/workbench) to send a prompt and see the configured model, CPU device, parameter count, and measured generation time. The console sends the key to the local API for the request and keeps it out of browser storage. For direct API testing, open [Swagger UI](http://127.0.0.1:8000/docs), authorize with your bearer token, and try `POST /generate` with:

```json
{"prompt": "Efficient inference on a CPU starts with", "max_tokens": 24, "temperature": 0.7}
```

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Confirms startup and model availability |
| `GET /model/info` | Returns the configured model, actual parameter count, and device |
| `POST /generate` | Returns the generated continuation and generation time in seconds |

The service checks the prompt length with the requested output length. If the total exceeds the model context window, the API returns HTTP 422. Shorten the prompt or request fewer new tokens. The workbench shows the token budget for the request.

Each server process runs one generation at a time. A concurrent request receives HTTP 429. Wait for the number of seconds in the `Retry-After` header before you retry. Health checks remain available during generation.

![Generate a continuation and review the measured CPU time.](docs/screenshots/fresh-cpu-workbench.jpg)

## Offline integration demo

`python -m uvicorn demo_api:app --host 127.0.0.1 --port 8000` starts a scripted API. Use `demo-key-12345` for its protected routes. Its responses and metrics are fixtures.

## Original benchmark

[quantize_model.py](quantize_model.py), the [research notes](research_paper.md), and the [saved charts](benchmark_results.png) record the original TIPO-100M experiment. Optional bitsandbytes quantization depends on a compatible runtime. These measurements belong to the original experiment. The current DistilGPT2 service reports timing for each request.

![Review the plots from the original quantization experiment.](benchmark_results.png)

![Compare the recorded CPU measurements from the original experiment.](benchmark_table.png)

## Benchmark a running API

```bash
python test_client.py --requests 10 --max-tokens 24
```

The [benchmark client](README(test).md) reports round-trip p50 and p95 separately from model generation time after a warm-up request. Compare runs with the same model, prompt, token limit and hardware. DistilGPT2 is a text-completion model, so the sample endpoint takes a continuation prompt.

```mermaid
flowchart LR
  A["HTTP request"] --> B["Bearer authentication and input validation"]
  B --> C["Tokenize and cap input length"]
  C --> D["CPU generation"]
  D --> E["Continuation and server-side latency"]
```

## Workflow overview

![CPU request workflow](docs/workflow.svg)

1. Enter a prompt.
2. Send an authorized request.
3. Generate text on CPU.
4. Read time and output.

## Quick check

1. Open the inference console.
2. Enter the local API key.
3. Select Use example.
4. Generate a continuation.
5. Check the device and elapsed time.
6. Copy the output if you need it.

**Expected result.** The console returns a continuation and an elapsed time. The model details show CPU as the device.

**If the check fails.** If the API returns HTTP 401, check the key in the console. The key must match the server configuration. Allow time for the first model download.
