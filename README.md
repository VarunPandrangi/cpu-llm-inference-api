# Local inference lab

[Run the lab](#run-the-lab) · [Compare replies](#compare-replies) · [Measured results](#measured-results) · [Call the API](#call-the-api) · [Transformers service](#transformers-service)

Compare Qwen3.5, LiquidAI LFM2.5 and the original Qwen3 models on a local CPU. Inspect the output, time to first token, decode rate and process memory. Continue the conversation with either reply. Export the measurements and messages as JSON.

![Local inference lab with model controls, example tasks and a moving wire sculpture](docs/screenshots/lab-start.jpg)

## Run the lab

Use 64-bit Python 3.12 in a clean virtual environment. The following commands use PowerShell. The CPU wheel comes from the [llama-cpp-python wheel index](https://abetlen.github.io/llama-cpp-python/whl/cpu/). The installation does not require PyTorch.

```powershell
python -m venv .local-venv
.\.local-venv\Scripts\Activate.ps1
python -m pip install --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu/ -r requirements-local.txt
$env:LLM_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:LLM_API_KEY | Set-Clipboard
python local_chat.py --compare
```

On Ubuntu, install a C++ toolchain and CMake first. The prebuilt 0.3.19 Linux wheel required musl on the Ubuntu runner. Compile the CPU extension against the system libraries instead.

```bash
python3.12 -m venv .local-venv
source .local-venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install --no-binary llama-cpp-python -r requirements-local.txt
export LLM_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python local_chat.py --compare
```

Use the value of `LLM_API_KEY` in the workbench. To supply a key you already have, set the environment variable before launch and skip the random key command.

Open [127.0.0.1:8000](http://127.0.0.1:8000). Paste the key into **Local API key**. The app binds to loopback. It does not send prompts to a hosted model. The browser keeps chat history in memory. Exports include your messages and system prompt. They exclude the API key.

**Choose a model.** The default command `python local_chat.py` starts Qwen3.5 4B. It had the most correct answers in this comparison. Allow about 2.74 GB for its download. Use `--compare` to add LFM2.5 1.2B, which decoded more than four times as fast on the test laptop. For a smaller installation, run `python local_chat.py --models lfm2.5-1.2b-q4`.

The server downloads only the requested weights. It checks each file against a pinned SHA-256 digest. It loads one model at a time.

| Model ID | GGUF download | Source |
| --- | ---: | --- |
| `lfm2.5-1.2b-q4` | 696 MB | [LiquidAI LFM2.5 Instruct · QAD Q4_0](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/8ed288026e23958ad9dfa92d53ed773a8eee7125) |
| `qwen3.5-2b-q4` | 1,281 MB | [Qwen3.5 2B · Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) |
| `qwen3.5-4b-q4` | 2,741 MB | [Qwen3.5 4B · Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) |
| `qwen3-0.6b-q4`, `qwen3-0.6b-q8` | 429 MB, 805 MB | [Original Qwen3 comparison](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/tree/afe8ad3577aa22500b3cd1c880f153b3b0e1cae8) |

- Use `python local_chat.py --models qwen3-0.6b-q4 qwen3-0.6b-q8` to restore the original comparison. You can supply any one or two distinct IDs from the table.
- Set `HF_HUB_OFFLINE=1` after the first download to use only cached files. The initial download needs internet access.
- Use `--threads 4` to limit CPU usage. Use `--port 8010` if another app uses port 8000.

## Compare replies

![Screen recording of a typed order request on two local models. Playback is accelerated.](docs/screenshots/lab.gif)

1. Select **Compare both**. Select **Extract an order**. Check the required field names and types.
2. Select **Compare**. The lab runs both models in sequence. It releases one model before it loads the other.
3. Check each output against the source request. Select **Continue with** under the preferred response. Ask which product you ordered.
4. Select **Stop** during a long reply to cancel it. Edit the retained prompt or start a new chat.

![Both local models extract the product and quantity from an order](docs/screenshots/lab-compare.jpg)

[See the mobile layout](docs/screenshots/lab-mobile.jpg). The lab uses the non-thinking chat format for Qwen. LFM2.5 uses its own start token and assistant prefix. The decoder starts each request with the supplied history. It counts the system message, conversation and template before generation. The context holds 4,096 tokens. Each reply can use up to 1,024 tokens. If a request exceeds the limit, the server returns HTTP 422 and keeps the history intact.

**Recover a long conversation.** If an earlier exchange no longer fits, the lab offers to retry without the smallest number of old question and answer pairs. This is optional. The system prompt and current question always stay. The visible transcript and previous exports keep all completed turns. The active context changes only after a successful retry. API callers can read the suggested count from the `X-Omit-Turns` header on a 422 context error.

## Measured results

Qwen3.5 4B passed the original six checks in both modes. It passed 16 of 18 in Direct mode. It made two mistakes. It classified an early delivery as delayed. It added a coupon to the total instead of subtracting it. Check dates and amounts before you use a result.

| CPU model | Standard · original | Standard · extra | Direct · original | Direct · extra | Median first token | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 4B Q4 | 6/6 | 8/12 | **6/6** | **10/12** | 797.7 ms | 8.87 |
| LFM2.5 1.2B Q4 | 5/6 | 7/12 | 5/6 | 9/12 | 145.9 ms | 37.95 |
| Qwen3.5 2B Q4 | 5/6 | 7/12 | 6/6 | 6/12 | 308.6 ms | 19.30 |
| Qwen3 0.6B Q4 | 3/6 | 3/12 | 3/6 | 5/12 | 103.8 ms | 55.93 |
| Qwen3 0.6B Q8 | 4/6 | 2/12 | 3/6 | 5/12 | 160.1 ms | 36.98 |

![Individual task results by model and response mode](docs/benchmark.svg)

**What changed?** Standard uses the user message with the model's own chat format. Direct adds one fixed system instruction for every task. The original user prompts, 64-token limit, greedy decoding and six reference answers stay the same. The twelve additional questions cover deadlines, quotes, missing data, extraction and arithmetic. We used these results to choose a default. They do not measure accuracy on unseen production traffic.

**Check the evidence.** Read the [full report](local-results.json) for prompts, expected values, raw responses, finish reasons, file revisions and timing. All five models also passed both typed JSON reruns. Those two reruns do not count toward the 18 tasks. Text comparisons ignore case and outer whitespace. JSON checks reject duplicate keys, extra fields and mismatched value types. Truncated replies fail.

Run `python evaluate_local.py` to rebuild the report. The full suite needs about 5.95 GB of model downloads. Use `python benchmark_chart.py` to refresh the chart. To check one preset, run `python evaluate_local.py --models qwen3.5-4b-q4`. This saves `selected-results.json` and keeps the full report intact.

Each model ran on six CPU threads on a Windows laptop with a Ryzen 9 6900HS. The test used one warm-up and three longer standard text prompts for timing. Tokenizers differ, so equal token counts can represent different amounts of text. Timing varies with system load and hardware.

**Read the measurements carefully.** First-token time starts before model selection. The interface reports model load time separately. Decode speed counts tokens after the first and includes a stop token if present. Process RSS measures resident memory for the whole server at the end of the run. It is not a peak or the model file size.

## Call the API

The service supports a subset of the OpenAI chat request format. Send a bearer token to `GET /v1/models` or `POST /v1/chat/completions`. Check [the local API reference](http://127.0.0.1:8000/docs) for accepted fields.

```python
import os
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    headers={"Authorization": "Bearer " + os.environ["LLM_API_KEY"]},
    json={
        "model": "qwen3.5-4b-q4",
        "messages": [{"role": "user", "content": "Extract product and quantity. We need 24 valves."}],
        "response_format": {
            "type": "json_object",
            "fields": {"product": "string", "quantity": "integer"},
        },
        "temperature": 0,
    },
    timeout=90,
)
response.raise_for_status()
result = response.json()
print(result["choices"][0], result["usage"])
```

### Control the response

- **Direct answer** adds the same short system instruction to every prompt. The API selects it with `"response_style": "direct"`. Use **Plain text** or the default API style for explanations and drafting.
- **Integer** allows only a signed or unsigned whole number. Set `"response_format": {"type": "integer"}`.
- **Choose a label** limits the output to one item from your list. For example, use `"response_format": {"type": "choice", "choices": ["approved", "pending", "rejected"]}`. Supply 2 to 32 distinct labels.
- **JSON object** allows any valid object. **Typed fields** specifies the exact keys and value types.

The optional `fields` extension accepts 1 to 16 required fields. Use string, integer, number or boolean. A grammar restricts the next token during decoding. It cannot verify the meaning of a value. Check the finish reason before parsing output. A reply that stops at the token limit may contain incomplete JSON.

For server-sent events, set `stream` to true and `stream_options` to `{"include_usage": true}`. Read text deltas, the finish reason and usage before `[DONE]`. A second simultaneous request receives HTTP 429. Retry after the interval in `Retry-After`.

```mermaid
flowchart LR
  A[Chat and settings] --> B[Validate key and history]
  B --> C{CPU available?}
  C -->|No| D[429 and retry interval]
  C -->|Yes| E[Load one GGUF model]
  E --> F[Count prompt and reserve reply tokens]
  F --> G[Decode text or apply JSON grammar]
  G --> H[Stream deltas and usage]
  H --> I[Release CPU on completion or disconnect]
```

Run `python -m unittest test_local_chat test_generation` to check the API without model downloads. Set `LAB_MODEL_TEST=1` to include a real Qwen3 0.6B Q4 test for typed JSON, integers and allowed labels.

## Transformers service

For the separate Transformers backend, install `requirements.txt` in its own environment. This service uses DistilGPT2 by default. It also supports SmolLM2 instructions. It has its own interface and a single-prompt endpoint. Stop the lab first if you use the same port.

![CPU LLM Inference API showing local inference console](docs/screenshots/readme-preview.jpg)

Use Python 3.11 or 3.12. The first run downloads the model from Hugging Face. The API key is a local value you choose.

```bash
python -m pip install -r requirements.txt
export LLM_API_KEY=local-demo-key
python -m uvicorn working_service:app --host 127.0.0.1 --port 8000
```

In PowerShell, use `$env:LLM_API_KEY = 'local-demo-key'` in place of the `export` command. Set `LLM_MODEL` to select another compatible Hugging Face causal language model or local model directory.

Open the [inference console](http://127.0.0.1:8000/workbench) to send a prompt and see the configured model, CPU device, parameter count, and measured generation time. The console sends the key to the local API for the request and keeps it out of browser storage. For direct API testing, open [Swagger UI](http://127.0.0.1:8000/docs). Authorize with your bearer token. Send this request to `POST /generate`.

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

### Run a local instruction model

Set `LLM_MODEL` to [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) before you start the service. Keep the same local API key. In PowerShell, run the following commands.

```powershell
$env:LLM_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
python -m uvicorn working_service:app --host 127.0.0.1 --port 8000
```

![A local instruction request with the measured CPU time and token count.](docs/screenshots/instruction.jpg)

The service pins this model revision. It formats the request with the model's chat template and counts the template tokens against the context limit. For another compatible chat model, set `LLM_PROMPT_MODE=instruction`. The service rejects instruction mode if the tokenizer has no chat template.

Set temperature to zero for greedy decoding. A positive value enables sampling with a cumulative probability cutoff of 0.92. Plain completion also blocks repeated four-token sequences, including those in the prompt. This can affect tasks that need exact repetition.

The API returns `prompt_mode`, `prompt_tokens` and `generated_tokens`. The last count includes any generated stop token. Run `python -m unittest test_generation` to check the two prompt formats without downloading weights. These small models can produce incorrect answers.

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

## Quick check for the Transformers service

1. Open the inference console.
2. Enter the local API key.
3. Select Use example.
4. Generate a continuation.
5. Check the device and elapsed time.
6. Copy the output if you need it.

**Expected result.** The console returns a continuation and an elapsed time. The model details show CPU as the device.

**If the check fails.** If the API returns HTTP 401, check the key in the console. The key must match the server configuration. Allow time for the first model download.
