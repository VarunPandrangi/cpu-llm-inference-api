# API benchmark

Start the real service using the [local setup](README.md) and keep the same `LLM_API_KEY` value in the terminal running the benchmark.

```bash
python test_client.py --requests 10 --max-tokens 24
```

The command checks health and model information, sends one warm-up request, then times sequential requests. It reports median and 95th-percentile round-trip latency separately from the server's generation time.

For the scripted legacy integration demo, start `demo_api.py` and run `python test_api.py`. Its metrics are fixtures and its responses are simulated.
