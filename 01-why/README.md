# 01-why: how much work does a KV cache save?

## Question

GPT-2 writes 200 tokens, once without a KV cache and once with one. How much faster is the cached run?

## My prediction

None. I ran the measurement before writing one down.

## Setup

- Model: GPT-2 small (`openai-community/gpt2`), float32, my own code in `core/`
- Machine: Apple M4, CPU only, 4 threads, torch 2.16.0 (matrix library: Apple Accelerate)
- 200 new tokens, greedy decoding. Each time is the median of 3 repeats, and only the model call is timed.
- These runs always timed the cached version second. The timer shuffles the order now.
- To run it again: `uv run python -m app.serve`, open http://localhost:8000, click "measure both"

## Result

| | 5-token prompt, no cache | with cache | 100-token prompt, no cache | with cache |
|---|---|---|---|---|
| Tokens fed in, all 200 passes | 20,900 | 204 | 39,900 | 299 |
| TTFT (time to first token) | 28.0 ms | 29.4 ms | 42.3 ms | 43.6 ms |
| ITL (average gap between tokens) | 39.9 ms | 8.9 ms | 67.1 ms | 9.2 ms |
| All 200 tokens | 8.0 s | 1.8 s | 13.4 s | 1.9 s |

- The cache lowers ITL, not TTFT. It is empty in the first pass, so both ways read the whole prompt.
- The cached run is 4.4x faster with the short prompt and 7.2x faster with the long one: there is more repeated work to skip.
- With the cache, ITL hardly depends on the prompt length. Without it, it does.
- A test checks that both ways write exactly the same tokens (`tests/test_cache.py`).
- The cost is memory: 72 KB per token.

## More tokens are not always slower

One pass without a cache, in ms (median of 15, shuffled order, `uv run python -m app.lengths`):

| Tokens in | 1 | 2 | 5 | 10 | 11 | 24 | 32 | 33 | 64 | 65 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 threads | 8.4 | 29.9 | 30.5 | 34.0 | 28.1 | 24.8 | 25.0 | 29.8 | 31.2 | 36.4 | 45.4 |

- It is not warmup (the order was shuffled) and not threading (1 thread shows the same pattern).
- The time goes into matrix multiplication. The library seems to switch methods by size.
- So TTFT for 5 and 20 tokens cannot be compared on this machine. 20 and 100 can: that gap is bigger than the jumps.
- One token is unusually cheap here, 8.4 ms against 29.9 ms for two. Part of the cache's speedup comes from that, so a GPU may show a different number.

Raw data in `results/`: `speed-2027-01-01-132714.json`, `speed-2027-01-01-135246-618607.json`, `pass-by-length-2027-01-01-140130-534400.json`.

## Why it differed

No prediction to compare with.

## What surprised me

TODO
