# Ascend910B3 CV limit configuration for 1W4lane

On Ascend910B3 (20 Cube / 40 Vector), 4-lane concurrency with a CV limit of
12/24 cannot co-schedule two lanes because `12 + 12 > 20` and `24 + 24 > 40`.
The four lanes effectively serialize.

Use 10/20 for 4-lane scenarios so two lanes can run concurrently:

```json
{"soc": "Ascend910B3", "cube": 10, "vector": 20}
```

Measured on qwen2.5-0.5b S3 1W4lane (400 docs, BS16, con64, warmup 2 + hit 20):

| CV limit | hit_qps |
| --- | --- |
| 12/24 | ~2405 |
| 10/20 | ~2890 |
| 10/20 + gate_up W8A8 | 3036.24 (verify 0.0, 0 errors) |
| 5/10 | ~2480 (lower operator efficiency) |

`5/10` can pack four lanes but reduces per-operator efficiency; `10/20` is the
recommended default for 20C/40V 4-lane deployments.
