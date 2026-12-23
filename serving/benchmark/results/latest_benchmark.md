# Casper Serving Benchmark Report

## sweep_c1
- Requests: 40/40 | Concurrency: 1
- Avg TTFT: 30.5 ms | Avg Latency: 569.7 ms
- p50/p95/p99: 369.7 / 1480.1 / 1639.4 ms
- Throughput: 109.5 tok/s

## sweep_c4
- Requests: 40/40 | Concurrency: 4
- Avg TTFT: 32.3 ms | Avg Latency: 784.7 ms
- p50/p95/p99: 420.7 / 2252.2 / 4104.2 ms
- Throughput: 344.6 tok/s

## sweep_c8
- Requests: 40/40 | Concurrency: 8
- Avg TTFT: 27.0 ms | Avg Latency: 766.1 ms
- p50/p95/p99: 458.4 / 1761.3 / 2568.1 ms
- Throughput: 527.7 tok/s

## sweep_c16
- Requests: 40/40 | Concurrency: 16
- Avg TTFT: 25.3 ms | Avg Latency: 750.6 ms
- p50/p95/p99: 516.8 / 1742.2 / 2343.2 ms
- Throughput: 924.2 tok/s
