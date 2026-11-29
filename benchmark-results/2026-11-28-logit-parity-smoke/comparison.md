| Backend | Version | Load ms | p95 TTFT ms | p95 TPOT ms | Prefill tok/s | Decode tok/s | Peak RSS GiB | vs llama.cpp | Output match | Latency tier | Relative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| pure-java | development | 1823.5 | 50007.6 | 1524.7 | 4.20 | 0.83 | 2.28 | 77.3% | 40.0% | OFFLINE | VIABLE |
| llama.cpp | llama.cpp@918fe468d | 0.0 | 18003.3 | 2449.2 | 20.93 | 1.07 | 2.25 | 100.0% | 100.0% | OFFLINE | COMPETITIVE |

Logit parity of the Models row against llama.cpp: 640 prefixes over 10 prompts, top-1 agreement 98.13%, exact greedy continuations 40.0% (output match 40.0%), KL mean 2.148e-03 median 6.841e-04 p99 1.807e-02 max 1.014e-01, next-token NLL change +2.32e-03.
