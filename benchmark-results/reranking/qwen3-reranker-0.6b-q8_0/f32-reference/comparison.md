Pairs: 72. Both Q8_0 arms finite on 72; llama.cpp P exactly 0 or 1 on 0 [].

| arm | mean abs(m - m_ref) | max abs(m - m_ref) | queries in the reference's exact order |
|---|---:|---:|---:|
| Models (ours), Q8_0 | 0.1258 | 0.4313 | 10 of 12 |
| llama.cpp, Q8_0 | 0.1433 | 0.4059 | 11 of 12 |

Queries not in the reference's exact order (swapped pairs, with each arm's and the reference's margins):
- Models, probe / best way to learn a new programming language: docs 1/5: ref -7.385 vs -7.533 (gap 0.148), Models -7.408 vs -7.277; docs 3/5: ref -7.349 vs -7.533 (gap 0.184), Models -7.291 vs -7.277
- Models, probe / symptoms of vitamin D deficiency: docs 0/4: ref -3.399 vs -3.682 (gap 0.283), Models -3.468 vs -3.413
- llama.cpp, probe / symptoms of vitamin D deficiency: docs 0/4: ref -3.399 vs -3.682 (gap 0.283), llama.cpp -3.541 vs -3.441

Mean of |ours - ref| - |llama.cpp - ref|: -0.0175; paired bootstrap 95% interval over pairs (10000 resamples, seed 355): [-0.0417, +0.0065], which includes 0.
Primary (frozen): ours 0.1258 vs 1.10 x llama.cpp 0.1433 = 0.1576 -> AT LEAST AS CLOSE AS llama.cpp.
Tripwire (set after the review; not evidence): max abs(m_ours - m_llama.cpp) = 0.3384, bound 0.5 -> within.

| set | query | doc | m_ref | m_ours | m_llama.cpp | ours - ref | llama.cpp - ref |
|---|---|---:|---:|---:|---:|---:|---:|
| frozen | How many people live in Berlin? | 0 | 6.830 | 6.926 | 6.953 | +0.096 | +0.124 |
| frozen | How many people live in Berlin? | 1 | -8.168 | -7.903 | -7.936 | +0.266 | +0.233 |
| frozen | How many people live in Berlin? | 2 | 4.811 | 4.863 | 5.096 | +0.052 | +0.285 |
| frozen | How many people live in Berlin? | 3 | -10.442 | -10.364 | -10.291 | +0.078 | +0.151 |
| frozen | How many people live in Berlin? | 4 | -7.120 | -6.960 | -6.949 | +0.159 | +0.170 |
| frozen | How many people live in Berlin? | 5 | -8.271 | -8.380 | -8.456 | -0.109 | -0.185 |
| frozen | What causes the seasons on Earth? | 0 | 7.446 | 7.365 | 7.451 | -0.081 | +0.005 |
| frozen | What causes the seasons on Earth? | 1 | 3.338 | 3.443 | 3.378 | +0.105 | +0.040 |
| frozen | What causes the seasons on Earth? | 2 | -7.156 | -7.072 | -7.106 | +0.084 | +0.050 |
| frozen | What causes the seasons on Earth? | 3 | -9.197 | -9.284 | -9.275 | -0.087 | -0.078 |
| frozen | What causes the seasons on Earth? | 4 | -0.834 | -0.958 | -0.876 | -0.124 | -0.042 |
| frozen | What causes the seasons on Earth? | 5 | -8.403 | -8.346 | -8.107 | +0.057 | +0.295 |
| frozen | how do I reverse a linked list in java | 0 | 7.067 | 7.148 | 7.254 | +0.082 | +0.188 |
| frozen | how do I reverse a linked list in java | 1 | -6.466 | -6.366 | -6.403 | +0.100 | +0.063 |
| frozen | how do I reverse a linked list in java | 2 | 4.174 | 4.241 | 4.580 | +0.068 | +0.406 |
| frozen | how do I reverse a linked list in java | 3 | -8.655 | -8.566 | -8.515 | +0.088 | +0.140 |
| frozen | how do I reverse a linked list in java | 4 | 4.064 | 4.159 | 4.214 | +0.094 | +0.150 |
| frozen | how do I reverse a linked list in java | 5 | -2.901 | -2.709 | -2.609 | +0.192 | +0.292 |
| probe | What is the boiling point of water at high altitude? | 0 | 3.882 | 3.941 | 4.144 | +0.059 | +0.263 |
| probe | What is the boiling point of water at high altitude? | 1 | -3.007 | -2.936 | -3.191 | +0.071 | -0.184 |
| probe | What is the boiling point of water at high altitude? | 2 | -7.843 | -7.616 | -7.620 | +0.227 | +0.223 |
| probe | What is the boiling point of water at high altitude? | 3 | 1.361 | 1.538 | 1.628 | +0.178 | +0.267 |
| probe | What is the boiling point of water at high altitude? | 4 | -10.852 | -10.708 | -10.800 | +0.145 | +0.053 |
| probe | What is the boiling point of water at high altitude? | 5 | -2.310 | -2.345 | -2.271 | -0.035 | +0.039 |
| probe | Why did the Roman Empire fall? | 0 | 3.480 | 3.532 | 3.611 | +0.053 | +0.131 |
| probe | Why did the Roman Empire fall? | 1 | -7.231 | -7.188 | -7.354 | +0.043 | -0.123 |
| probe | Why did the Roman Empire fall? | 2 | 1.347 | 1.528 | 1.471 | +0.181 | +0.124 |
| probe | Why did the Roman Empire fall? | 3 | -8.016 | -7.763 | -7.939 | +0.253 | +0.077 |
| probe | Why did the Roman Empire fall? | 4 | -9.757 | -9.418 | -9.594 | +0.339 | +0.163 |
| probe | Why did the Roman Empire fall? | 5 | -3.525 | -3.645 | -3.705 | -0.120 | -0.181 |
| probe | best way to learn a new programming language | 0 | -1.771 | -1.558 | -1.419 | +0.213 | +0.352 |
| probe | best way to learn a new programming language | 1 | -7.385 | -7.408 | -7.362 | -0.022 | +0.024 |
| probe | best way to learn a new programming language | 2 | -5.628 | -5.465 | -5.599 | +0.162 | +0.028 |
| probe | best way to learn a new programming language | 3 | -7.349 | -7.291 | -7.292 | +0.058 | +0.057 |
| probe | best way to learn a new programming language | 4 | -5.838 | -5.993 | -6.078 | -0.155 | -0.240 |
| probe | best way to learn a new programming language | 5 | -7.533 | -7.277 | -7.546 | +0.257 | -0.012 |
| probe | how does a refrigerator keep food cold | 0 | -4.759 | -4.776 | -4.659 | -0.017 | +0.100 |
| probe | how does a refrigerator keep food cold | 1 | -5.203 | -4.907 | -5.216 | +0.296 | -0.013 |
| probe | how does a refrigerator keep food cold | 2 | -7.533 | -7.217 | -7.262 | +0.317 | +0.272 |
| probe | how does a refrigerator keep food cold | 3 | -4.438 | -4.354 | -4.462 | +0.084 | -0.025 |
| probe | how does a refrigerator keep food cold | 4 | -6.570 | -6.469 | -6.673 | +0.101 | -0.102 |
| probe | how does a refrigerator keep food cold | 5 | -7.797 | -7.754 | -7.766 | +0.042 | +0.031 |
| probe | symptoms of vitamin D deficiency | 0 | -3.399 | -3.468 | -3.541 | -0.069 | -0.141 |
| probe | symptoms of vitamin D deficiency | 1 | -4.374 | -4.039 | -4.161 | +0.336 | +0.213 |
| probe | symptoms of vitamin D deficiency | 2 | 1.503 | 1.935 | 1.901 | +0.431 | +0.397 |
| probe | symptoms of vitamin D deficiency | 3 | -5.670 | -5.562 | -5.596 | +0.108 | +0.074 |
| probe | symptoms of vitamin D deficiency | 4 | -3.682 | -3.413 | -3.441 | +0.270 | +0.241 |
| probe | symptoms of vitamin D deficiency | 5 | -5.460 | -5.358 | -5.495 | +0.103 | -0.035 |
| probe2 | What is the boiling point of water at high altitude? | 0 | -0.396 | -0.328 | -0.481 | +0.068 | -0.085 |
| probe2 | What is the boiling point of water at high altitude? | 1 | 6.489 | 6.610 | 6.654 | +0.121 | +0.165 |
| probe2 | What is the boiling point of water at high altitude? | 2 | 3.194 | 3.161 | 3.297 | -0.033 | +0.103 |
| probe2 | What is the boiling point of water at high altitude? | 3 | -5.256 | -5.230 | -5.175 | +0.026 | +0.081 |
| probe2 | What is the boiling point of water at high altitude? | 4 | -7.676 | -7.649 | -7.799 | +0.027 | -0.122 |
| probe2 | What is the boiling point of water at high altitude? | 5 | 6.057 | 6.219 | 6.134 | +0.162 | +0.076 |
| probe2 | best way to learn a new programming language | 0 | 1.933 | 1.911 | 2.020 | -0.022 | +0.087 |
| probe2 | best way to learn a new programming language | 1 | -2.642 | -2.601 | -2.775 | +0.041 | -0.133 |
| probe2 | best way to learn a new programming language | 2 | -4.872 | -4.856 | -4.776 | +0.016 | +0.096 |
| probe2 | best way to learn a new programming language | 3 | -1.385 | -1.402 | -1.373 | -0.016 | +0.013 |
| probe2 | best way to learn a new programming language | 4 | -3.266 | -3.037 | -2.921 | +0.229 | +0.345 |
| probe2 | best way to learn a new programming language | 5 | -3.924 | -3.781 | -4.094 | +0.143 | -0.170 |
| probe2 | how does a refrigerator keep food cold | 0 | -4.710 | -4.622 | -4.613 | +0.088 | +0.097 |
| probe2 | how does a refrigerator keep food cold | 1 | -3.466 | -3.468 | -3.561 | -0.002 | -0.094 |
| probe2 | how does a refrigerator keep food cold | 2 | -1.951 | -1.881 | -2.009 | +0.071 | -0.058 |
| probe2 | how does a refrigerator keep food cold | 3 | -4.229 | -4.261 | -4.149 | -0.032 | +0.081 |
| probe2 | how does a refrigerator keep food cold | 4 | 1.998 | 1.934 | 2.090 | -0.063 | +0.092 |
| probe2 | how does a refrigerator keep food cold | 5 | -8.511 | -8.266 | -8.167 | +0.245 | +0.343 |
| probe2 | symptoms of vitamin D deficiency | 0 | 2.298 | 2.376 | 2.485 | +0.078 | +0.187 |
| probe2 | symptoms of vitamin D deficiency | 1 | 0.629 | 0.811 | 0.924 | +0.182 | +0.295 |
| probe2 | symptoms of vitamin D deficiency | 2 | -2.682 | -2.625 | -2.576 | +0.057 | +0.106 |
| probe2 | symptoms of vitamin D deficiency | 3 | 5.417 | 5.518 | 5.469 | +0.102 | +0.052 |
| probe2 | symptoms of vitamin D deficiency | 4 | 0.359 | 0.774 | 0.579 | +0.415 | +0.220 |
| probe2 | symptoms of vitamin D deficiency | 5 | -5.699 | -5.543 | -5.568 | +0.155 | +0.131 |
