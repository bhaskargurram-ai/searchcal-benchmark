| block                 | method                                         |   calls |   tokens_mean |   tokens_per_correct_cover |   tokens_per_correct_wb |   acc_cover |
|:----------------------|:-----------------------------------------------|--------:|--------------:|---------------------------:|------------------------:|------------:|
| Qwen2.5-7B-Instruct   | Closed book                                    |  0.0000 |       64.1370 |                   520.0024 |                597.3752 |      0.2200 |
| Qwen2.5-7B-Instruct   | Always retrieve (1 call)                       |  1.0000 |      874.6513 |                  3801.8873 |               4182.2827 |      0.3713 |
| Qwen2.5-7B-Instruct   | IRCoT                                          |  3.7853 |     3990.3133 |                 15422.4837 |              16794.3860 |      0.3617 |
| Qwen2.5-7B-Instruct   | FLARE                                          |  1.7557 |     2431.0497 |                 11707.4107 |              12250.9404 |      0.3297 |
| Qwen2.5-7B-Instruct   | FLARE (0.3)                                    |  0.5457 |     1209.1517 |                  6944.2563 |               7799.2015 |      0.2820 |
| Qwen2.5-7B-Instruct   | DRAGIN-lite                                    |  1.5277 |     2246.6957 |                 10953.9184 |              11629.1934 |      0.3493 |
| Qwen2.5-7B-Instruct   | DRAGIN-lite (1.5)                              |  0.3033 |      887.9050 |                  4738.4204 |               5309.7536 |      0.2737 |
| Qwen2.5-7B-Instruct   | Prompted agent                                 |  1.4720 |     1979.3270 |                  7016.8327 |               7274.5329 |      0.3793 |
| Qwen2.5-7B-Instruct   | Adaptive-RAG router                            |  1.8703 |     1983.7617 |                  9648.6346 |              10786.3794 |      0.3727 |
| Qwen2.5-7B-Instruct   | Random gate (exact, rate of mean-logprob gate) |  0.5217 |      480.1918 |                  1545.3046 |               1661.4889 |      0.3411 |
| Qwen2.5-7B-Instruct   | Verbal-confidence gate                         |  0.5333 |      605.7137 |                  2083.6307 |               2262.6515 |      0.3630 |
| Qwen2.5-7B-Instruct   | Mean-logprob gate                              |  0.5217 |      512.4677 |                  1584.6630 |               1699.2367 |      0.3583 |
| Qwen2.5-7B-Instruct   | Self-consistency gate                          |  0.5563 |      606.6353 |                  2193.2165 |               2340.8478 |      0.3640 |
| Qwen2.5-7B-Instruct   | Probe gate                                     |  0.6167 |      595.3710 |                  1729.7464 |               1819.9476 |      0.3617 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, GBT, D (pre-specified)     |  0.5960 |      747.1163 |                  3215.5933 |               3564.8668 |      0.3563 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, LR, D                 |  0.7640 |      896.1490 |                  4322.9896 |               4640.5714 |      0.3667 |
| Qwen2.5-7B-Instruct   | Oracle gate [privileged ceiling]               |  0.6220 |      571.2427 |                  1567.3313 |               1671.0052 |      0.4153 |
| Llama-3.1-8B-Instruct | Closed book                                    |  0.0000 |       88.4250 |                   585.2455 |                740.0656 |      0.2927 |
| Llama-3.1-8B-Instruct | Always retrieve (1 call)                       |  1.0000 |      866.5950 |                  3686.2487 |               4008.6392 |      0.3880 |
| Llama-3.1-8B-Instruct | IRCoT                                          |  4.8000 |     7001.5597 |                 23459.5836 |              24427.3498 |      0.3963 |
| Llama-3.1-8B-Instruct | FLARE                                          |  5.4117 |     7563.8690 |                 31482.5370 |              33315.9821 |      0.3237 |
| Llama-3.1-8B-Instruct | FLARE (0.3)                                    |  4.6090 |     6807.9153 |                 28856.5624 |              30327.4419 |      0.3243 |
| Llama-3.1-8B-Instruct | DRAGIN-lite                                    |  5.0337 |     7223.7433 |                 28834.7264 |              30094.7458 |      0.3623 |
| Llama-3.1-8B-Instruct | DRAGIN-lite (1.5)                              |  2.6453 |     5199.5477 |                 21181.8363 |              22036.2206 |      0.3583 |
| Llama-3.1-8B-Instruct | Prompted agent                                 |  2.5880 |     4704.5390 |                 18191.4567 |              19521.7277 |      0.3867 |
| Llama-3.1-8B-Instruct | Adaptive-RAG router                            |  2.0680 |     2942.2243 |                 13509.1661 |              14710.0673 |      0.4090 |
| Llama-3.1-8B-Instruct | Random gate (exact, rate of mean-logprob gate) |  0.4557 |      440.1104 |                  1422.5455 |               1590.1424 |      0.3603 |
| Llama-3.1-8B-Instruct | Verbal-confidence gate                         |  0.4250 |      536.5423 |                  1851.6621 |               2163.2488 |      0.3757 |
| Llama-3.1-8B-Instruct | Mean-logprob gate                              |  0.4557 |      479.4127 |                  1445.7235 |               1613.5463 |      0.3863 |
| Llama-3.1-8B-Instruct | Self-consistency gate                          |  0.4347 |      556.0700 |                  2133.9925 |               2533.1804 |      0.3773 |
| Llama-3.1-8B-Instruct | Probe gate                                     |  0.4280 |      453.5057 |                  1448.5528 |               1614.4093 |      0.3687 |
| Llama-3.1-8B-Instruct | Learned gate, gain, GBT, D (pre-specified)     |  0.4733 |      670.4673 |                  3075.4003 |               3500.9728 |      0.3723 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, LR, D                 |  0.6513 |      829.1457 |                  3800.1842 |               4214.9453 |      0.3980 |
| Llama-3.1-8B-Instruct | Oracle gate [privileged ceiling]               |  0.5473 |      516.9600 |                  1389.9039 |               1567.2338 |      0.4517 |
| Released agent        | HiPRAG                                         |  1.9590 |     3447.7237 |                  7390.8037 |               7616.6960 |      0.5377 |
| Released agent        | ASearcher                                      |  3.0383 |     8225.6287 |                 21204.7147 |              21850.6451 |      0.4510 |
| Released agent        | ReSearch                                       |  2.8870 |     6626.7810 |                 18084.2130 |              18611.1066 |      0.4453 |
| Released agent        | R1-Searcher                                    |  2.2027 |     4485.2960 |                 11924.1795 |              12329.9643 |      0.4370 |
| Released agent        | Search-R1                                      |  2.4960 |     3464.5437 |                  9990.9743 |              10365.1723 |      0.4357 |
| Released agent        | StepSearch                                     |  2.0837 |     2913.7267 |                  8354.1394 |               8668.3438 |      0.4080 |
| Released agent        | ZeroSearch                                     |  1.1057 |     1526.4310 |                  5595.7160 |               5777.6139 |      0.3733 |
| Released agent        | Self-RAG                                       |  0.9647 |     1139.5860 |                  5177.7188 |               5658.6757 |      0.3630 |
