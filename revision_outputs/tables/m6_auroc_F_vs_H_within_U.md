| reader                | signal                            |   auroc_F_vs_H_within_U |   ci_lo |   ci_hi |   n_U |   n_F |   share_F_in_U |   auroc_necessity |   auroc_gplus |
|:----------------------|:----------------------------------|------------------------:|--------:|--------:|------:|------:|---------------:|------------------:|--------------:|
| Qwen2.5-7B-Instruct   | Verbal confidence                 |                  0.4742 |  0.4467 |  0.4997 |  2315 |   599 |         0.2587 |            0.7833 |        0.5486 |
| Qwen2.5-7B-Instruct   | Need-search prompt                |                  0.4917 |  0.4638 |  0.5175 |  2315 |   599 |         0.2587 |            0.4996 |        0.4908 |
| Qwen2.5-7B-Instruct   | Mean log-probability              |                  0.5268 |  0.5002 |  0.5522 |  2315 |   599 |         0.2587 |            0.8647 |        0.6050 |
| Qwen2.5-7B-Instruct   | Minimum token probability         |                  0.5420 |  0.5155 |  0.5689 |  2315 |   599 |         0.2587 |            0.8614 |        0.6115 |
| Qwen2.5-7B-Instruct   | Entropy                           |                  0.5050 |  0.4787 |  0.5303 |  2315 |   599 |         0.2587 |            0.8647 |        0.5912 |
| Qwen2.5-7B-Instruct   | Self-consistency (8 samples)      |                  0.5307 |  0.5039 |  0.5568 |  2315 |   599 |         0.2587 |            0.8578 |        0.6027 |
| Qwen2.5-7B-Instruct   | Linear probe                      |                  0.4080 |  0.3808 |  0.4330 |  2315 |   599 |         0.2587 |            0.8481 |        0.5032 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, LR, Q    |                  0.4361 |  0.4097 |  0.4613 |  2315 |   599 |         0.2587 |            0.7044 |        0.4940 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, LR, D    |                  0.4671 |  0.4435 |  0.4922 |  2315 |   599 |         0.2587 |            0.9092 |        0.5715 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, LR, DSC  |                  0.4679 |  0.4442 |  0.4931 |  2315 |   599 |         0.2587 |            0.9135 |        0.5716 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, GBT, Q   |                  0.4186 |  0.3924 |  0.4426 |  2315 |   599 |         0.2587 |            0.7286 |        0.4842 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, GBT, D   |                  0.4841 |  0.4587 |  0.5105 |  2315 |   599 |         0.2587 |            0.9109 |        0.5866 |
| Qwen2.5-7B-Instruct   | Learned gate, necessity, GBT, DSC |                  0.4887 |  0.4630 |  0.5157 |  2315 |   599 |         0.2587 |            0.9137 |        0.5882 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, LR, Q         |                  0.6266 |  0.6010 |  0.6525 |  2315 |   599 |         0.2587 |            0.5685 |        0.6293 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, LR, D         |                  0.6130 |  0.5875 |  0.6375 |  2315 |   599 |         0.2587 |            0.7737 |        0.6592 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, LR, DSC       |                  0.6136 |  0.5884 |  0.6384 |  2315 |   599 |         0.2587 |            0.7769 |        0.6601 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, GBT, Q        |                  0.6229 |  0.5955 |  0.6496 |  2315 |   599 |         0.2587 |            0.5542 |        0.6158 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, GBT, D        |                  0.6554 |  0.6277 |  0.6806 |  2315 |   599 |         0.2587 |            0.7454 |        0.6885 |
| Qwen2.5-7B-Instruct   | Learned gate, gain, GBT, DSC      |                  0.6656 |  0.6392 |  0.6909 |  2315 |   599 |         0.2587 |            0.7515 |        0.6984 |
| Llama-3.1-8B-Instruct | Verbal confidence                 |                  0.4531 |  0.4240 |  0.4807 |  2071 |   478 |         0.2308 |            0.7222 |        0.5344 |
| Llama-3.1-8B-Instruct | Need-search prompt                |                  0.4094 |  0.3788 |  0.4396 |  2071 |   478 |         0.2308 |            0.7826 |        0.5024 |
| Llama-3.1-8B-Instruct | Mean log-probability              |                  0.4587 |  0.4265 |  0.4899 |  2071 |   478 |         0.2308 |            0.8865 |        0.5730 |
| Llama-3.1-8B-Instruct | Minimum token probability         |                  0.4630 |  0.4320 |  0.4946 |  2071 |   478 |         0.2308 |            0.8974 |        0.5771 |
| Llama-3.1-8B-Instruct | Entropy                           |                  0.4477 |  0.4182 |  0.4767 |  2071 |   478 |         0.2308 |            0.8563 |        0.5583 |
| Llama-3.1-8B-Instruct | Self-consistency (8 samples)      |                  0.4461 |  0.4172 |  0.4759 |  2071 |   478 |         0.2308 |            0.8908 |        0.5459 |
| Llama-3.1-8B-Instruct | Linear probe                      |                  0.3636 |  0.3354 |  0.3926 |  2071 |   478 |         0.2308 |            0.8610 |        0.4993 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, LR, Q    |                  0.3884 |  0.3604 |  0.4173 |  2071 |   478 |         0.2308 |            0.6807 |        0.4667 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, LR, D    |                  0.4251 |  0.3958 |  0.4558 |  2071 |   478 |         0.2308 |            0.9264 |        0.5659 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, LR, DSC  |                  0.4299 |  0.3998 |  0.4609 |  2071 |   478 |         0.2308 |            0.9322 |        0.5666 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, GBT, Q   |                  0.3834 |  0.3557 |  0.4110 |  2071 |   478 |         0.2308 |            0.7140 |        0.4685 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, GBT, D   |                  0.4080 |  0.3794 |  0.4388 |  2071 |   478 |         0.2308 |            0.9292 |        0.5502 |
| Llama-3.1-8B-Instruct | Learned gate, necessity, GBT, DSC |                  0.4048 |  0.3773 |  0.4355 |  2071 |   478 |         0.2308 |            0.9370 |        0.5502 |
| Llama-3.1-8B-Instruct | Learned gate, gain, LR, Q         |                  0.6033 |  0.5737 |  0.6349 |  2071 |   478 |         0.2308 |            0.5419 |        0.5873 |
| Llama-3.1-8B-Instruct | Learned gate, gain, LR, D         |                  0.5933 |  0.5651 |  0.6229 |  2071 |   478 |         0.2308 |            0.8054 |        0.6434 |
| Llama-3.1-8B-Instruct | Learned gate, gain, LR, DSC       |                  0.5954 |  0.5678 |  0.6242 |  2071 |   478 |         0.2308 |            0.8132 |        0.6439 |
| Llama-3.1-8B-Instruct | Learned gate, gain, GBT, Q        |                  0.5896 |  0.5600 |  0.6195 |  2071 |   478 |         0.2308 |            0.5411 |        0.5869 |
| Llama-3.1-8B-Instruct | Learned gate, gain, GBT, D        |                  0.5776 |  0.5476 |  0.6088 |  2071 |   478 |         0.2308 |            0.7500 |        0.6142 |
| Llama-3.1-8B-Instruct | Learned gate, gain, GBT, DSC      |                  0.5803 |  0.5497 |  0.6100 |  2071 |   478 |         0.2308 |            0.7596 |        0.6179 |
