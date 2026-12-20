| reader                | scenario                                                        |   signals |   mean_change |   max_abs_change |   best_observed |   best_corrected |
|:----------------------|:----------------------------------------------------------------|----------:|--------------:|-----------------:|----------------:|-----------------:|
| Llama-3.1-8B-Instruct | pooled audit rate (FP 0.152), a0 and a1                         |        11 |       -0.0076 |           0.0106 |          0.6434 |           0.6328 |
| Llama-3.1-8B-Instruct | reader answers, human consensus (FP 0.275, FN 0.188), a0 and a1 |        11 |        0.0146 |           0.0482 |          0.6434 |           0.6076 |
| Llama-3.1-8B-Instruct | reader rates, a0 only                                           |        11 |       -0.0199 |           0.0271 |          0.6434 |           0.6163 |
| Llama-3.1-8B-Instruct | reader rates, a1 only                                           |        11 |        0.0326 |           0.0703 |          0.6434 |           0.6284 |
| Qwen2.5-7B-Instruct   | pooled audit rate (FP 0.152), a0 and a1                         |        11 |       -0.0028 |           0.0044 |          0.6885 |           0.6840 |
| Qwen2.5-7B-Instruct   | reader answers, human consensus (FP 0.275, FN 0.188), a0 and a1 |        11 |       -0.0051 |           0.0597 |          0.6885 |           0.6288 |
| Qwen2.5-7B-Instruct   | reader rates, a0 only                                           |        11 |       -0.0113 |           0.0159 |          0.6885 |           0.6726 |
| Qwen2.5-7B-Instruct   | reader rates, a1 only                                           |        11 |        0.0064 |           0.0479 |          0.6885 |           0.6425 |
