| setting          | reader                | gate              |   diff |   p_raw |   p_holm_original | original_family              | family                       |   p_holm_harmonised |
|:-----------------|:----------------------|:------------------|-------:|--------:|------------------:|:-----------------------------|:-----------------------------|--------------------:|
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:g:hgb:D   | 0.0234 |  0.0590 |            0.6485 | 24 learned configurations    | confirmatory (pre-specified) |              0.0590 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:g:hgb:D   | 0.0327 |  0.0067 |            0.1071 | 24 learned configurations    | confirmatory (pre-specified) |              0.0134 |
| fresh (Table 9)  | Llama-3.1-8B-Instruct | learned:g:hgb:D   | 0.0235 |  0.0000 |          nan      | none (unadjusted in Table 9) | confirmatory (pre-specified) |              0.0000 |
| fresh (Table 9)  | Qwen2.5-7B-Instruct   | learned:g:hgb:D   | 0.0354 |  0.0000 |          nan      | none (unadjusted in Table 9) | confirmatory (pre-specified) |              0.0000 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:min_prob     | 0.0264 |  0.0372 |            0.5211 | 14 uncertainty gates         | exploratory                  |              0.9306 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:mean_logprob | 0.0260 |  0.0422 |            0.5491 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:neg_entropy  | 0.0230 |  0.0770 |            0.8473 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:consistency  | 0.0162 |  0.2084 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:probe        | 0.0130 |  0.3043 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:verbal_conf  | 0.0106 |  0.4185 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Llama-3.1-8B-Instruct | gate:no_need      | 0.0091 |  0.4807 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:verbal_conf  | 0.0250 |  0.0461 |            0.5530 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:consistency  | 0.0201 |  0.1131 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:min_prob     | 0.0191 |  0.1315 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:mean_logprob | 0.0172 |  0.1760 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:neg_entropy  | 0.0161 |  0.2018 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:probe        | 0.0128 |  0.3105 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Section 6.2) | Qwen2.5-7B-Instruct   | gate:no_need      | 0.0082 |  0.5186 |            1.0000 | 14 uncertainty gates         | exploratory                  |              1.0000 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:n:lr:D    | 0.0443 |  0.0004 |            0.0095 | 24 learned configurations    | exploratory                  |              0.0142 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:n:hgb:DSC | 0.0426 |  0.0006 |            0.0139 | 24 learned configurations    | exploratory                  |              0.0211 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:n:lr:DSC  | 0.0427 |  0.0007 |            0.0149 | 24 learned configurations    | exploratory                  |              0.0230 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:n:hgb:D   | 0.0413 |  0.0009 |            0.0190 | 24 learned configurations    | exploratory                  |              0.0299 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:g:lr:DSC  | 0.0267 |  0.0324 |            0.4463 | 24 learned configurations    | exploratory                  |              0.8607 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:g:lr:D    | 0.0251 |  0.0446 |            0.5346 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:g:hgb:DSC | 0.0206 |  0.0943 |            0.8487 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:n:lr:Q    | 0.0153 |  0.2215 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:n:hgb:Q   | 0.0136 |  0.2767 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:g:hgb:Q   | 0.0130 |  0.2965 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Llama-3.1-8B-Instruct | learned:g:lr:Q    | 0.0093 |  0.4593 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:g:hgb:DSC | 0.0388 |  0.0012 |            0.0234 | 24 learned configurations    | exploratory                  |              0.0375 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:n:hgb:D   | 0.0368 |  0.0024 |            0.0462 | 24 learned configurations    | exploratory                  |              0.0754 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:n:hgb:DSC | 0.0355 |  0.0035 |            0.0631 | 24 learned configurations    | exploratory                  |              0.1051 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:n:lr:DSC  | 0.0347 |  0.0044 |            0.0753 | 24 learned configurations    | exploratory                  |              0.1285 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:n:lr:D    | 0.0329 |  0.0070 |            0.1071 | 24 learned configurations    | exploratory                  |              0.1950 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:g:lr:DSC  | 0.0263 |  0.0319 |            0.4463 | 24 learned configurations    | exploratory                  |              0.8607 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:g:lr:D    | 0.0210 |  0.0841 |            0.8410 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:n:hgb:Q   | 0.0163 |  0.1825 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:n:lr:Q    | 0.0121 |  0.3312 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:g:lr:Q    | 0.0039 |  0.7465 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| CV (Table 8)     | Qwen2.5-7B-Instruct   | learned:g:hgb:Q   | 0.0024 |  0.8401 |            1.0000 | 24 learned configurations    | exploratory                  |              1.0000 |
| fresh (Table 9)  | Llama-3.1-8B-Instruct | learned:n:hgb:D   | 0.0311 |  0.0000 |          nan      | none (unadjusted in Table 9) | exploratory                  |              0.0000 |
| fresh (Table 9)  | Llama-3.1-8B-Instruct | learned:n:lr:D    | 0.0319 |  0.0000 |          nan      | none (unadjusted in Table 9) | exploratory                  |              0.0000 |
| fresh (Table 9)  | Llama-3.1-8B-Instruct | learned:g:lr:D    | 0.0193 |  0.0000 |          nan      | none (unadjusted in Table 9) | exploratory                  |              0.0001 |
| fresh (Table 9)  | Qwen2.5-7B-Instruct   | learned:n:lr:D    | 0.0326 |  0.0000 |          nan      | none (unadjusted in Table 9) | exploratory                  |              0.0000 |
| fresh (Table 9)  | Qwen2.5-7B-Instruct   | learned:g:lr:D    | 0.0355 |  0.0000 |          nan      | none (unadjusted in Table 9) | exploratory                  |              0.0000 |
| fresh (Table 9)  | Qwen2.5-7B-Instruct   | learned:n:hgb:D   | 0.0348 |  0.0000 |          nan      | none (unadjusted in Table 9) | exploratory                  |              0.0000 |
