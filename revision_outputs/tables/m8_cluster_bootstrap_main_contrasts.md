| table   | reader                | policy               | contrast                    |   diff_pts |   qboot_lo |   qboot_hi |   cluster_lo |   cluster_hi |   datasets_positive |
|:--------|:----------------------|:---------------------|:----------------------------|-----------:|-----------:|-----------:|-------------:|-------------:|--------------------:|
| Table 6 | Qwen2.5-7B-Instruct   | closed_book          | vs always-retrieve          |   -15.1333 |   -16.8333 |   -13.4333 |     -23.7000 |      -6.3000 |                   1 |
| Table 6 | Qwen2.5-7B-Instruct   | closed_book          | vs random at same call rate |     0.0000 |     0.0000 |     0.0000 |       0.0000 |       0.0000 |                   0 |
| Table 6 | Qwen2.5-7B-Instruct   | single_rag           | vs random at same call rate |     0.0000 |     0.0000 |     0.0000 |       0.0000 |       0.0000 |                   0 |
| Table 6 | Qwen2.5-7B-Instruct   | ircot                | vs always-retrieve          |    -0.9667 |    -2.1667 |     0.2333 |      -3.5333 |       1.6667 |                   2 |
| Table 6 | Qwen2.5-7B-Instruct   | ircot                | vs random at same call rate |    -0.9667 |    -2.1667 |     0.2333 |      -3.5333 |       1.6667 |                   2 |
| Table 6 | Qwen2.5-7B-Instruct   | flare@0.5            | vs always-retrieve          |    -4.1667 |    -5.6667 |    -2.7000 |      -6.9000 |      -1.6333 |                   1 |
| Table 6 | Qwen2.5-7B-Instruct   | flare@0.5            | vs random at same call rate |    -1.3301 |    -2.7317 |     0.0444 |      -3.7312 |       1.3613 |                   2 |
| Table 6 | Qwen2.5-7B-Instruct   | flare@0.3            | vs always-retrieve          |    -8.9333 |   -10.5333 |    -7.3667 |     -12.7333 |      -5.3333 |                   0 |
| Table 6 | Qwen2.5-7B-Instruct   | flare@0.3            | vs random at same call rate |    -0.6490 |    -1.9371 |     0.6229 |      -4.4122 |       2.8504 |                   2 |
| Table 6 | Qwen2.5-7B-Instruct   | dragin_lite@1.0      | vs always-retrieve          |    -2.2000 |    -3.6333 |    -0.8000 |      -4.6333 |      -0.1000 |                   1 |
| Table 6 | Qwen2.5-7B-Instruct   | dragin_lite@1.0      | vs random at same call rate |     1.3963 |     0.0694 |     2.6580 |      -0.2995 |       4.0079 |                   4 |
| Table 6 | Qwen2.5-7B-Instruct   | dragin_lite@1.5      | vs always-retrieve          |    -9.7667 |   -11.4333 |    -8.1333 |     -14.8667 |      -4.6667 |                   0 |
| Table 6 | Qwen2.5-7B-Instruct   | dragin_lite@1.5      | vs random at same call rate |     1.2348 |    -0.0570 |     2.4938 |      -2.1650 |       4.7450 |                   4 |
| Table 6 | Qwen2.5-7B-Instruct   | prompted_searchr1    | vs always-retrieve          |     0.8000 |    -0.7667 |     2.3333 |      -3.5333 |       5.5333 |                   3 |
| Table 6 | Qwen2.5-7B-Instruct   | prompted_searchr1    | vs random at same call rate |     2.7943 |     1.2818 |     4.2620 |      -0.8432 |       6.4317 |                   4 |
| Table 6 | Qwen2.5-7B-Instruct   | adaptive_rag(router) | vs always-retrieve          |     0.1333 |    -1.1000 |     1.3667 |      -3.7667 |       4.3333 |                   3 |
| Table 6 | Qwen2.5-7B-Instruct   | adaptive_rag(router) | vs random at same call rate |     3.8523 |     2.8198 |     4.9062 |       2.5635 |       5.6124 |                   6 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:verbal_conf     | vs always-retrieve          |    -0.8333 |    -1.8333 |     0.1667 |      -2.6667 |       0.9333 |                   2 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:verbal_conf     | vs random at same call rate |     2.4985 |     1.9252 |     3.0469 |       0.7087 |       5.2902 |                   5 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:mean_logprob    | vs always-retrieve          |    -1.3000 |    -2.3000 |    -0.3000 |      -3.3342 |       0.4333 |                   3 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:mean_logprob    | vs random at same call rate |     1.7186 |     1.2176 |     2.2213 |       0.1749 |       3.9219 |                   5 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:consistency     | vs always-retrieve          |    -0.7333 |    -1.6667 |     0.2000 |      -1.8000 |       0.2667 |                   2 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:consistency     | vs random at same call rate |     2.0100 |     1.4764 |     2.5338 |       0.4131 |       4.4847 |                   4 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:probe           | vs always-retrieve          |    -0.9667 |    -1.8667 |    -0.0667 |      -2.4000 |       0.3017 |                   1 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:probe           | vs random at same call rate |     1.2779 |     0.8301 |     1.7278 |       0.4131 |       2.6521 |                   5 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:g:hgb:D      | vs always-retrieve          |    -1.5000 |    -2.5000 |    -0.5000 |      -3.4667 |       0.2333 |                   2 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:g:hgb:D      | vs random at same call rate |     3.2691 |     2.5089 |     4.0191 |       1.2219 |       5.9761 |                   6 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:n:lr:D       | vs always-retrieve          |    -0.4667 |    -1.3000 |     0.4000 |      -1.7000 |       1.0333 |                   1 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:n:lr:D       | vs random at same call rate |     3.2919 |     2.5428 |     4.0295 |       1.0203 |       5.8632 |                   5 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:oracle          | vs always-retrieve          |     4.4000 |     3.5333 |     5.2667 |       0.6333 |       8.0333 |                   5 |
| Table 6 | Qwen2.5-7B-Instruct   | gate:oracle          | vs random at same call rate |     8.7154 |     8.0614 |     9.3859 |       4.8072 |      12.6256 |                   5 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:n:hgb:D      | vs always-retrieve          |    -0.2000 |    -1.0333 |     0.6333 |      -1.1667 |       1.0667 |                   2 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:n:hgb:D      | vs random at same call rate |     3.6818 |     2.9473 |     4.4114 |       1.2624 |       6.6069 |                   5 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:g:lr:D       | vs always-retrieve          |    -1.9000 |    -2.8667 |    -0.9333 |      -3.4667 |      -0.2000 |                   1 |
| Table 8 | Qwen2.5-7B-Instruct   | learned:g:lr:D       | vs random at same call rate |     2.1004 |     1.3617 |     2.8263 |       0.7681 |       3.9391 |                   6 |
| Table 6 | Llama-3.1-8B-Instruct | closed_book          | vs always-retrieve          |    -9.5333 |   -11.2333 |    -7.8333 |     -16.1667 |      -3.1667 |                   1 |
| Table 6 | Llama-3.1-8B-Instruct | closed_book          | vs random at same call rate |     0.0000 |     0.0000 |     0.0000 |       0.0000 |       0.0000 |                   0 |
| Table 6 | Llama-3.1-8B-Instruct | single_rag           | vs random at same call rate |     0.0000 |     0.0000 |     0.0000 |       0.0000 |       0.0000 |                   0 |
| Table 6 | Llama-3.1-8B-Instruct | ircot                | vs always-retrieve          |     0.8333 |    -0.5333 |     2.1667 |      -1.8667 |       3.6000 |                   3 |
| Table 6 | Llama-3.1-8B-Instruct | ircot                | vs random at same call rate |     0.8333 |    -0.5333 |     2.1667 |      -1.8667 |       3.6000 |                   3 |
| Table 6 | Llama-3.1-8B-Instruct | flare@0.5            | vs always-retrieve          |    -6.4333 |    -8.0667 |    -4.8000 |     -10.7667 |      -1.6000 |                   1 |
| Table 6 | Llama-3.1-8B-Instruct | flare@0.5            | vs random at same call rate |    -6.4284 |    -8.0613 |    -4.7948 |     -10.7667 |      -1.5936 |                   1 |
| Table 6 | Llama-3.1-8B-Instruct | flare@0.3            | vs always-retrieve          |    -6.3667 |    -8.0333 |    -4.7000 |     -10.4000 |      -2.0667 |                   1 |
| Table 6 | Llama-3.1-8B-Instruct | flare@0.3            | vs random at same call rate |    -6.2955 |    -7.9512 |    -4.6561 |     -10.2949 |      -1.9620 |                   1 |
| Table 6 | Llama-3.1-8B-Instruct | dragin_lite@1.0      | vs always-retrieve          |    -2.5667 |    -3.9000 |    -1.2325 |      -5.4333 |       0.5333 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | dragin_lite@1.0      | vs random at same call rate |    -2.5509 |    -3.8819 |    -1.2146 |      -5.4279 |       0.5580 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | dragin_lite@1.5      | vs always-retrieve          |    -2.9667 |    -4.3667 |    -1.6000 |      -5.8667 |       0.0342 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | dragin_lite@1.5      | vs random at same call rate |    -2.5261 |    -3.8871 |    -1.1944 |      -5.4777 |       0.5087 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | prompted_searchr1    | vs always-retrieve          |    -0.1333 |    -1.6675 |     1.4333 |      -3.0000 |       3.4000 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | prompted_searchr1    | vs random at same call rate |    -0.1000 |    -1.6407 |     1.4664 |      -2.9728 |       3.4232 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | adaptive_rag(router) | vs always-retrieve          |     2.1000 |     0.7667 |     3.5000 |      -2.4667 |       7.7333 |                   3 |
| Table 6 | Llama-3.1-8B-Instruct | adaptive_rag(router) | vs random at same call rate |     4.8311 |     3.7387 |     5.9465 |       1.8267 |       8.6557 |                   5 |
| Table 6 | Llama-3.1-8B-Instruct | gate:verbal_conf     | vs always-retrieve          |    -1.2333 |    -2.4000 |    -0.0333 |      -3.6667 |       0.8000 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | gate:verbal_conf     | vs random at same call rate |     1.0641 |     0.5862 |     1.5399 |      -0.0848 |       2.7659 |                   3 |
| Table 6 | Llama-3.1-8B-Instruct | gate:mean_logprob    | vs always-retrieve          |    -0.1667 |    -1.3333 |     1.0000 |      -1.9333 |       1.6667 |                   2 |
| Table 6 | Llama-3.1-8B-Instruct | gate:mean_logprob    | vs random at same call rate |     2.6038 |     1.9552 |     3.2638 |       1.1530 |       4.5194 |                   5 |
| Table 6 | Llama-3.1-8B-Instruct | gate:consistency     | vs always-retrieve          |    -1.0667 |    -2.2667 |     0.1000 |      -2.4000 |       0.2667 |                   3 |
| Table 6 | Llama-3.1-8B-Instruct | gate:consistency     | vs random at same call rate |     1.6192 |     0.9983 |     2.2427 |       0.2979 |       3.0005 |                   4 |
| Table 6 | Llama-3.1-8B-Instruct | gate:probe           | vs always-retrieve          |    -1.9333 |    -3.1667 |    -0.7000 |      -3.9667 |       0.2000 |                   1 |
| Table 6 | Llama-3.1-8B-Instruct | gate:probe           | vs random at same call rate |     1.3033 |     0.5996 |     2.0063 |       0.1811 |       2.3531 |                   4 |
| Table 8 | Llama-3.1-8B-Instruct | learned:g:hgb:D      | vs always-retrieve          |    -1.5667 |    -2.7667 |    -0.3667 |      -4.0333 |       1.2667 |                   1 |
| Table 8 | Llama-3.1-8B-Instruct | learned:g:hgb:D      | vs random at same call rate |     2.3381 |     1.5064 |     3.1778 |       1.1632 |       3.5753 |                   6 |
| Table 8 | Llama-3.1-8B-Instruct | learned:n:lr:D       | vs always-retrieve          |     1.0000 |    -0.0333 |     2.0333 |      -1.4333 |       3.8342 |                   4 |
| Table 8 | Llama-3.1-8B-Instruct | learned:n:lr:D       | vs random at same call rate |     4.4275 |     3.5929 |     5.2474 |       2.7598 |       5.7389 |                   6 |
| Table 6 | Llama-3.1-8B-Instruct | gate:oracle          | vs always-retrieve          |     6.3667 |     5.3667 |     7.3667 |       1.7667 |      11.1000 |                   5 |
| Table 6 | Llama-3.1-8B-Instruct | gate:oracle          | vs random at same call rate |     9.7173 |     9.0077 |    10.4469 |       5.5329 |      13.2172 |                   5 |
| Table 8 | Llama-3.1-8B-Instruct | learned:n:hgb:D      | vs always-retrieve          |     0.4667 |    -0.6000 |     1.5333 |      -2.4667 |       3.5000 |                   4 |
| Table 8 | Llama-3.1-8B-Instruct | learned:n:hgb:D      | vs random at same call rate |     4.1267 |     3.2936 |     4.9550 |       2.5073 |       5.4285 |                   6 |
| Table 8 | Llama-3.1-8B-Instruct | learned:g:lr:D       | vs always-retrieve          |    -1.2333 |    -2.4667 |    -0.0000 |      -3.3333 |       1.4667 |                   1 |
| Table 8 | Llama-3.1-8B-Instruct | learned:g:lr:D       | vs random at same call rate |     2.5087 |     1.7521 |     3.2693 |       0.9787 |       4.1435 |                   6 |
