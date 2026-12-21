| split   | reader                | gate                       |   calls |    acc | comparison                                    |   ref_acc |   d_pts |    d_lo |    d_hi |
|:--------|:----------------------|:---------------------------|--------:|-------:|:----------------------------------------------|----------:|--------:|--------:|--------:|
| main    | Qwen2.5-7B-Instruct   | top-1 score                |  0.6643 | 0.3640 | matched random (per-dataset rates)            |    0.3455 |  1.8494 |  1.2355 |  2.4599 |
| main    | Qwen2.5-7B-Instruct   | top-1 score                |  0.6643 | 0.3640 | matched random (overall rate)                 |    0.3205 |  4.3464 |  3.5649 |  5.1232 |
| main    | Qwen2.5-7B-Instruct   | top-1 score                |  0.6643 | 0.3640 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.1333 | -0.8333 |  0.6000 |
| main    | Qwen2.5-7B-Instruct   | top-1 score                |  0.6643 | 0.3640 | dataset-ID gate (necessity), natural rate     |    0.3473 |  1.6667 |  0.7000 |  2.6333 |
| main    | Qwen2.5-7B-Instruct   | top-1 score                |  0.6643 | 0.3640 | best dataset-ID gate at the same overall rate |    0.3651 | -0.1072 | -0.8002 |  0.6150 |
| main    | Qwen2.5-7B-Instruct   | top-1 score                |  0.6643 | 0.3640 | always retrieve                               |    0.3713 | -0.7333 | -1.5667 |  0.1000 |
| main    | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8500 | 0.3607 | matched random (per-dataset rates)            |    0.3495 |  1.1181 |  0.5136 |  1.7172 |
| main    | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8500 | 0.3607 | matched random (overall rate)                 |    0.3486 |  1.2033 |  0.5967 |  1.8101 |
| main    | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8500 | 0.3607 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.4667 | -1.4000 |  0.5000 |
| main    | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8500 | 0.3607 | dataset-ID gate (necessity), natural rate     |    0.3473 |  1.3333 |  0.3333 |  2.3667 |
| main    | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8500 | 0.3607 | best dataset-ID gate at the same overall rate |    0.3719 | -1.1267 | -1.9934 | -0.2699 |
| main    | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8500 | 0.3607 | always retrieve                               |    0.3713 | -1.0667 | -1.7333 | -0.4333 |
| main    | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6750 | 0.3633 | matched random (per-dataset rates)            |    0.3507 |  1.2647 |  0.6972 |  1.8317 |
| main    | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6750 | 0.3633 | matched random (overall rate)                 |    0.3221 |  4.1183 |  3.3416 |  4.8759 |
| main    | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6750 | 0.3633 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.2000 | -0.8667 |  0.4667 |
| main    | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6750 | 0.3633 | dataset-ID gate (necessity), natural rate     |    0.3473 |  1.6000 |  0.6333 |  2.5667 |
| main    | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6750 | 0.3633 | best dataset-ID gate at the same overall rate |    0.3657 | -0.2333 | -0.8983 |  0.4283 |
| main    | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6750 | 0.3633 | always retrieve                               |    0.3713 | -0.8000 | -1.6667 |  0.0333 |
| main    | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5490 | 0.3490 | matched random (per-dataset rates)            |    0.3093 |  3.9717 |  3.1147 |  4.8262 |
| main    | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5490 | 0.3490 | matched random (overall rate)                 |    0.3031 |  4.5918 |  3.7114 |  5.4449 |
| main    | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5490 | 0.3490 | dataset-ID gate (gain), natural rate          |    0.3653 | -1.6333 | -2.7667 | -0.5333 |
| main    | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5490 | 0.3490 | dataset-ID gate (necessity), natural rate     |    0.3473 |  0.1667 | -0.9000 |  1.2333 |
| main    | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5490 | 0.3490 | best dataset-ID gate at the same overall rate |    0.3522 | -0.3155 | -1.4590 |  0.8084 |
| main    | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5490 | 0.3490 | always retrieve                               |    0.3713 | -2.2333 | -3.2342 | -1.2333 |
| main    | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6650 | 0.3690 | matched random (per-dataset rates)            |    0.3362 |  3.2796 |  2.5337 |  3.9842 |
| main    | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6650 | 0.3690 | matched random (overall rate)                 |    0.3206 |  4.8363 |  4.0583 |  5.5805 |
| main    | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6650 | 0.3690 | dataset-ID gate (gain), natural rate          |    0.3653 |  0.3667 | -0.5333 |  1.3000 |
| main    | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6650 | 0.3690 | dataset-ID gate (necessity), natural rate     |    0.3473 |  2.1667 |  1.2000 |  3.1000 |
| main    | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6650 | 0.3690 | best dataset-ID gate at the same overall rate |    0.3651 |  0.3853 | -0.5147 |  1.3203 |
| main    | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6650 | 0.3690 | always retrieve                               |    0.3713 | -0.2333 | -1.0667 |  0.5667 |
| main    | Qwen2.5-7B-Instruct   | NQC                        |  0.5937 | 0.3593 | matched random (per-dataset rates)            |    0.3255 |  3.3874 |  2.5937 |  4.1500 |
| main    | Qwen2.5-7B-Instruct   | NQC                        |  0.5937 | 0.3593 | matched random (overall rate)                 |    0.3098 |  4.9492 |  4.1178 |  5.7421 |
| main    | Qwen2.5-7B-Instruct   | NQC                        |  0.5937 | 0.3593 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.6000 | -1.5667 |  0.3667 |
| main    | Qwen2.5-7B-Instruct   | NQC                        |  0.5937 | 0.3593 | dataset-ID gate (necessity), natural rate     |    0.3473 |  1.2000 |  0.2333 |  2.1333 |
| main    | Qwen2.5-7B-Instruct   | NQC                        |  0.5937 | 0.3593 | best dataset-ID gate at the same overall rate |    0.3572 |  0.2176 | -0.7348 |  1.1781 |
| main    | Qwen2.5-7B-Instruct   | NQC                        |  0.5937 | 0.3593 | always retrieve                               |    0.3713 | -1.2000 | -2.1333 | -0.3333 |
| main    | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7167 | 0.3630 | matched random (per-dataset rates)            |    0.3418 |  2.1165 |  1.4269 |  2.7999 |
| main    | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7167 | 0.3630 | matched random (overall rate)                 |    0.3285 |  3.4544 |  2.7166 |  4.1651 |
| main    | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7167 | 0.3630 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.2333 | -1.0667 |  0.6667 |
| main    | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7167 | 0.3630 | dataset-ID gate (necessity), natural rate     |    0.3473 |  1.5667 |  0.5667 |  2.5667 |
| main    | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7167 | 0.3630 | best dataset-ID gate at the same overall rate |    0.3673 | -0.4333 | -1.2667 |  0.4333 |
| main    | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7167 | 0.3630 | always retrieve                               |    0.3713 | -0.8333 | -1.6000 | -0.0667 |
| main    | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.6913 | 0.3513 | matched random (per-dataset rates)            |    0.3388 |  1.2528 |  0.5052 |  1.9775 |
| main    | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.6913 | 0.3513 | matched random (overall rate)                 |    0.3246 |  2.6712 |  1.8748 |  3.4330 |
| main    | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.6913 | 0.3513 | dataset-ID gate (gain), natural rate          |    0.3653 | -1.4000 | -2.3333 | -0.5000 |
| main    | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.6913 | 0.3513 | dataset-ID gate (necessity), natural rate     |    0.3473 |  0.4000 | -0.6000 |  1.3667 |
| main    | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.6913 | 0.3513 | best dataset-ID gate at the same overall rate |    0.3663 | -1.4987 | -2.4222 | -0.6035 |
| main    | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.6913 | 0.3513 | always retrieve                               |    0.3713 | -2.0000 | -2.9000 | -1.1000 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.5443 | 0.3660 | matched random (per-dataset rates)            |    0.3232 |  4.2753 |  3.4992 |  5.0130 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.5443 | 0.3660 | matched random (overall rate)                 |    0.3024 |  6.3624 |  5.5153 |  7.1844 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.5443 | 0.3660 | dataset-ID gate (gain), natural rate          |    0.3653 |  0.0667 | -0.8333 |  0.9000 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.5443 | 0.3660 | dataset-ID gate (necessity), natural rate     |    0.3473 |  1.8667 |  0.8000 |  2.9000 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.5443 | 0.3660 | best dataset-ID gate at the same overall rate |    0.3516 |  1.4368 |  0.6299 |  2.2925 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.5443 | 0.3660 | always retrieve                               |    0.3713 | -0.5333 | -1.6000 |  0.4342 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6157 | 0.3523 | matched random (per-dataset rates)            |    0.3313 |  2.1004 |  1.3801 |  2.8101 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6157 | 0.3523 | matched random (overall rate)                 |    0.3132 |  3.9162 |  3.1008 |  4.7062 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6157 | 0.3523 | dataset-ID gate (gain), natural rate          |    0.3653 | -1.3000 | -2.1667 | -0.4333 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6157 | 0.3523 | dataset-ID gate (necessity), natural rate     |    0.3473 |  0.5000 | -0.4667 |  1.5000 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6157 | 0.3523 | best dataset-ID gate at the same overall rate |    0.3596 | -0.7288 | -1.5364 |  0.0869 |
| main    | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6157 | 0.3523 | always retrieve                               |    0.3713 | -1.9000 | -2.8342 | -0.9333 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.5150 | 0.3570 | matched random (per-dataset rates)            |    0.3150 |  4.2039 |  3.3806 |  4.9967 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.5150 | 0.3570 | matched random (overall rate)                 |    0.2979 |  5.9063 |  5.0142 |  6.8084 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.5150 | 0.3570 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.8333 | -1.7667 |  0.0667 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.5150 | 0.3570 | dataset-ID gate (necessity), natural rate     |    0.3473 |  0.9667 | -0.1342 |  2.0667 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.5150 | 0.3570 | best dataset-ID gate at the same overall rate |    0.3483 |  0.8653 | -0.0594 |  1.8627 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.5150 | 0.3570 | always retrieve                               |    0.3713 | -1.4333 | -2.4667 | -0.3667 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.5960 | 0.3563 | matched random (per-dataset rates)            |    0.3236 |  3.2691 |  2.4809 |  4.0383 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.5960 | 0.3563 | matched random (overall rate)                 |    0.3102 |  4.6139 |  3.7660 |  5.4490 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.5960 | 0.3563 | dataset-ID gate (gain), natural rate          |    0.3653 | -0.9000 | -1.8333 |  0.0667 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.5960 | 0.3563 | dataset-ID gate (necessity), natural rate     |    0.3473 |  0.9000 | -0.0333 |  1.9000 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.5960 | 0.3563 | best dataset-ID gate at the same overall rate |    0.3574 | -0.1085 | -0.9612 |  0.7673 |
| main    | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.5960 | 0.3563 | always retrieve                               |    0.3713 | -1.5000 | -2.4667 | -0.5000 |
| main    | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5477 | 0.3910 | matched random (per-dataset rates)            |    0.3231 |  6.7883 |  6.0772 |  7.4930 |
| main    | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5477 | 0.3910 | matched random (overall rate)                 |    0.3029 |  8.8120 |  8.0603 |  9.5636 |
| main    | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5477 | 0.3910 | dataset-ID gate (gain), natural rate          |    0.3653 |  2.5667 |  1.8000 |  3.3667 |
| main    | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5477 | 0.3910 | dataset-ID gate (necessity), natural rate     |    0.3473 |  4.3667 |  3.4667 |  5.2675 |
| main    | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5477 | 0.3910 | best dataset-ID gate at the same overall rate |    0.3520 |  3.8995 |  3.0564 |  4.7472 |
| main    | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5477 | 0.3910 | always retrieve                               |    0.3713 |  1.9667 |  1.3000 |  2.6000 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 score                |  0.7317 | 0.4023 | matched random (per-dataset rates)            |    0.3834 |  1.8961 |  1.3064 |  2.4997 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 score                |  0.7317 | 0.4023 | matched random (overall rate)                 |    0.3591 |  4.3259 |  3.5690 |  5.0536 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 score                |  0.7317 | 0.4023 | dataset-ID gate (gain), natural rate          |    0.3970 |  0.5333 | -0.1667 |  1.2667 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 score                |  0.7317 | 0.4023 | dataset-ID gate (necessity), natural rate     |    0.3703 |  3.2000 |  2.2000 |  4.1667 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 score                |  0.7317 | 0.4023 | best dataset-ID gate at the same overall rate |    0.3999 |  0.2473 | -0.3781 |  0.8921 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 score                |  0.7317 | 0.4023 | always retrieve                               |    0.4043 | -0.2000 | -1.0333 |  0.6000 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8540 | 0.3877 | matched random (per-dataset rates)            |    0.3807 |  0.6991 |  0.0878 |  1.3475 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8540 | 0.3877 | matched random (overall rate)                 |    0.3797 |  0.7959 |  0.1802 |  1.4488 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8540 | 0.3877 | dataset-ID gate (gain), natural rate          |    0.3970 | -0.9333 | -1.9333 |  0.1333 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8540 | 0.3877 | dataset-ID gate (necessity), natural rate     |    0.3703 |  1.7333 |  0.6658 |  2.9000 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8540 | 0.3877 | best dataset-ID gate at the same overall rate |    0.4043 | -1.6667 | -2.5333 | -0.7870 |
| fresh   | Qwen2.5-7B-Instruct   | top-1 minus top-2 margin   |  0.8540 | 0.3877 | always retrieve                               |    0.4043 | -1.6667 | -2.3333 | -0.9992 |
| fresh   | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6830 | 0.3890 | matched random (per-dataset rates)            |    0.3792 |  0.9831 |  0.3345 |  1.6258 |
| fresh   | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6830 | 0.3890 | matched random (overall rate)                 |    0.3509 |  3.8134 |  2.9857 |  4.6655 |
| fresh   | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6830 | 0.3890 | dataset-ID gate (gain), natural rate          |    0.3970 | -0.8000 | -1.5667 |  0.0000 |
| fresh   | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6830 | 0.3890 | dataset-ID gate (necessity), natural rate     |    0.3703 |  1.8667 |  0.8000 |  2.9008 |
| fresh   | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6830 | 0.3890 | best dataset-ID gate at the same overall rate |    0.3977 | -0.8719 | -1.6334 | -0.0921 |
| fresh   | Qwen2.5-7B-Instruct   | mean of top-10             |  0.6830 | 0.3890 | always retrieve                               |    0.4043 | -1.5333 | -2.4667 | -0.6333 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5227 | 0.3720 | matched random (per-dataset rates)            |    0.3289 |  4.3087 |  3.3837 |  5.2299 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5227 | 0.3720 | matched random (overall rate)                 |    0.3238 |  4.8177 |  3.8566 |  5.7449 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5227 | 0.3720 | dataset-ID gate (gain), natural rate          |    0.3970 | -2.5000 | -3.6333 | -1.3000 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5227 | 0.3720 | dataset-ID gate (necessity), natural rate     |    0.3703 |  0.1667 | -1.0667 |  1.3667 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5227 | 0.3720 | best dataset-ID gate at the same overall rate |    0.3719 |  0.0056 | -1.2068 |  1.1878 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-10               |  0.5227 | 0.3720 | always retrieve                               |    0.4043 | -3.2333 | -4.3342 | -2.1000 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6770 | 0.3910 | matched random (per-dataset rates)            |    0.3657 |  2.5255 |  1.7751 |  3.2434 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6770 | 0.3910 | matched random (overall rate)                 |    0.3499 |  4.1146 |  3.3121 |  4.8745 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6770 | 0.3910 | dataset-ID gate (gain), natural rate          |    0.3970 | -0.6000 | -1.5333 |  0.3667 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6770 | 0.3910 | dataset-ID gate (necessity), natural rate     |    0.3703 |  2.0667 |  0.9992 |  3.1342 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6770 | 0.3910 | best dataset-ID gate at the same overall rate |    0.3975 | -0.6455 | -1.5459 |  0.3006 |
| fresh   | Qwen2.5-7B-Instruct   | SD of top-100              |  0.6770 | 0.3910 | always retrieve                               |    0.4043 | -1.3333 | -2.2000 | -0.5000 |
| fresh   | Qwen2.5-7B-Instruct   | NQC                        |  0.6167 | 0.3823 | matched random (per-dataset rates)            |    0.3551 |  2.7235 |  1.8929 |  3.5034 |
| fresh   | Qwen2.5-7B-Instruct   | NQC                        |  0.6167 | 0.3823 | matched random (overall rate)                 |    0.3397 |  4.2656 |  3.3905 |  5.0812 |
| fresh   | Qwen2.5-7B-Instruct   | NQC                        |  0.6167 | 0.3823 | dataset-ID gate (gain), natural rate          |    0.3970 | -1.4667 | -2.4333 | -0.4333 |
| fresh   | Qwen2.5-7B-Instruct   | NQC                        |  0.6167 | 0.3823 | dataset-ID gate (necessity), natural rate     |    0.3703 |  1.2000 |  0.0667 |  2.2667 |
| fresh   | Qwen2.5-7B-Instruct   | NQC                        |  0.6167 | 0.3823 | best dataset-ID gate at the same overall rate |    0.3883 | -0.5967 | -1.5802 |  0.4535 |
| fresh   | Qwen2.5-7B-Instruct   | NQC                        |  0.6167 | 0.3823 | always retrieve                               |    0.4043 | -2.2000 | -3.1667 | -1.2333 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7077 | 0.3863 | matched random (per-dataset rates)            |    0.3704 |  1.5975 |  0.8490 |  2.3692 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7077 | 0.3863 | matched random (overall rate)                 |    0.3550 |  3.1307 |  2.3423 |  3.9339 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7077 | 0.3863 | dataset-ID gate (gain), natural rate          |    0.3970 | -1.0667 | -2.0000 | -0.0667 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7077 | 0.3863 | dataset-ID gate (necessity), natural rate     |    0.3703 |  1.6000 |  0.5333 |  2.6667 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7077 | 0.3863 | best dataset-ID gate at the same overall rate |    0.3988 | -1.2471 | -2.1399 | -0.2809 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-5                  |  0.7077 | 0.3863 | always retrieve                               |    0.4043 | -1.8000 | -2.6675 | -0.9000 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.7087 | 0.3830 | matched random (per-dataset rates)            |    0.3707 |  1.2280 |  0.4797 |  2.0020 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.7087 | 0.3830 | matched random (overall rate)                 |    0.3552 |  2.7805 |  1.9752 |  3.5821 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.7087 | 0.3830 | dataset-ID gate (gain), natural rate          |    0.3970 | -1.4000 | -2.4000 | -0.3667 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.7087 | 0.3830 | dataset-ID gate (necessity), natural rate     |    0.3703 |  1.2667 |  0.2658 |  2.3000 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.7087 | 0.3830 | best dataset-ID gate at the same overall rate |    0.3988 | -1.5848 | -2.5250 | -0.6187 |
| fresh   | Qwen2.5-7B-Instruct   | WIG top-10                 |  0.7087 | 0.3830 | always retrieve                               |    0.4043 | -2.1333 | -3.0333 | -1.2333 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.6023 | 0.4020 | matched random (per-dataset rates)            |    0.3599 |  4.2079 |  3.4537 |  4.9690 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.6023 | 0.4020 | matched random (overall rate)                 |    0.3373 |  6.4740 |  5.6392 |  7.3264 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.6023 | 0.4020 | dataset-ID gate (gain), natural rate          |    0.3970 |  0.5000 | -0.3333 |  1.3667 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.6023 | 0.4020 | dataset-ID gate (necessity), natural rate     |    0.3703 |  3.1667 |  2.1000 |  4.1667 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.6023 | 0.4020 | best dataset-ID gate at the same overall rate |    0.3858 |  1.6194 |  0.8468 |  2.4481 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D + QPP   |  0.6023 | 0.4020 | always retrieve                               |    0.4043 | -0.2333 | -1.2333 |  0.8000 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6097 | 0.3940 | matched random (per-dataset rates)            |    0.3585 |  3.5461 |  2.7956 |  4.3187 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6097 | 0.3940 | matched random (overall rate)                 |    0.3385 |  5.5503 |  4.6769 |  6.4164 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6097 | 0.3940 | dataset-ID gate (gain), natural rate          |    0.3970 | -0.3000 | -1.1333 |  0.6000 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6097 | 0.3940 | dataset-ID gate (necessity), natural rate     |    0.3703 |  2.3667 |  1.3000 |  3.4000 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6097 | 0.3940 | best dataset-ID gate at the same overall rate |    0.3871 |  0.6918 | -0.1003 |  1.5331 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain LR, D only    |  0.6097 | 0.3940 | always retrieve                               |    0.4043 | -1.0333 | -2.0342 |  0.0000 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.4423 | 0.3833 | matched random (per-dataset rates)            |    0.3293 |  5.4023 |  4.5580 |  6.2495 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.4423 | 0.3833 | matched random (overall rate)                 |    0.3103 |  7.3060 |  6.3757 |  8.2415 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.4423 | 0.3833 | dataset-ID gate (gain), natural rate          |    0.3970 | -1.3667 | -2.3333 | -0.3992 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.4423 | 0.3833 | dataset-ID gate (necessity), natural rate     |    0.3703 |  1.3000 |  0.2000 |  2.4008 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.4423 | 0.3833 | best dataset-ID gate at the same overall rate |    0.3562 |  2.7097 |  1.7380 |  3.6651 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D + QPP  |  0.4423 | 0.3833 | always retrieve                               |    0.4043 | -2.1000 | -3.2667 | -0.9667 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.3783 | 0.3543 | matched random (per-dataset rates)            |    0.3189 |  3.5396 |  2.6311 |  4.4147 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.3783 | 0.3543 | matched random (overall rate)                 |    0.2995 |  5.4854 |  4.5294 |  6.4495 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.3783 | 0.3543 | dataset-ID gate (gain), natural rate          |    0.3970 | -4.2667 | -5.3667 | -3.1667 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.3783 | 0.3543 | dataset-ID gate (necessity), natural rate     |    0.3703 | -1.6000 | -2.7675 | -0.4333 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.3783 | 0.3543 | best dataset-ID gate at the same overall rate |    0.3432 |  1.1153 |  0.1180 |  2.1614 |
| fresh   | Qwen2.5-7B-Instruct   | Learned gain HGB, D only   |  0.3783 | 0.3543 | always retrieve                               |    0.4043 | -5.0000 | -6.3333 | -3.6000 |
| fresh   | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5833 | 0.4237 | matched random (per-dataset rates)            |    0.3538 |  6.9891 |  6.2612 |  7.7152 |
| fresh   | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5833 | 0.4237 | matched random (overall rate)                 |    0.3341 |  8.9611 |  8.1666 |  9.7056 |
| fresh   | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5833 | 0.4237 | dataset-ID gate (gain), natural rate          |    0.3970 |  2.6667 |  1.8000 |  3.5667 |
| fresh   | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5833 | 0.4237 | dataset-ID gate (necessity), natural rate     |    0.3703 |  5.3333 |  4.3333 |  6.3342 |
| fresh   | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5833 | 0.4237 | best dataset-ID gate at the same overall rate |    0.3825 |  4.1167 |  3.2329 |  5.0167 |
| fresh   | Qwen2.5-7B-Instruct   | Upper bound: gold in top 5 |  0.5833 | 0.4237 | always retrieve                               |    0.4043 |  1.9333 |  1.2333 |  2.6000 |
| main    | Llama-3.1-8B-Instruct | top-1 score                |  0.5767 | 0.3840 | matched random (per-dataset rates)            |    0.3629 |  2.1086 |  1.3795 |  2.8289 |
| main    | Llama-3.1-8B-Instruct | top-1 score                |  0.5767 | 0.3840 | matched random (overall rate)                 |    0.3476 |  3.6358 |  2.8024 |  4.4451 |
| main    | Llama-3.1-8B-Instruct | top-1 score                |  0.5767 | 0.3840 | dataset-ID gate (gain), natural rate          |    0.3610 |  2.3000 |  1.3658 |  3.3333 |
| main    | Llama-3.1-8B-Instruct | top-1 score                |  0.5767 | 0.3840 | dataset-ID gate (necessity), natural rate     |    0.3563 |  2.7667 |  1.5667 |  4.0000 |
| main    | Llama-3.1-8B-Instruct | top-1 score                |  0.5767 | 0.3840 | best dataset-ID gate at the same overall rate |    0.3794 |  0.4553 | -0.4167 |  1.2970 |
| main    | Llama-3.1-8B-Instruct | top-1 score                |  0.5767 | 0.3840 | always retrieve                               |    0.3880 | -0.4000 | -1.5008 |  0.6333 |
| main    | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.5083 | 0.3453 | matched random (per-dataset rates)            |    0.3422 |  0.3167 | -0.6260 |  1.2023 |
| main    | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.5083 | 0.3453 | matched random (overall rate)                 |    0.3411 |  0.4206 | -0.5236 |  1.2989 |
| main    | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.5083 | 0.3453 | dataset-ID gate (gain), natural rate          |    0.3610 | -1.5667 | -2.8333 | -0.3000 |
| main    | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.5083 | 0.3453 | dataset-ID gate (necessity), natural rate     |    0.3563 | -1.1000 | -2.4333 |  0.1333 |
| main    | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.5083 | 0.3453 | best dataset-ID gate at the same overall rate |    0.3755 | -3.0150 | -4.2734 | -1.8232 |
| main    | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.5083 | 0.3453 | always retrieve                               |    0.3880 | -4.2667 | -5.5000 | -3.0667 |
| main    | Llama-3.1-8B-Instruct | mean of top-10             |  0.5500 | 0.3770 | matched random (per-dataset rates)            |    0.3612 |  1.5814 |  0.8202 |  2.3069 |
| main    | Llama-3.1-8B-Instruct | mean of top-10             |  0.5500 | 0.3770 | matched random (overall rate)                 |    0.3451 |  3.1900 |  2.3083 |  4.0450 |
| main    | Llama-3.1-8B-Instruct | mean of top-10             |  0.5500 | 0.3770 | dataset-ID gate (gain), natural rate          |    0.3610 |  1.6000 |  0.6000 |  2.6333 |
| main    | Llama-3.1-8B-Instruct | mean of top-10             |  0.5500 | 0.3770 | dataset-ID gate (necessity), natural rate     |    0.3563 |  2.0667 |  0.8000 |  3.3000 |
| main    | Llama-3.1-8B-Instruct | mean of top-10             |  0.5500 | 0.3770 | best dataset-ID gate at the same overall rate |    0.3779 | -0.0900 | -1.0468 |  0.8202 |
| main    | Llama-3.1-8B-Instruct | mean of top-10             |  0.5500 | 0.3770 | always retrieve                               |    0.3880 | -1.1000 | -2.2667 | -0.0333 |
| main    | Llama-3.1-8B-Instruct | SD of top-10               |  0.4693 | 0.3630 | matched random (per-dataset rates)            |    0.3416 |  2.1410 |  1.2663 |  2.9828 |
| main    | Llama-3.1-8B-Instruct | SD of top-10               |  0.4693 | 0.3630 | matched random (overall rate)                 |    0.3374 |  2.5590 |  1.6992 |  3.4584 |
| main    | Llama-3.1-8B-Instruct | SD of top-10               |  0.4693 | 0.3630 | dataset-ID gate (gain), natural rate          |    0.3610 |  0.2000 | -0.9333 |  1.3333 |
| main    | Llama-3.1-8B-Instruct | SD of top-10               |  0.4693 | 0.3630 | dataset-ID gate (necessity), natural rate     |    0.3563 |  0.6667 | -0.5333 |  1.8333 |
| main    | Llama-3.1-8B-Instruct | SD of top-10               |  0.4693 | 0.3630 | best dataset-ID gate at the same overall rate |    0.3724 | -0.9424 | -2.0198 |  0.1488 |
| main    | Llama-3.1-8B-Instruct | SD of top-10               |  0.4693 | 0.3630 | always retrieve                               |    0.3880 | -2.5000 | -3.7333 | -1.3333 |
| main    | Llama-3.1-8B-Instruct | SD of top-100              |  0.5763 | 0.3803 | matched random (per-dataset rates)            |    0.3590 |  2.1359 |  1.3384 |  2.9415 |
| main    | Llama-3.1-8B-Instruct | SD of top-100              |  0.5763 | 0.3803 | matched random (overall rate)                 |    0.3476 |  3.2723 |  2.4322 |  4.1165 |
| main    | Llama-3.1-8B-Instruct | SD of top-100              |  0.5763 | 0.3803 | dataset-ID gate (gain), natural rate          |    0.3610 |  1.9333 |  0.8667 |  3.0333 |
| main    | Llama-3.1-8B-Instruct | SD of top-100              |  0.5763 | 0.3803 | dataset-ID gate (necessity), natural rate     |    0.3563 |  2.4000 |  1.3325 |  3.5000 |
| main    | Llama-3.1-8B-Instruct | SD of top-100              |  0.5763 | 0.3803 | best dataset-ID gate at the same overall rate |    0.3794 |  0.0906 | -0.9000 |  1.0645 |
| main    | Llama-3.1-8B-Instruct | SD of top-100              |  0.5763 | 0.3803 | always retrieve                               |    0.3880 | -0.7667 | -1.8333 |  0.2333 |
| main    | Llama-3.1-8B-Instruct | NQC                        |  0.5507 | 0.3770 | matched random (per-dataset rates)            |    0.3559 |  2.1053 |  1.3027 |  2.9403 |
| main    | Llama-3.1-8B-Instruct | NQC                        |  0.5507 | 0.3770 | matched random (overall rate)                 |    0.3452 |  3.1836 |  2.3372 |  4.0653 |
| main    | Llama-3.1-8B-Instruct | NQC                        |  0.5507 | 0.3770 | dataset-ID gate (gain), natural rate          |    0.3610 |  1.6000 |  0.5000 |  2.6667 |
| main    | Llama-3.1-8B-Instruct | NQC                        |  0.5507 | 0.3770 | dataset-ID gate (necessity), natural rate     |    0.3563 |  2.0667 |  0.9667 |  3.1667 |
| main    | Llama-3.1-8B-Instruct | NQC                        |  0.5507 | 0.3770 | best dataset-ID gate at the same overall rate |    0.3779 | -0.0939 | -1.1053 |  0.9280 |
| main    | Llama-3.1-8B-Instruct | NQC                        |  0.5507 | 0.3770 | always retrieve                               |    0.3880 | -1.1000 | -2.2000 | -0.0658 |
| main    | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5247 | 0.3703 | matched random (per-dataset rates)            |    0.3552 |  1.5099 |  0.6961 |  2.3270 |
| main    | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5247 | 0.3703 | matched random (overall rate)                 |    0.3427 |  2.7648 |  1.8669 |  3.6160 |
| main    | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5247 | 0.3703 | dataset-ID gate (gain), natural rate          |    0.3610 |  0.9333 | -0.1342 |  2.0000 |
| main    | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5247 | 0.3703 | dataset-ID gate (necessity), natural rate     |    0.3563 |  1.4000 |  0.2000 |  2.6000 |
| main    | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5247 | 0.3703 | best dataset-ID gate at the same overall rate |    0.3764 | -0.6097 | -1.6197 |  0.3546 |
| main    | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5247 | 0.3703 | always retrieve                               |    0.3880 | -1.7667 | -2.9667 | -0.6333 |
| main    | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5157 | 0.3617 | matched random (per-dataset rates)            |    0.3539 |  0.7807 | -0.0036 |  1.5687 |
| main    | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5157 | 0.3617 | matched random (overall rate)                 |    0.3418 |  1.9840 |  1.0747 |  2.8376 |
| main    | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5157 | 0.3617 | dataset-ID gate (gain), natural rate          |    0.3610 |  0.0667 | -1.0000 |  1.1000 |
| main    | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5157 | 0.3617 | dataset-ID gate (necessity), natural rate     |    0.3563 |  0.5333 | -0.7000 |  1.7342 |
| main    | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5157 | 0.3617 | best dataset-ID gate at the same overall rate |    0.3759 | -1.4242 | -2.4650 | -0.4345 |
| main    | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5157 | 0.3617 | always retrieve                               |    0.3880 | -2.6333 | -3.8667 | -1.4333 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3893 | 0.3800 | matched random (per-dataset rates)            |    0.3432 |  3.6827 |  2.9128 |  4.5056 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3893 | 0.3800 | matched random (overall rate)                 |    0.3298 |  5.0217 |  4.1544 |  5.8847 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3893 | 0.3800 | dataset-ID gate (gain), natural rate          |    0.3610 |  1.9000 |  1.0000 |  2.9000 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3893 | 0.3800 | dataset-ID gate (necessity), natural rate     |    0.3563 |  2.3667 |  1.1333 |  3.5667 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3893 | 0.3800 | best dataset-ID gate at the same overall rate |    0.3657 |  1.4296 |  0.5309 |  2.4197 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3893 | 0.3800 | always retrieve                               |    0.3880 | -0.8000 | -2.1000 |  0.4333 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.4420 | 0.3757 | matched random (per-dataset rates)            |    0.3506 |  2.5087 |  1.7700 |  3.2819 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.4420 | 0.3757 | matched random (overall rate)                 |    0.3348 |  4.0863 |  3.2256 |  4.9669 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.4420 | 0.3757 | dataset-ID gate (gain), natural rate          |    0.3610 |  1.4667 |  0.6000 |  2.3667 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.4420 | 0.3757 | dataset-ID gate (necessity), natural rate     |    0.3563 |  1.9333 |  0.7667 |  3.1333 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.4420 | 0.3757 | best dataset-ID gate at the same overall rate |    0.3701 |  0.5539 | -0.2826 |  1.4149 |
| main    | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.4420 | 0.3757 | always retrieve                               |    0.3880 | -1.2333 | -2.5000 | -0.0658 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4557 | 0.3847 | matched random (per-dataset rates)            |    0.3473 |  3.7367 |  2.9090 |  4.6075 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4557 | 0.3847 | matched random (overall rate)                 |    0.3361 |  4.8560 |  3.9614 |  5.7495 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4557 | 0.3847 | dataset-ID gate (gain), natural rate          |    0.3610 |  2.3667 |  1.3667 |  3.4333 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4557 | 0.3847 | dataset-ID gate (necessity), natural rate     |    0.3563 |  2.8333 |  1.5658 |  4.1333 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4557 | 0.3847 | best dataset-ID gate at the same overall rate |    0.3713 |  1.3391 |  0.3255 |  2.3577 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4557 | 0.3847 | always retrieve                               |    0.3880 | -0.3333 | -1.4675 |  0.8342 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4733 | 0.3723 | matched random (per-dataset rates)            |    0.3490 |  2.3381 |  1.4653 |  3.1858 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4733 | 0.3723 | matched random (overall rate)                 |    0.3378 |  3.4542 |  2.5787 |  4.3389 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4733 | 0.3723 | dataset-ID gate (gain), natural rate          |    0.3610 |  1.1333 |  0.1333 |  2.1667 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4733 | 0.3723 | dataset-ID gate (necessity), natural rate     |    0.3563 |  1.6000 |  0.3667 |  2.8000 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4733 | 0.3723 | best dataset-ID gate at the same overall rate |    0.3728 | -0.0427 | -1.0828 |  1.0174 |
| main    | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4733 | 0.3723 | always retrieve                               |    0.3880 | -1.5667 | -2.8000 | -0.3992 |
| main    | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5477 | 0.4037 | matched random (per-dataset rates)            |    0.3561 |  4.7547 |  4.0085 |  5.5007 |
| main    | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5477 | 0.4037 | matched random (overall rate)                 |    0.3449 |  5.8789 |  5.0771 |  6.6749 |
| main    | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5477 | 0.4037 | dataset-ID gate (gain), natural rate          |    0.3610 |  4.2667 |  3.1667 |  5.3675 |
| main    | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5477 | 0.4037 | dataset-ID gate (necessity), natural rate     |    0.3563 |  4.7333 |  3.6325 |  5.8342 |
| main    | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5477 | 0.4037 | best dataset-ID gate at the same overall rate |    0.3778 |  2.5902 |  1.6852 |  3.4901 |
| main    | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5477 | 0.4037 | always retrieve                               |    0.3880 |  1.5667 |  0.7000 |  2.3667 |
| fresh   | Llama-3.1-8B-Instruct | top-1 score                |  0.5570 | 0.3913 | matched random (per-dataset rates)            |    0.3795 |  1.1836 |  0.4541 |  1.9515 |
| fresh   | Llama-3.1-8B-Instruct | top-1 score                |  0.5570 | 0.3913 | matched random (overall rate)                 |    0.3671 |  2.4189 |  1.5252 |  3.2801 |
| fresh   | Llama-3.1-8B-Instruct | top-1 score                |  0.5570 | 0.3913 | dataset-ID gate (gain), natural rate          |    0.3650 |  2.6333 |  1.6000 |  3.6333 |
| fresh   | Llama-3.1-8B-Instruct | top-1 score                |  0.5570 | 0.3913 | dataset-ID gate (necessity), natural rate     |    0.4087 | -1.7333 | -2.9667 | -0.4667 |
| fresh   | Llama-3.1-8B-Instruct | top-1 score                |  0.5570 | 0.3913 | best dataset-ID gate at the same overall rate |    0.4011 | -0.9788 | -1.9788 | -0.0129 |
| fresh   | Llama-3.1-8B-Instruct | top-1 score                |  0.5570 | 0.3913 | always retrieve                               |    0.4227 | -3.1333 | -4.3000 | -2.0000 |
| fresh   | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.2280 | 0.3427 | matched random (per-dataset rates)            |    0.3274 |  1.5263 |  0.6935 |  2.3469 |
| fresh   | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.2280 | 0.3427 | matched random (overall rate)                 |    0.3259 |  1.6757 |  0.8446 |  2.5004 |
| fresh   | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.2280 | 0.3427 | dataset-ID gate (gain), natural rate          |    0.3650 | -2.2333 | -3.4333 | -1.0333 |
| fresh   | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.2280 | 0.3427 | dataset-ID gate (necessity), natural rate     |    0.4087 | -6.6000 | -8.0333 | -5.1333 |
| fresh   | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.2280 | 0.3427 | best dataset-ID gate at the same overall rate |    0.3452 | -0.2531 | -1.3270 |  0.8118 |
| fresh   | Llama-3.1-8B-Instruct | top-1 minus top-2 margin   |  0.2280 | 0.3427 | always retrieve                               |    0.4227 | -8.0000 | -9.5675 | -6.4667 |
| fresh   | Llama-3.1-8B-Instruct | mean of top-10             |  0.5410 | 0.3823 | matched random (per-dataset rates)            |    0.3776 |  0.4732 | -0.2533 |  1.1974 |
| fresh   | Llama-3.1-8B-Instruct | mean of top-10             |  0.5410 | 0.3823 | matched random (overall rate)                 |    0.3651 |  1.7195 |  0.8155 |  2.6249 |
| fresh   | Llama-3.1-8B-Instruct | mean of top-10             |  0.5410 | 0.3823 | dataset-ID gate (gain), natural rate          |    0.3650 |  1.7333 |  0.7333 |  2.8000 |
| fresh   | Llama-3.1-8B-Instruct | mean of top-10             |  0.5410 | 0.3823 | dataset-ID gate (necessity), natural rate     |    0.4087 | -2.6333 | -3.9333 | -1.3000 |
| fresh   | Llama-3.1-8B-Instruct | mean of top-10             |  0.5410 | 0.3823 | best dataset-ID gate at the same overall rate |    0.3998 | -1.7444 | -2.7394 | -0.7098 |
| fresh   | Llama-3.1-8B-Instruct | mean of top-10             |  0.5410 | 0.3823 | always retrieve                               |    0.4227 | -4.0333 | -5.2000 | -2.8000 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-10               |  0.5227 | 0.3993 | matched random (per-dataset rates)            |    0.3669 |  3.2441 |  2.3578 |  4.1224 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-10               |  0.5227 | 0.3993 | matched random (overall rate)                 |    0.3628 |  3.6492 |  2.7703 |  4.5550 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-10               |  0.5227 | 0.3993 | dataset-ID gate (gain), natural rate          |    0.3650 |  3.4333 |  2.1667 |  4.7000 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-10               |  0.5227 | 0.3993 | dataset-ID gate (necessity), natural rate     |    0.4087 | -0.9333 | -2.0667 |  0.2333 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-10               |  0.5227 | 0.3993 | best dataset-ID gate at the same overall rate |    0.3982 |  0.1096 | -1.0422 |  1.2960 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-10               |  0.5227 | 0.3993 | always retrieve                               |    0.4227 | -2.3333 | -3.4333 | -1.1667 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-100              |  0.5657 | 0.3997 | matched random (per-dataset rates)            |    0.3788 |  2.0841 |  1.1834 |  2.9324 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-100              |  0.5657 | 0.3997 | matched random (overall rate)                 |    0.3682 |  3.1436 |  2.1884 |  4.0198 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-100              |  0.5657 | 0.3997 | dataset-ID gate (gain), natural rate          |    0.3650 |  3.4667 |  2.3333 |  4.5333 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-100              |  0.5657 | 0.3997 | dataset-ID gate (necessity), natural rate     |    0.4087 | -0.9000 | -1.9675 |  0.1667 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-100              |  0.5657 | 0.3997 | best dataset-ID gate at the same overall rate |    0.4018 | -0.2183 | -1.2860 |  0.7888 |
| fresh   | Llama-3.1-8B-Instruct | SD of top-100              |  0.5657 | 0.3997 | always retrieve                               |    0.4227 | -2.3000 | -3.4008 | -1.2333 |
| fresh   | Llama-3.1-8B-Instruct | NQC                        |  0.5383 | 0.3987 | matched random (per-dataset rates)            |    0.3750 |  2.3647 |  1.4673 |  3.2148 |
| fresh   | Llama-3.1-8B-Instruct | NQC                        |  0.5383 | 0.3987 | matched random (overall rate)                 |    0.3648 |  3.3862 |  2.4376 |  4.2785 |
| fresh   | Llama-3.1-8B-Instruct | NQC                        |  0.5383 | 0.3987 | dataset-ID gate (gain), natural rate          |    0.3650 |  3.3667 |  2.2000 |  4.4333 |
| fresh   | Llama-3.1-8B-Instruct | NQC                        |  0.5383 | 0.3987 | dataset-ID gate (necessity), natural rate     |    0.4087 | -1.0000 | -2.1008 |  0.1000 |
| fresh   | Llama-3.1-8B-Instruct | NQC                        |  0.5383 | 0.3987 | best dataset-ID gate at the same overall rate |    0.3996 | -0.0887 | -1.2068 |  0.9707 |
| fresh   | Llama-3.1-8B-Instruct | NQC                        |  0.5383 | 0.3987 | always retrieve                               |    0.4227 | -2.4000 | -3.5667 | -1.2667 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5130 | 0.3803 | matched random (per-dataset rates)            |    0.3728 |  0.7567 | -0.0945 |  1.6586 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5130 | 0.3803 | matched random (overall rate)                 |    0.3616 |  1.8704 |  0.9471 |  2.8289 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5130 | 0.3803 | dataset-ID gate (gain), natural rate          |    0.3650 |  1.5333 |  0.4333 |  2.6667 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5130 | 0.3803 | dataset-ID gate (necessity), natural rate     |    0.4087 | -2.8333 | -4.0333 | -1.6333 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5130 | 0.3803 | best dataset-ID gate at the same overall rate |    0.3974 | -1.7092 | -2.7707 | -0.5856 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-5                  |  0.5130 | 0.3803 | always retrieve                               |    0.4227 | -4.2333 | -5.4667 | -3.0000 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5680 | 0.3847 | matched random (per-dataset rates)            |    0.3794 |  0.5239 | -0.2958 |  1.4082 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5680 | 0.3847 | matched random (overall rate)                 |    0.3685 |  1.6144 |  0.6842 |  2.5071 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5680 | 0.3847 | dataset-ID gate (gain), natural rate          |    0.3650 |  1.9667 |  0.9000 |  3.1333 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5680 | 0.3847 | dataset-ID gate (necessity), natural rate     |    0.4087 | -2.4000 | -3.5667 | -1.2333 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5680 | 0.3847 | best dataset-ID gate at the same overall rate |    0.4020 | -1.7379 | -2.7814 | -0.6947 |
| fresh   | Llama-3.1-8B-Instruct | WIG top-10                 |  0.5680 | 0.3847 | always retrieve                               |    0.4227 | -3.8000 | -5.0008 | -2.6000 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3733 | 0.3870 | matched random (per-dataset rates)            |    0.3547 |  3.2329 |  2.3525 |  4.0502 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3733 | 0.3870 | matched random (overall rate)                 |    0.3441 |  4.2876 |  3.3283 |  5.1917 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3733 | 0.3870 | dataset-ID gate (gain), natural rate          |    0.3650 |  2.2000 |  1.2000 |  3.1675 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3733 | 0.3870 | dataset-ID gate (necessity), natural rate     |    0.4087 | -2.1667 | -3.4667 | -0.7667 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3733 | 0.3870 | best dataset-ID gate at the same overall rate |    0.3725 |  1.4480 |  0.5039 |  2.3867 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D + QPP   |  0.3733 | 0.3870 | always retrieve                               |    0.4227 | -3.5667 | -4.9000 | -2.1325 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.3530 | 0.3730 | matched random (per-dataset rates)            |    0.3537 |  1.9329 |  1.1127 |  2.7143 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.3530 | 0.3730 | matched random (overall rate)                 |    0.3416 |  3.1424 |  2.2285 |  3.9973 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.3530 | 0.3730 | dataset-ID gate (gain), natural rate          |    0.3650 |  0.8000 | -0.1000 |  1.7000 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.3530 | 0.3730 | dataset-ID gate (necessity), natural rate     |    0.4087 | -3.5667 | -4.9667 | -2.1667 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.3530 | 0.3730 | best dataset-ID gate at the same overall rate |    0.3687 |  0.4303 | -0.4562 |  1.3109 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain LR, D only    |  0.3530 | 0.3730 | always retrieve                               |    0.4227 | -4.9667 | -6.4667 | -3.5000 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4563 | 0.3953 | matched random (per-dataset rates)            |    0.3635 |  3.1836 |  2.3058 |  4.0343 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4563 | 0.3953 | matched random (overall rate)                 |    0.3545 |  4.0806 |  3.1520 |  4.9944 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4563 | 0.3953 | dataset-ID gate (gain), natural rate          |    0.3650 |  3.0333 |  2.0000 |  4.1000 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4563 | 0.3953 | dataset-ID gate (necessity), natural rate     |    0.4087 | -1.3333 | -2.5667 | -0.1000 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4563 | 0.3953 | best dataset-ID gate at the same overall rate |    0.3881 |  0.7209 | -0.3639 |  1.8090 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D + QPP  |  0.4563 | 0.3953 | always retrieve                               |    0.4227 | -2.7333 | -3.9333 | -1.5333 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4420 | 0.3853 | matched random (per-dataset rates)            |    0.3618 |  2.3506 |  1.4376 |  3.2430 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4420 | 0.3853 | matched random (overall rate)                 |    0.3527 |  3.2603 |  2.2835 |  4.1693 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4420 | 0.3853 | dataset-ID gate (gain), natural rate          |    0.3650 |  2.0333 |  0.9333 |  3.1000 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4420 | 0.3853 | dataset-ID gate (necessity), natural rate     |    0.4087 | -2.3333 | -3.6333 | -1.0333 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4420 | 0.3853 | best dataset-ID gate at the same overall rate |    0.3854 | -0.0096 | -1.0956 |  1.0616 |
| fresh   | Llama-3.1-8B-Instruct | Learned gain HGB, D only   |  0.4420 | 0.3853 | always retrieve                               |    0.4227 | -3.7333 | -5.0675 | -2.4333 |
| fresh   | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5833 | 0.4433 | matched random (per-dataset rates)            |    0.3809 |  6.2465 |  5.5055 |  7.0102 |
| fresh   | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5833 | 0.4433 | matched random (overall rate)                 |    0.3704 |  7.2889 |  6.5250 |  8.0558 |
| fresh   | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5833 | 0.4433 | dataset-ID gate (gain), natural rate          |    0.3650 |  7.8333 |  6.6667 |  9.0333 |
| fresh   | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5833 | 0.4433 | dataset-ID gate (necessity), natural rate     |    0.4087 |  3.4667 |  2.5667 |  4.3667 |
| fresh   | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5833 | 0.4433 | best dataset-ID gate at the same overall rate |    0.4033 |  4.0000 |  3.1167 |  4.9333 |
| fresh   | Llama-3.1-8B-Instruct | Upper bound: gold in top 5 |  0.5833 | 0.4433 | always retrieve                               |    0.4227 |  2.0667 |  1.2992 |  2.8333 |
