| check                                                         | who                   |   value |
|:--------------------------------------------------------------|:----------------------|--------:|
| greedy closed-book answer identical to archived               | Qwen2.5-7B-Instruct   |  0.9523 |
| greedy closed-book correctness same as archived               | Qwen2.5-7B-Instruct   |  0.9967 |
| kappa: archived K/A/U vs new set A (cover)                    | Qwen2.5-7B-Instruct   |  0.8621 |
| kappa: new set A vs new set B (cover)                         | Qwen2.5-7B-Instruct   |  0.8770 |
| correlation of correct-sample counts: archived vs set A       | Qwen2.5-7B-Instruct   |  0.9716 |
| correlation of correct-sample counts: set A vs set B          | Qwen2.5-7B-Instruct   |  0.9749 |
| greedy closed-book answer identical to archived               | Llama-3.1-8B-Instruct |  0.9397 |
| greedy closed-book correctness same as archived               | Llama-3.1-8B-Instruct |  0.9930 |
| kappa: archived K/A/U vs new set A (cover)                    | Llama-3.1-8B-Instruct |  0.8013 |
| kappa: new set A vs new set B (cover)                         | Llama-3.1-8B-Instruct |  0.7983 |
| correlation of correct-sample counts: archived vs set A       | Llama-3.1-8B-Instruct |  0.9506 |
| correlation of correct-sample counts: set A vs set B          | Llama-3.1-8B-Instruct |  0.9484 |
| exact e5 top-5 overlap with the original IVF-PQ top 5 (main)  | retriever             |  0.7921 |
| exact e5 top-1 same as original (main)                        | retriever             |  0.8553 |
| exact e5 top-5 overlap with the original IVF-PQ top 5 (fresh) | retriever             |  0.7791 |
| exact e5 top-1 same as original (fresh)                       | retriever             |  0.8487 |
| agent E5 re-run: answer identical to released E1 row          | ReSearch              |  0.7167 |
| agent E5 re-run: number of calls identical to released E1 row | ReSearch              |  0.6550 |
| agent E5 re-run: answer identical to released E1 row          | R1-Searcher           |  0.7650 |
| agent E5 re-run: number of calls identical to released E1 row | R1-Searcher           |  0.7933 |
| agent E5 re-run: answer identical to released E1 row          | StepSearch            |  0.7117 |
| agent E5 re-run: number of calls identical to released E1 row | StepSearch            |  0.8800 |
