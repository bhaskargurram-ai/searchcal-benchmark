| feature                  | saved   | note                                                              |
|:-------------------------|:--------|:------------------------------------------------------------------|
| top-1 retrieval score    | False   | single-step records keep only passage IDs                         |
| top-1 minus top-2 margin | False   | needs scores                                                      |
| score dispersion / NQC   | False   | needs scores                                                      |
| top-5 passage IDs        | True    | main and fresh single_rag runs; used for the passage-ID-run proxy |
| PopQA popularity s_pop   | True    | all 500 main and 500 fresh PopQA questions; no other dataset      |
