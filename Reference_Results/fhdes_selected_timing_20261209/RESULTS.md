# Internal-validation-selected FH-DES computational comparison

PJCE:12 logits, six12→250→250→4 networks, ordinary correctness averaging. All baseline banks use the common90% training allocation. FH-DES parameters selected on internal validation. META-DES/PJCE reference arms retained from original benchmark. One CPU thread; three sessions, ten warmup calls and100 timed calls per cell; batch sizes1,2,4,8,16,32,64,128. All three pools included.

Timings include ensemble processing from cached expert outputs to the final label. TF-IDF includes text vectorization; mean pooling begins with cached hidden vectors. Model loading, map construction, expert inference, hidden extraction and compilation are excluded.

To bound memory, methods run in three groups: META-DES/PJCE; FH-DES-M/PJCE; FH-DES-C/PJCE. Method order is randomized within each group. PJCE references are averaged across groups and representation arms within each seed before averaging seeds. This is a grouped benchmark, not a simultaneous all-method session.

## sentnob

Milliseconds per batch.

| Method | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PJCE | 0.806 | 0.914 | 1.120 | 1.294 | 1.595 | 2.177 | 3.324 | 5.625 |
| FH-DES-C: Mean pooling | 1.072 | 1.814 | 3.588 | 5.993 | 10.403 | 19.607 | 38.817 | 78.696 |
| FH-DES-C: TF-IDF | 1.289 | 2.709 | 6.957 | 11.290 | 20.632 | 35.818 | 60.903 | 116.225 |
| FH-DES-M: Mean pooling | 1.007 | 1.736 | 3.329 | 5.290 | 8.948 | 17.074 | 33.217 | 66.107 |
| FH-DES-M: TF-IDF | 1.369 | 3.173 | 7.875 | 12.286 | 23.086 | 41.377 | 70.740 | 138.125 |
| META-DES: Mean pooling | 105.939 | 127.011 | 128.603 | 134.932 | 148.689 | 177.197 | 231.970 | 340.215 |
| META-DES: TF-IDF | 4.868 | 5.469 | 6.884 | 8.898 | 12.398 | 19.135 | 29.007 | 52.450 |

## BSC

Milliseconds per batch.

| Method | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PJCE | 0.760 | 0.900 | 1.098 | 1.266 | 1.559 | 2.121 | 3.238 | 5.439 |
| FH-DES-C: Mean pooling | 0.855 | 1.669 | 3.264 | 5.284 | 9.926 | 19.333 | 36.912 | 74.800 |
| FH-DES-C: TF-IDF | 1.513 | 5.980 | 13.760 | 24.554 | 54.744 | 103.941 | 188.230 | 389.421 |
| FH-DES-M: Mean pooling | 0.723 | 1.353 | 2.548 | 3.882 | 6.958 | 13.427 | 25.536 | 49.778 |
| FH-DES-M: TF-IDF | 0.740 | 2.436 | 5.423 | 9.256 | 18.249 | 31.037 | 51.847 | 98.204 |
| META-DES: Mean pooling | 135.027 | 161.996 | 163.839 | 171.567 | 188.569 | 221.472 | 281.952 | 412.904 |
| META-DES: TF-IDF | 5.226 | 6.131 | 7.683 | 9.982 | 14.199 | 21.158 | 31.483 | 58.068 |

