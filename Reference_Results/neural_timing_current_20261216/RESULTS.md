# Current neural models: matched timing comparison

Same original interpreter/core software versions, hardware, CPU-only single-thread execution, process resource limits and saved 128 disagreement queries. Ten warmup calls, 100 timed repetitions, three sessions per seed, six dataset/seed runs. Loading and all expert execution are excluded. Fresh PJCE is a simultaneous reference; original reference-method/PJCE results remain unchanged.

## Mean milliseconds per batch

| Dataset | Model | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sentnob | PJCE | 0.6671 | 0.7436 | 0.8913 | 1.0380 | 1.3611 | 1.9943 | 3.3096 | 5.9058 |
| sentnob | Neural stacking625 | 0.3150 | 0.3620 | 0.4450 | 0.5715 | 0.7972 | 1.2401 | 2.1994 | 4.0486 |
| sentnob | Global correctness625 | 0.3159 | 0.3630 | 0.4455 | 0.5795 | 0.8066 | 1.2528 | 2.2317 | 4.0942 |
| BSC | PJCE | 0.6847 | 0.7706 | 0.9139 | 1.0716 | 1.4101 | 2.0946 | 3.4981 | 6.2271 |
| BSC | Neural stacking625 | 0.3309 | 0.3836 | 0.4569 | 0.5967 | 0.8333 | 1.3270 | 2.3056 | 4.3534 |
| BSC | Global correctness625 | 0.3299 | 0.3829 | 0.4604 | 0.6003 | 0.8386 | 1.3360 | 2.3250 | 4.4033 |

## Variability

session_variability.csv reports SD, range and coefficient of variation across three session medians separately for each seed. means.csv separates SD across seed-level means from the mean within-seed session SD. These measures are not interchangeable. reference_methods_session_variability.csv independently reconstructs current FH-DES and retained META-DES arm-level session variability from all 172,800 raw recorded calls; all 112 published mean table values were reproduced.

## Scope

Python remains version 3.12.3 with GCC 13.3.0, but its recorded build timestamp changed from Nov 25 to Dec 15. Therefore the interpreter build is not byte-for-byte established as identical; release version, installed core package versions, OS and resource settings match.

All original queries, batches and computational boundaries match; different runs can still experience different transient system load. Neural models are measured together in a new arm, while old reference-method results remain their original grouped arms. Do not silently replace the old PJCE timing row with this new reference. No claim of identical background load across dates is made.
