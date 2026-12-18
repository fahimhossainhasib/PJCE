# Validation-selected FH-DES results

Parameters selected using internal validation only; metrics are percentages averaged across three expert seeds.

| Dataset | Representation | Variant | theta | mu | Internal val F1 | Official dev F1 | Test F1 |
|---|---|---|---:|---:|---:|---:|---:|
| sentnob | tfidf | FH-DES-M | 0.5 | 0.8 | 67.2835 | 72.7071 | 71.9314 |
| sentnob | tfidf | FH-DES-C | 1.0 | 0.8 | 67.2325 | 72.6211 | 72.2376 |
| sentnob | meanpool | FH-DES-M | 1.0 | 0.8 | 67.6114 | 72.7078 | 72.1717 |
| sentnob | meanpool | FH-DES-C | 1.0 | 0.8 | 67.6635 | 72.9114 | 71.9264 |
| BSC | tfidf | FH-DES-M | 0.5 | 0.8 | 77.0131 | 82.4885 | 81.7836 |
| BSC | tfidf | FH-DES-C | 0.5 | 0.95 | 77.2942 | 82.5967 | 81.8507 |
| BSC | meanpool | FH-DES-M | 1.0 | 0.8 | 77.5971 | 82.5802 | 81.8651 |
| BSC | meanpool | FH-DES-C | 1.0 | 0.99 | 77.6505 | 82.4464 | 81.8038 |
