# Per-seed significance tests

78 two-sided paired normalized-text-group randomization tests,10,000 samples each;plus-one p-values. All14 per-seed macro-F1 values reproduced for each of6dataset/seedconditions. No training or prediction changes. Arrows require PJCE higher and unadjusted p<0.05. Tests exploratory and individual;no multiple-comparison correction. Cross-seed strongest-baseline CIs retained from verified5000group-paired bootstrap.

|Dataset|Seed|Baseline|PJCE minus baseline pp|p|Arrow|
|---|---:|---|---:|---:|---|
|sentnob|1|Neural stacking|+0.3783|0.37826||
|sentnob|1|CHADE|+2.8334|0.00100|↑|
|sentnob|1|E-CHADE|+0.7234|0.29527||
|sentnob|1|PA|+0.1080|0.80182||
|sentnob|1|PP|+4.7968|0.00010|↑|
|sentnob|1|Static macro-F1 weighting|+0.3313|0.23758||
|sentnob|1|Uniform soft fusion|+0.7027|0.01510|↑|
|sentnob|1|META-DES: TF-IDF|+0.8182|0.13139||
|sentnob|1|META-DES: Mean pooling|+0.7259|0.15418||
|sentnob|1|FH-DES-M: TF-IDF|+0.5473|0.14489||
|sentnob|1|FH-DES-M: Mean pooling|+0.4181|0.27657||
|sentnob|1|FH-DES-C: TF-IDF|+0.7444|0.05719||
|sentnob|1|FH-DES-C: Mean pooling|+0.9450|0.01700|↑|
|sentnob|42|Neural stacking|-0.4143|0.34947||
|sentnob|42|CHADE|+0.7398|0.37386||
|sentnob|42|E-CHADE|+0.0655|0.91841||
|sentnob|42|PA|+1.0244|0.02740|↑|
|sentnob|42|PP|+3.1799|0.00020|↑|
|sentnob|42|Static macro-F1 weighting|+0.4888|0.17718||
|sentnob|42|Uniform soft fusion|+0.2155|0.57684||
|sentnob|42|META-DES: TF-IDF|+0.5230|0.40216||
|sentnob|42|META-DES: Mean pooling|+1.0287|0.04940|↑|
|sentnob|42|FH-DES-M: TF-IDF|+1.5732|0.00150|↑|
|sentnob|42|FH-DES-M: Mean pooling|+1.1105|0.02060|↑|
|sentnob|42|FH-DES-C: TF-IDF|+0.8004|0.06239||
|sentnob|42|FH-DES-C: Mean pooling|+1.0835|0.01340|↑|
|sentnob|2026|Neural stacking|+0.1023|0.81452||
|sentnob|2026|CHADE|+1.0122|0.23148||
|sentnob|2026|E-CHADE|+1.1484|0.09759||
|sentnob|2026|PA|+0.4699|0.28227||
|sentnob|2026|PP|+2.7947|0.00050|↑|
|sentnob|2026|Static macro-F1 weighting|+0.0314|0.93551||
|sentnob|2026|Uniform soft fusion|+0.0314|0.93661||
|sentnob|2026|META-DES: TF-IDF|+1.2845|0.01160|↑|
|sentnob|2026|META-DES: Mean pooling|+0.4071|0.38406||
|sentnob|2026|FH-DES-M: TF-IDF|+0.6598|0.15518||
|sentnob|2026|FH-DES-M: Mean pooling|+0.5308|0.25037||
|sentnob|2026|FH-DES-C: TF-IDF|+0.3170|0.52155||
|sentnob|2026|FH-DES-C: Mean pooling|+0.7667|0.09629||
|BSC|1|Neural stacking|+0.2563|0.35086||
|BSC|1|CHADE|+0.9406|0.02880|↑|
|BSC|1|E-CHADE|+0.6682|0.03010|↑|
|BSC|1|PA|+0.6111|0.00640|↑|
|BSC|1|PP|+0.7319|0.00620|↑|
|BSC|1|Static macro-F1 weighting|+0.4664|0.00210|↑|
|BSC|1|Uniform soft fusion|+0.4949|0.00120|↑|
|BSC|1|META-DES: TF-IDF|+0.2723|0.34477||
|BSC|1|META-DES: Mean pooling|+0.6421|0.01160|↑|
|BSC|1|FH-DES-M: TF-IDF|+0.6658|0.00910|↑|
|BSC|1|FH-DES-M: Mean pooling|+0.6713|0.00460|↑|
|BSC|1|FH-DES-C: TF-IDF|+0.4157|0.09359||
|BSC|1|FH-DES-C: Mean pooling|+0.7099|0.00200|↑|
|BSC|42|Neural stacking|-0.0769|0.76302||
|BSC|42|CHADE|+1.6830|0.00020|↑|
|BSC|42|E-CHADE|+0.4794|0.14449||
|BSC|42|PA|+0.6934|0.00260|↑|
|BSC|42|PP|+0.6402|0.01760|↑|
|BSC|42|Static macro-F1 weighting|+0.0880|0.63744||
|BSC|42|Uniform soft fusion|+0.1058|0.58524||
|BSC|42|META-DES: TF-IDF|+0.0448|0.89611||
|BSC|42|META-DES: Mean pooling|+0.4023|0.19708||
|BSC|42|FH-DES-M: TF-IDF|+0.6216|0.01680|↑|
|BSC|42|FH-DES-M: Mean pooling|+0.3787|0.08289||
|BSC|42|FH-DES-C: TF-IDF|+0.4415|0.06659||
|BSC|42|FH-DES-C: Mean pooling|+0.5072|0.03190|↑|
|BSC|2026|Neural stacking|+0.2239|0.39076||
|BSC|2026|CHADE|+1.4834|0.00080|↑|
|BSC|2026|E-CHADE|+0.1021|0.76622||
|BSC|2026|PA|+0.3429|0.14759||
|BSC|2026|PP|+0.3400|0.20668||
|BSC|2026|Static macro-F1 weighting|+0.4397|0.00950|↑|
|BSC|2026|Uniform soft fusion|+0.4397|0.01050|↑|
|BSC|2026|META-DES: TF-IDF|+0.0323|0.90471||
|BSC|2026|META-DES: Mean pooling|+0.3738|0.14849||
|BSC|2026|FH-DES-M: TF-IDF|+0.1728|0.49865||
|BSC|2026|FH-DES-M: Mean pooling|+0.1658|0.47665||
|BSC|2026|FH-DES-C: TF-IDF|+0.4019|0.07399||
|BSC|2026|FH-DES-C: Mean pooling|+0.1827|0.41576||
