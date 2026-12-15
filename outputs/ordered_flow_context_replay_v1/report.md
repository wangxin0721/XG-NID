# Frozen Ordered · Flow query and two-step context replay

Seed 42, epoch 191. Validation only. No training, deployment changes or test reads.
E0 native, E1 mean, E2 mismatched query. E3, E4off and E4 respectively apply the same D4 swap.
Matched donors preserve node count and D4 eligibility. The final Flow input always stays native.

|Arm|Macro-F1 %|Errors|Web→Recon|Recon→Web|Benign→Spoof|Spoof→Benign|
|---|---|---|---|---|---|---|
|E0|97.914033|210|13|25|41|43|
|E1|97.849206|215|14|25|41|44|
|E2|97.788231|219|20|23|41|44|
|E3|97.474781|240|35|28|42|43|
|E4|97.436247|243|37|26|42|44|
|E4off|97.482031|240|33|27|42|44|

## First arm relative to second

|Set|N|Pair|Fixed|Broken|Wrong to wrong|Net|Mean margin change|
|---|---|---|---|---|---|---|---|
|full|13446|E0-E1|7|2|0|+5|+0.0886463|
|full|13446|E0-E2|12|3|0|+9|+0.0213605|
|full|13446|E0-E3|32|2|0|+30|+0.0244037|
|full|13446|E2-E4|27|3|0|+24|+0.0260559|
|full|13446|E1-E4off|27|2|0|+25|+0.0249507|
|full|13446|E3-E4|10|7|0|+3|+0.0230127|
|full|13446|E3-E4off|5|5|0|+0|+0.0891934|
|common|5734|E0-E1|7|1|0|+6|+0.1746587|
|common|5734|E0-E2|12|3|0|+9|+0.0346293|
|common|5734|E0-E3|32|2|0|+30|+0.0572258|
|common|5734|E2-E4|27|3|0|+24|+0.0611001|
|common|5734|E1-E4off|27|2|0|+25|+0.0585085|
|common|5734|E3-E4|10|7|0|+3|+0.0385037|
|common|5734|E3-E4off|5|4|0|+1|+0.1759414|
|fallback|7712|E0-E1|0|1|0|-1|+0.0246947|
|fallback|7712|E0-E2|0|0|0|+0|+0.0114950|
|fallback|7712|E0-E3|0|0|0|+0|+0.0000000|
|fallback|7712|E2-E4|0|0|0|+0|+0.0000000|
|fallback|7712|E1-E4off|0|0|0|+0|+0.0000000|
|fallback|7712|E3-E4|0|0|0|+0|+0.0114950|
|fallback|7712|E3-E4off|0|1|0|-1|+0.0246947|
|active_B3|4705|E0-E1|7|1|0|+6|+0.2026960|
|active_B3|4705|E0-E2|12|3|0|+9|+0.0437405|
|active_B3|4705|E0-E3|32|2|0|+30|+0.0697412|
|active_B3|4705|E2-E4|27|3|0|+24|+0.0744629|
|active_B3|4705|E1-E4off|27|2|0|+25|+0.0713045|
|active_B3|4705|E3-E4|10|7|0|+3|+0.0484622|
|active_B3|4705|E3-E4off|5|4|0|+1|+0.2042593|
|zero|1898|E0-E1|0|0|0|+0|+0.0000000|
|zero|1898|E0-E2|0|0|0|+0|+0.0000000|
|zero|1898|E0-E3|0|0|0|+0|+0.0000000|
|zero|1898|E2-E4|0|0|0|+0|+0.0000000|
|zero|1898|E1-E4off|0|0|0|+0|+0.0000000|
|zero|1898|E3-E4|0|0|0|+0|+0.0000000|
|zero|1898|E3-E4off|0|0|0|+0|+0.0000000|
|one|3211|E0-E1|0|1|0|-1|+0.0523333|
|one|3211|E0-E2|0|0|0|+0|+0.0256780|
|one|3211|E0-E3|0|0|0|+0|+0.0000000|
|one|3211|E2-E4|0|0|0|+0|+0.0000000|
|one|3211|E1-E4off|0|0|0|+0|+0.0000000|
|one|3211|E3-E4|0|0|0|+0|+0.0256780|
|one|3211|E3-E4off|0|1|0|-1|+0.0523333|
|multiple|8337|E0-E1|7|1|0|+6|+0.1228135|
|multiple|8337|E0-E2|12|3|0|+9|+0.0245606|
|multiple|8337|E0-E3|32|2|0|+30|+0.0393586|
|multiple|8337|E2-E4|27|3|0|+24|+0.0420233|
|multiple|8337|E1-E4off|27|2|0|+25|+0.0402408|
|multiple|8337|E3-E4|10|7|0|+3|+0.0272253|
|multiple|8337|E3-E4off|5|4|0|+1|+0.1236958|

## E5 · differences of differences

Primary contrast (E0−E2)−(E3−E4) and secondary (E0−E1)−(E3−E4off).
Margins use truth versus the strongest wrong E0 class for each flow. Common is the primary subset.

|Subset|N|Ordered errors|Query|Mean|Mean absolute|Correct-count contrast|Nonzero rows|
|---|---|---|---|---|---|---|---|
|full|13446|210|misaligned|-0.00165220|0.00638018|+6|10|
|full|13446|210|disabled|-0.00054701|0.00406327|+5|5|
|common|5734|90|misaligned|-0.00387435|0.01496126|+6|10|
|common|5734|90|disabled|-0.00128271|0.00952820|+5|5|
|fallback|7712|120|misaligned|+0.00000000|0.00000000|+0|0|
|fallback|7712|120|disabled|+0.00000000|0.00000000|+0|0|
|active_B3|4705|83|misaligned|-0.00472169|0.01823332|+6|10|
|active_B3|4705|83|disabled|-0.00156323|0.01161182|+5|5|
|zero|1898|13|misaligned|+0.00000000|0.00000000|+0|0|
|zero|1898|13|disabled|+0.00000000|0.00000000|+0|0|
|one|3211|62|misaligned|+0.00000000|0.00000000|+0|0|
|one|3211|62|disabled|+0.00000000|0.00000000|+0|0|
|multiple|8337|135|misaligned|-0.00266469|0.01029002|+6|10|
|multiple|8337|135|disabled|-0.00088222|0.00655328|+5|5|

## Directional coverage and sensitivity

|Original error|Full|0 steps|1 step|2+ steps|D4|B3 norm > 1e-5|Fixed by E1|Fixed by E2|Fixed by E3|
|---|---|---|---|---|---|---|---|---|---|
|WebBased->Recon|13|2|7|4|3|3|1|0|0|
|Recon->WebBased|25|0|9|16|14|14|1|3|1|
|Benign->Spoofing|41|3|11|27|17|14|0|0|0|
|Spoofing->Benign|43|3|16|24|14|12|0|0|0|

## Correct-count changes by true class on common support

|Class|N|E0−E2|E3−E4|Difference|E0−E1|E3−E4off|Difference|
|---|---|---|---|---|---|---|---|
|Benign|884|+1|+1|+0|+0|+0|+0|
|WebBased|340|+9|+3|+6|+5|+1|+4|
|Spoofing|648|+1|+1|+0|+1|+1|+0|
|Recon|287|-2|-2|+0|+0|-1|+1|
|Mirai|2399|+0|+0|+0|+0|+0|+0|
|Dos|11|+0|+0|+0|+0|+0|+0|
|DDos|975|+0|+0|+0|+0|+0|+0|
|BruteForce|190|+0|+0|+0|+0|+0|+0|

The active B3 subset is descriptive. No norm threshold controls forward computation.
See summary.json for class, score, attention and representation changes.
Query and transition inputs add before nonlinear D32 fusion. A response at the output can arise
in the gate or classifier. It does not establish local conditional encoding or training benefit.
The D4 swap and out-of-context queries can shift the input distribution. No promotion decision.
