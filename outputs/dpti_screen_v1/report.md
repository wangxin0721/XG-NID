# DPTI seed42 validation screen

|Arm|Best epoch|Best Macro-F1 %|Last %|Web→Recon|Recon→Web|
|---|---|---|---|---|---|
|B0|0|97.914033|97.914033|13|25|
|B1|0|97.914033|97.819798|13|25|
|B2|0|97.914033|97.846300|13|25|
|B3|0|97.914033|97.868492|13|25|

|Best vs best|Delta pp|Repairs|Regressions|Net|
|---|---|---|---|---|
|B3-B2|+0.000000|0|0|+0|
|B3-B1|+0.000000|0|0|+0|
|B1-B0|+0.000000|0|0|+0|
|B2-B0|+0.000000|0|0|+0|
|B3-B0|+0.000000|0|0|+0|

|Class|B0 F1 %|B1 F1 %|B2 F1 %|B3 F1 %|B3 minus B0 pp|
|---|---|---|---|---|---|
|Benign|97.360704|97.360704|97.360704|97.360704|+0.000000|
|WebBased|93.417493|93.417493|93.417493|93.417493|+0.000000|
|Spoofing|96.751940|96.751940|96.751940|96.751940|+0.000000|
|Recon|98.195423|98.195423|98.195423|98.195423|+0.000000|
|Mirai|100.000000|100.000000|100.000000|100.000000|+0.000000|
|Dos|99.660557|99.660557|99.660557|99.660557|+0.000000|
|DDos|99.853342|99.853342|99.853342|99.853342|+0.000000|
|BruteForce|98.072805|98.072805|98.072805|98.072805|+0.000000|

Coverage by best-checkpoint comparison
|Pair|Subset|N|Repairs|Regressions|Wrong to wrong|
|---|---|---|---|---|---|
|B3-B2|full|13446|0|0|0|
|B3-B2|paired|5734|0|0|0|
|B3-B2|fallback|7712|0|0|0|
|B3-B2|active|4705|0|0|0|
|B3-B1|full|13446|0|0|0|
|B3-B1|paired|5734|0|0|0|
|B3-B1|fallback|7712|0|0|0|
|B3-B1|active|4705|0|0|0|
|B1-B0|full|13446|0|0|0|
|B1-B0|paired|5734|0|0|0|
|B1-B0|fallback|7712|0|0|0|
|B1-B0|active|4705|0|0|0|
|B2-B0|full|13446|0|0|0|
|B2-B0|paired|5734|0|0|0|
|B2-B0|fallback|7712|0|0|0|
|B2-B0|active|4705|0|0|0|
|B3-B0|full|13446|0|0|0|
|B3-B0|paired|5734|0|0|0|
|B3-B0|fallback|7712|0|0|0|
|B3-B0|active|4705|0|0|0|

Active means B3 vector norm above 1e-5. It does not trigger inference.
Gates {"matched": false, "baseline": false, "classes": true}
Stop and retain Ordered
Validation only. Different feature scales and support limit attribution. No test reads.
