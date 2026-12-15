# Class-conditional counterfactual pairing seed42 validation screen

|Arm|Best epoch|Best Macro-F1 %|Last %|Web to Recon|Recon to Web|Benign to Spoofing|Spoofing to Benign|
|---|---|---|---|---|---|---|---|
|G0|0|97.914033|97.914033|13|25|41|43|
|G1|2|97.929106|97.793338|13|23|41|43|
|G2|0|97.914033|97.685852|13|25|41|43|
|G3|0|97.914033|97.705634|13|25|41|43|
|G4|2|97.922945|97.791085|13|23|42|43|

|Best vs best|Delta pp|Repairs|Regressions|Net|
|---|---|---|---|---|
|G3-G1|-0.015073|2|2|+0|
|G3-G2|+0.000000|0|0|+0|
|G3-G4|-0.008912|3|2|+1|
|G1-G0|+0.015073|2|2|+0|
|G2-G0|+0.000000|0|0|+0|
|G3-G0|+0.000000|0|0|+0|
|G4-G0|+0.008912|2|3|-1|

|Class|G0 F1 %|G1 F1 %|G2 F1 %|G3 F1 %|G4 F1 %|G3 minus G0 pp|
|---|---|---|---|---|---|---|
|Benign|97.360704|97.340314|97.360704|97.360704|97.318810|+0.000000|
|WebBased|93.417493|93.586269|93.417493|93.417493|93.586269|+0.000000|
|Spoofing|96.751940|96.724138|96.751940|96.751940|96.696352|+0.000000|
|Recon|98.195423|98.195423|98.195423|98.195423|98.195423|+0.000000|
|Mirai|100.000000|100.000000|100.000000|100.000000|100.000000|+0.000000|
|Dos|99.660557|99.660557|99.660557|99.660557|99.660557|+0.000000|
|DDos|99.853342|99.853342|99.853342|99.853342|99.853342|+0.000000|
|BruteForce|98.072805|98.072805|98.072805|98.072805|98.072805|+0.000000|

Coverage by best-checkpoint comparison
|Pair|Subset|N|Repairs|Regressions|Wrong to wrong|
|---|---|---|---|---|---|
|G3-G1|full|13446|2|2|1|
|G3-G1|none|1898|0|0|0|
|G3-G1|single|3211|0|2|0|
|G3-G1|multi|8337|2|0|1|
|G3-G2|full|13446|0|0|0|
|G3-G2|none|1898|0|0|0|
|G3-G2|single|3211|0|0|0|
|G3-G2|multi|8337|0|0|0|
|G3-G4|full|13446|3|2|1|
|G3-G4|none|1898|0|0|0|
|G3-G4|single|3211|0|2|0|
|G3-G4|multi|8337|3|0|1|
|G1-G0|full|13446|2|2|1|
|G1-G0|none|1898|0|0|0|
|G1-G0|single|3211|2|0|0|
|G1-G0|multi|8337|0|2|1|
|G2-G0|full|13446|0|0|0|
|G2-G0|none|1898|0|0|0|
|G2-G0|single|3211|0|0|0|
|G2-G0|multi|8337|0|0|0|
|G3-G0|full|13446|0|0|0|
|G3-G0|none|1898|0|0|0|
|G3-G0|single|3211|0|0|0|
|G3-G0|multi|8337|0|0|0|
|G4-G0|full|13446|2|3|1|
|G4-G0|none|1898|0|0|0|
|G4-G0|single|3211|2|0|0|
|G4-G0|multi|8337|0|3|1|

G0 Ordered. G1 NLL. G2 ordinary contrast. G3 mixed gap. G4 balanced orientation.
G3 with the product removed at fixed best weights: 97.914033% Macro-F1.
The removal is diagnostic only. The graph encoders remained frozen.
Gates {"baseline": false, "classification": false, "ordinary": false, "orientation": false, "classes": true}
Stop and retain Ordered
Single seed validation only. No test reads or automatic follow-up.
