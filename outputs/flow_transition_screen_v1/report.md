# Flow-conditioned transitions seed42 validation screen

|Arm|Best epoch|Best Macro-F1 %|Last %|Web to Recon|Recon to Web|
|---|---|---|---|---|---|
|F0|0|97.914033|97.914033|13|25|
|F1|0|97.914033|97.894825|13|25|
|F2|16|97.916201|97.901497|12|25|
|F3|17|97.916201|97.901497|12|25|
|F4|6|97.930097|97.851419|11|26|

|Best vs best|Delta pp|Repairs|Regressions|Net|
|---|---|---|---|---|
|F3-F1|+0.002169|1|2|-1|
|F3-F2|+0.000000|0|0|+0|
|F3-F4|-0.013896|0|2|-2|
|F1-F0|+0.000000|0|0|+0|
|F2-F0|+0.002169|1|2|-1|
|F3-F0|+0.002169|1|2|-1|
|F4-F0|+0.016065|2|1|+1|

|Class|F0 F1 %|F1 F1 %|F2 F1 %|F3 F1 %|F4 F1 %|F3 minus F0 pp|
|---|---|---|---|---|---|---|
|Benign|97.360704|97.360704|97.340314|97.340314|97.360704|-0.020390|
|WebBased|93.417493|93.417493|93.513514|93.513514|93.525180|+0.096020|
|Spoofing|96.751940|96.751940|96.694452|96.694452|96.751940|-0.057488|
|Recon|98.195423|98.195423|98.194628|98.194628|98.216252|-0.000795|
|Mirai|100.000000|100.000000|100.000000|100.000000|100.000000|+0.000000|
|Dos|99.660557|99.660557|99.660557|99.660557|99.660557|+0.000000|
|DDos|99.853342|99.853342|99.853342|99.853342|99.853342|+0.000000|
|BruteForce|98.072805|98.072805|98.072805|98.072805|98.072805|+0.000000|

Coverage by best-checkpoint comparison
|Pair|Subset|N|Repairs|Regressions|Wrong to wrong|
|---|---|---|---|---|---|
|F3-F1|full|13446|1|2|1|
|F3-F1|none|1898|0|0|0|
|F3-F1|single|3211|1|1|0|
|F3-F1|multi|8337|0|1|1|
|F3-F2|full|13446|0|0|0|
|F3-F2|none|1898|0|0|0|
|F3-F2|single|3211|0|0|0|
|F3-F2|multi|8337|0|0|0|
|F3-F4|full|13446|0|2|1|
|F3-F4|none|1898|0|0|0|
|F3-F4|single|3211|0|2|0|
|F3-F4|multi|8337|0|0|1|
|F1-F0|full|13446|0|0|0|
|F1-F0|none|1898|0|0|0|
|F1-F0|single|3211|0|0|0|
|F1-F0|multi|8337|0|0|0|
|F2-F0|full|13446|1|2|1|
|F2-F0|none|1898|0|0|0|
|F2-F0|single|3211|1|1|0|
|F2-F0|multi|8337|0|1|1|
|F3-F0|full|13446|1|2|1|
|F3-F0|none|1898|0|0|0|
|F3-F0|single|3211|1|1|0|
|F3-F0|multi|8337|0|1|1|
|F4-F0|full|13446|2|1|0|
|F4-F0|none|1898|0|0|0|
|F4-F0|single|3211|2|0|0|
|F4-F0|multi|8337|0|1|0|

Single-window placement is identical at shared weights. See fixed_F3_vs in summary.json.
Gates {"matched": false, "baseline": true, "classes": true}
Stop and retain Ordered
Validation only. F4 tests alignment only. Without beating F4, same-flow specificity is unsupported. No test reads.
