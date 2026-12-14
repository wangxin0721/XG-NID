# Ordered seed42 · D0–D4 validation replay

Epoch 191. No training, test reads or production changes. Rows compare first minus second.
D1 is historical. D1m to D4 exchange exactly two right slots per eligible flow.
Common uses the same 5734 flows, including 90 Ordered errors. All other flows fall back for D4.
Historical checks: {"moved": 121705, "repeat": 7522, "either": 20723, "affected": 5644, "conflict": 14288}

|Arm|Macro-F1 % (all)|Errors|Web→Recon|Recon→Web|Benign→Spoof|Spoof→Benign|
|---|---:|---:|---:|---:|---:|---:|
|D0|97.914033|210|13|25|41|43|
|D1|97.166236|265|49|29|46|43|
|D1m|97.512716|240|25|28|48|43|
|D2|97.400960|248|32|30|47|43|
|D3|97.510335|238|33|27|42|43|
|D4|97.474781|240|35|28|42|43|

|Subset and comparison|N|Changed|Repaired|Regressed|Wrong→wrong|Mean abs Δlogp|Identical swap|
|---|---:|---:|---:|---:|---:|---:|---:|
|full D0-D1|13446|88|71|16|1|0.45752137|None|
|full D0-D1m|13446|45|37|7|1|0.16975372|None|
|full D0-D2|13446|42|40|2|0|0.14298055|None|
|full D0-D3|13446|32|30|2|0|0.11417910|None|
|full D0-D4|13446|34|32|2|0|0.11788660|None|
|eligible D0-D1m|6247|45|37|7|1|0.36537674|None|
|common D0-D1m|5734|33|27|5|1|0.29554866|None|
|eligible D0-D2|6133|42|40|2|0|0.31347081|None|
|common D0-D2|5734|33|32|1|0|0.26406339|None|
|eligible D0-D3|5813|32|30|2|0|0.26410669|None|
|common D0-D3|5734|32|30|2|0|0.25447511|None|
|eligible D0-D4|5734|34|32|2|0|0.27643935|None|
|common D0-D4|5734|34|32|2|0|0.27643935|None|
|common D1m-D2|5734|26|17|8|1|0.19922714|4709|
|common D2-D3|5734|21|9|12|0|0.09335045|4948|
|common D3-D4|5734|10|6|4|0|0.07761139|4893|
|opp_same D0-opp|1870|33|26|5|2|0.74928571|None|
|opp_same D0-same|1870|43|39|4|0|0.64360945|None|
|opp_same opp-same|1870|70|41|27|2|1.10926412|0|
|gap1_gap2 D0-gap1|5625|36|30|5|1|0.33961796|None|
|gap1_gap2 D0-gap2|5625|19|16|3|0|0.19608811|None|
|gap1_gap2 gap1-gap2|5625|51|19|31|1|0.42296322|0|
|gap2_D4 D0-gap2|5682|19|16|3|0|0.18736792|None|
|gap2_D4 D0-D4|5682|32|30|2|0|0.27028439|None|
|gap2_D4 gap2-D4|5682|35|25|10|0|0.36503198|0|
|common direction_time_D0-direction_time_D4|5734|12|5|5|2|0.06763588|None|
|direction_time D0-D4|1756|32|30|2|0|0.58395081|None|
|direction_time direction_time_D0-direction_time_D4|1756|12|5|5|2|0.22085592|None|
|common time_D0-time_D4|5734|16|8|8|0|0.04838441|None|
|time D0-D4|1686|29|28|1|0|0.58014296|None|
|time time_D0-time_D4|1686|16|8|8|0|0.16455225|None|
|old_affected_0 D0-D1|7802|0|0|0|0|0.06269957|None|
|old_affected_1 D0-D1|5644|88|71|16|1|1.00330446|None|
|exploratory midpoint_D0-midpoint_D4|5734|21|19|2|0|0.20597083|None|
|distribution_shift D0-midpoint_D0|5734|27|22|4|1|0.29520505|None|

## Interpretation limits
opp/same matches the gap (≥3) while changing direction compatibility. gap1 repeats an edge, gap2 shares one packet, D4 uses disjoint triples. Gap also changes, so these comparisons do not identify isolated causal effects.
direction_time removes both signed differences in the context branch. time also removes direction. Each mask has a separate baseline. Masking is out of distribution. Single-step values and the original query retain information.
Independent binary example: shared differences correlate −0.5, disjoint differences 0. This is an algebraic control, not a measured class effect.
Exploratory midpoint uses the average center for both triples in H2 and log length after the first masked analysis. Distribution shift is reported separately. It does not remove upstream graph dependence.
Fixed-weight sensitivity cannot establish training benefit. No promotion or change to the original gate.
