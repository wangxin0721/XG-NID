# 第 30 轮与入选检查点分层结果

## 第 30 轮

|组|验证 Macro-F1 %|
|---|---:|
|A0|97.914032917|
|A1|97.863915498|
|A2|97.863915498|

## 入选检查点的分窗口数错分

|窗口数|错分方向|A0|A1|A2|
|---|---|---:|---:|---:|
|zero|Benign → Spoofing|3|3|3|
|zero|Spoofing → Benign|3|3|3|
|zero|WebBased → Recon|2|2|2|
|zero|Recon → WebBased|0|0|0|
|one|Benign → Spoofing|11|11|11|
|one|Spoofing → Benign|16|16|16|
|one|WebBased → Recon|7|6|6|
|one|Recon → WebBased|9|9|9|
|multiple|Benign → Spoofing|27|27|27|
|multiple|Spoofing → Benign|24|24|24|
|multiple|WebBased → Recon|4|4|4|
|multiple|Recon → WebBased|16|16|16|
