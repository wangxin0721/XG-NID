# 锁定 Ordered 的 Packet 互补诊断

验证集共 13,446 条。Ordered 的 210 条错例中，已有 Packet 分类头判对 51 条（24.29%）。Ordered 正确而 Packet 判错的有 1043 条。

| 分层 | 两者都对 | Ordered 错 / Packet 对 | Ordered 对 / Packet 错 | 两者都错 |
|---|---:|---:|---:|---:|
| 全体验证（13,446） | 12193 | 51 | 1043 | 159 |
| Flow 判错（900） | 593 | 32 | 173 | 102 |
| Flow 低分差判对（214） | 150 | 4 | 40 | 20 |
| Flow 其余判对（12,332） | 11450 | 15 | 830 | 37 |
| 窗口 0（1,898） | 1574 | 0 | 311 | 13 |
| 窗口 1（3,211） | 2837 | 16 | 312 | 46 |
| 窗口 2+（8,337） | 7782 | 35 | 420 | 100 |

900 条 Flow 错例中，Ordered 已判对 766 条。

| Ordered 错分方向 | 可挽回 / 错分 | 比例 | 无窗口 | 单窗口 | 多窗口 |
|---|---:|---:|---:|---:|---:|
| Benign→Spoofing | 9/41 | 22.0% | 0/3 | 3/11 | 6/27 |
| Spoofing→Benign | 7/43 | 16.3% | 0/3 | 2/16 | 5/24 |
| WebBased→Recon | 4/13 | 30.8% | 0/2 | 0/7 | 4/4 |
| Recon→WebBased | 12/25 | 48.0% | 0/0 | 7/9 | 5/16 |

Ordered 原判正确、Packet 改错最多的方向（真实类→Packet 判决）为 Recon→Dos 261 条、WebBased→Recon 123 条、Spoofing→Recon 123 条、Spoofing→Benign 119 条、Benign→Spoofing 80 条、Spoofing→WebBased 53 条。

Ordered 验证 Macro-F1 为 97.914033%。用真实标签挑对样本的诊断上限为 Macro-F1 98.481841%，相对 Ordered 提升 0.567808 个百分点，净增 51 条正确。部署时无法据真实标签选择分支。

四个重点方向中，Recon→WebBased 可挽回条数最多（12/25）。当 Ordered 判 WebBased、Packet 判 Recon 时，一律切换会修复 12 条、改错 123 条。下一轮优先验证该方向何时允许 Packet 纠偏；纠偏条件须在训练集确定。

## 来源与覆盖

基线为 seed42 Ordered 第 191 轮，原八类顺序为 Benign, WebBased, Spoofing, Recon, Mirai, Dos, DDos, BruteForce。主要归档为 066179fc948b9fc746e43c9888735879400b9c02。按唯一 sample_id 对齐全部 13,446 条，逐条复核真实标签与 Ordered 判决，缺失和重复均为 0。
Packet 使用归档 74a3299fd7d14932d97797f3379519d6057de30a 的训练集线性头 teacher_packet，第 20 轮固定选取。输入是已有 Ordered 转移残差加入报文向量后的冻结 D32 投影，路径中含 Flow 引导读出。原预测与同权重回放全部一致。
Flow 分层使用 47dcb43ddc8e2532d1c26b07766722667ffdc2fd 的 diagnostic_only 头，全训练集拟合，验证分差采用已登记的 0.20。另回放旧 teacher_flow 核对历史预测，两头用途分别记录。有效一步窗口来自 e03cd4ba65ebd49bea2318a01b74a853e52b45f9 的验证覆盖清单。
本次优化器更新数和测试读取数均为 0。不可变源提交、检查点 SHA-256 和输入文件摘要见 summary.json 与 audit.json。
