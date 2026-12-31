# CIC-IDS2017 数据与模型兼容性报告

## 数据取得与证据等级

|来源|已核实|入组前还缺什么|
|---|---|---|
|[UNB CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)，Sharafaldin 等，ICISSP 2018|官方列出含完整载荷的 PCAP、GeneratedLabelledFlows.zip 和 MachineLearningCSV.zip。标注依据包括时间、源/目的 IP、源/目的端口、协议及攻击类型。7 月 3 日周一仅正常流量，4–7 日按不同场景采集。|[获取入口](https://cicresearch.ca/CICDataset/CIC-IDS-2017/)本次网页读取显示 Server error。没有代填表单，没有验证全量 PCAP 下载、文件完整性或实际字段精度。旧深链不作永久镜像。|
|[Engelen 等 WTMC 2021](https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html)|讨论流切分、FIN/RST 及标签错误，提供修订路径。|与后续版本分开，不能拼接两个版本的 ID 或按行号对齐。|
|[Liu 等 CNS 2022](https://intrusion-detection.distrinet-research.be/CNS2022/) 与[逐攻击说明](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html)|[修正版目录](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/)中的 [CICIDS2017_improved.zip](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip) 可响应 HEAD 和 Range。长度 343549013 字节，Last-Modified 为 2023-04-27。抽查中央目录及五个成员开头，五天各 91 列，样本时间精确到微秒，存在独立的 Attempted Category 列。|只验证了归档片段。未验证整包 CRC、SHA256、逐行标签、实际配对率或重复率。这是流表，原始字节仍须来自 PCAP。|

主方案选择 **同日 UNB PCAP + CNS2022 修正流表**。仅有统计 CSV 时停止，禁止补空载荷模拟完整模态。官方原版流级标签只适用于单独的版本敏感性研究，先确认逐文件时区、日月格式、AM/PM、时间分辨率与流提取版本，再编写专用适配器。禁止用原版时间窗填补修正版未匹配样本。

按[作者流程](https://github.com/GintsEngelen/CNS2022_Code)保留原始只读副本，另存 pcapfix 修复及 reordercap 排序结果，记录每个源文件的获取链接、采集日、原名、大小与 SHA256、ZIP 校验、修复前后丢包和工具版本。需要重建标签时锁定[改版 CICFlowMeter](https://github.com/GintsEngelen/CICFlowMeter) 和[标注 notebook](https://github.com/GintsEngelen/CNS2022_Code/blob/main/Labelling/CICIDS2017_labelling_fixed_CICFlowMeter.ipynb)具体提交，超时参数分别为 120000000 和 5000000 微秒。不得用 20 包截断替代流边界。v1 不自动下载、修复或重标。若修复后为 pcapng，需在外部转换为 Ethernet classic PCAP，复核时间、帧数与长度。五天各放一份同名的 monday.pcap、monday.csv 至 friday.pcap、friday.csv。文件名是本方案约定。

## 配对与丢弃规则

1. [capture.py](capture.py) 用同一采集日和规范化双向 IPv4 五元组索引，Src IP、Src Port、Dst IP、Dst Port、Protocol 逐列解析。Flow ID 不能独立区分多次连接。依据作者 UTC 标注与样本时间，预设无偏移 UTC，Timestamp 加 Flow Duration 为闭区间终点。PCAP 微秒或纳秒按整数处理，纳秒向下取整到微秒。先核实修复副本与 CSV 首末时间的偏移分布。发现系统性偏移需回查来源，禁止自动平移、近邻贴标或扩大窗口。
2. 流表落入临时 SQLite，按开始时间和原行号排序，与时间单调的 PCAP 归并。保留同刻抓取顺序。支持 Ethernet、VLAN、非分片 IPv4 TCP/UDP，跳过其他协议、分片、截短或异常报文并计数。损坏记录、倒序 PCAP、未知标签、异日时间、缺列等停止。此范围不代表全协议检测。
3. 发生同键闭区间重叠时隔离相关流，含未遂流与可入组流的冲突。其余逐条要求第一和最后一包时间完全一致，按 CSV 方向的计数完全等于 Total Fwd Packet 与 Total Bwd packets。流可从反向开始。独立记录缺包、首末偏差、方向计数不符和窗口外包。仅第一条、最后一条和计数相符仍非逐包归属的绝对证明，正式使用前须在受控环境按日抽核并记录分片、截短和丢弃偏差。
4. 一行合格父流产生一个样本，全部报文只用于成员核对，模型仅取前 1–20 包，方向 0 表示第一包的方向。长流后段不产生新样本。标签属于完整流，攻击可能出现在第 20 包之后，应报告截断比例，不能声称实时早检。IP、端口、绝对时刻、行号、文件名与类别均不直接输入模型。原始载荷可能含标识符，仍存在场景记忆风险。

## 九类映射 C17-v1

|id|名称|CNS2022 原标签|
|---|---|---|
|0|Benign|BENIGN|
|1|Login|FTP-Patator、SSH-Patator|
|2|DoS|DoS Hulk、DoS GoldenEye、DoS Slowloris、DoS Slowhttptest|
|3|Heartbleed|Heartbleed|
|4|Web|Web Attack - Brute Force、Web Attack - XSS、Web Attack - SQL Injection|
|5|Infiltration|Infiltration、Infiltration - Portscan，按入侵场景保留|
|6|Botnet|Botnet|
|7|Portscan|Portscan|
|8|DDoS|DDoS|

这是预先提出的攻击家族任务。登录、Web、DoS 按近似攻击目的合并，单独保留 Heartbleed，以免稀有类别消失。原标签逐项记数。作者脚本默认 Attempted Category 为 -1。后缀为 ` - Attempted` 或类别码 0–6 的记录均隔离，不能并入正常流。主表须明确 9 类、排除未遂、TCP/UDP、前 20 包。不可与原始类别数不同的 F1 直接作差。

## 源码核对与适配范围

以 `4f0d09c0cd6d08c8ed846aef2ca734c87ebf2f3e` 的模型代码为基础。原 [IoT 数据入口](../../scripts/directional_joint_data.py) 固定路径、标签与样本量。[旧图生成器](../../src/xgnid/graph_building.py) 有将报文元数据放进节点的路径，当前 [local_inputs](../../src/xgnid/directional_loo.py) 要求的是纯字节。新 [graphs.py](graphs.py) 明确以下契约。

|部位|F82-C17-v1 计算|核验与差异|
|---|---|---|
|Flow|1 × 82 float32。0–5 依次为正反两组持续毫秒、包数、IP 总字节，6–17 为全体、正、反的 IP 长度四统计，18–29 为同样分组的 IAT 毫秒四统计。四统计依次为最小、均值、样本标准差、最大，空组补零。|1、2、4、5 必须能从 contain 精确重建。所有观察量仅来自保留前缀。|
|Flow 其余|30–45 按 SYN、CWR、ECE、URG、ACK、PSH、RST、FIN 各正反计数，46–76 屏蔽差异项、跨流滚动统计与旧过期编码，77–81 对应协议 1、2、6、17、58。|有效槽位最多 51 个。避免先在全数据计算滚动统计。维度兼容，特征语义与旧 82 维并不完全相同。所有方法共享该版本，不能加载旧权重。|
|Packet|每包去掉链路层、IPv4 和 TCP/UDP 头，保留最多 1500 个 0–255 的传输载荷字节，右侧补 0。中间文件用 Base64 保存未补零字节。|空载荷合法。不能把十六进制字符串、IP 头或统计向量当成载荷。|
|contain / rev_contain|一对多及其逆向，属性为方向、IP 总长度、IP 负载长度（含传输头）、声明载荷长度（截断前）。|同一包正反属性一致。须用实际报文核对旧提取器的 transport_size 口径。|
|link 与 Ordered|每条流 2(n−1) 条双向相邻边。分别将包时刻向下取整到毫秒再作差，反边属性相同。|[chronological_edges](../../scripts/run_packet_transition_readout.py) 仅选正向边，四种方向独热、log1p 时间差、两端 log1p 载荷长度之差共 6 维。再拼接 64 维 H2 差，按共享中间节点标记连续性。单包没有转移。|
|读出与分类|[JointOrdered](../../src/xgnid/directional_joint.py) 的 M0/M2 及 [Pair](../../src/xgnid/paired_fusion.py) 可从头实例化。替换 [FusionHead](../../src/xgnid/fusion_dimension.py) 最后 32→8 为 32→9。|必须另建训练数据加载器、分类指标与基线训练入口，禁止沿用 IoT 固定标签和 checkpoint。|

首轮仅核实结构接口。实际数据的时区、有效包覆盖、类别可分组性、资源规模与泛化均待验证。
