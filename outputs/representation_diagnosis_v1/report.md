# 锁定 Ordered 表征诊断

训练参照 1024 条；诊断查询 649 条；72组配对中报文数和最长片段均完全一致 72 组。

优先位置：`between_graph_layers`；证据等级：`observational_flag`。

以下数值为固定训练参照上的同类邻居比例变化，不能作为类别信息丢失或输入不可分类的证明。

|位置|前→后|错误样本平均下降|匹配正确样本平均下降|超额下降|达到下降阈值例数|触发|
|---|---|---:|---:|---:|---:|---|
|encoding|input.packet → h2.packet|0.13552|-0.09414|0.22966|36|True|
|encoding|h1.packet → h2.packet|0.07368|-0.07903|0.15271|36|False|
|encoding|input.flow → h2.flow|-0.00926|-0.04784|0.03858|31|False|
|encoding|h1.flow → h2.flow|0.05710|-0.06327|0.12037|36|False|
|pooling|h2.packet → pool.packet|-0.01497|0.07774|-0.09271|21|False|
|pooling|h2.packet → ordered.packet|-0.01806|0.07620|-0.09426|22|False|
|pooling|h2.flow → pool.flow|0.00000|0.00000|0.00000|0|False|
|fusion|prefusion → fused|0.08333|-0.06481|0.14815|37|False|

全部输入检查基于保留后的原图。零字节、1500字节表示边界、维度截断与原始报文丢失须分别解释；缺少上游原始长度时，不估计保留率。Flow节点数量分布见summary.json。

逐样本证据、训练邻居ID及标签、训练均值/标准差见evidence.json；原图表示快照见representations.pt。八类监测与不同k的敏感性见summary.json。

没有优化器、参数更新、测试集读取或自动训练。next_50_epoch_protocol.json与源码docs中的协议必须一起阅读。

若证据未定位单一位置，before_pooling仅作为受限小试的假设。若input_audit触发，先核查现有输入，模型训练保持阻塞。
