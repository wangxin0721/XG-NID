# 报文角色与方向计数的可辨识性

## 查新范围与边界

查询包括 packet-level weak supervision、malicious traffic multiple instance learning、TCP flag prediction、flow and packet representation、learning from label proportions、aggregate identifiability、exact count loss、conditional Bernoulli 和 k-subset marginals。以下是与本设计最相关的公开工作，定向检索不能认定优先权。

|文献或规范|已覆盖的想法及本研究的限制|
|---|---|
|[XG-NID](https://arxiv.org/abs/2408.16021)、[UniNet](https://arxiv.org/abs/2503.04174)|流与包的联合建模、多粒度特征与上下文已有先例。原图的 Packet 节点只见载荷，contain 边有方向及三种长度。不能从填充区读取 TCP 头。|
|[Franc 等的弱标签恶意流量检测](https://cmp.felk.cvut.cz/ftp/articles/franc/Franc-Malware-ECML2015.pdf)、[从标签比例学习](https://arxiv.org/abs/2006.07330)|流量中的多实例学习与由袋级比例推断个体已有研究。同一连接内报文有序且相关，不能照搬独立抽袋下的保证。|
|[Learning from Aggregate Observations](https://arxiv.org/abs/2004.06316)、[LLP 的矩匹配](https://arxiv.org/abs/2610.21262)|聚合监督需要考察观测等价类、袋生成与条件独立假设。跨袋共享的打分函数可能有信息，单袋中的排列不确定性依然存在。|
|[Shukla 等的计数弱监督](https://proceedings.neurips.cc/paper_files/paper/2023/hash/79a0c8e7ae8e403e39341ea6b0ba4c21-Abstract-Conference.html)、[精确基数推断](https://arxiv.org/abs/1210.4899)、[SIMPLE](https://arxiv.org/abs/2210.01941)|精确 k 计数似然、子集后验、边缘概率和可微推断均有先例。将求和换为动态规划本身不构成模型创新。|
|[NFStream 字段](https://www.nfstream.org/docs/api)、[TCP 规范 §3.1](https://www.rfc-editor.org/rfc/rfc9293.html#section-3.1)|计数按方向、标志分别记录。多个标志可同时置位。长度、时序、握手次序及非空状态不能充当真实头标签。字段文档和统计一致性检查不能验证每一个原始标志位。|

第十七阶段曾广播对向 SYN、ACK 比例。第二十三阶段研究相邻方向对的正交校正。这里研究同一方向内，额外的标志总数能在多大程度上约束本地角色，以及剩余信息能否作用于有序转移。潜在贡献是把可证伪的跨流证据、方向内守恒、多标志非互斥和逐包编码结合起来。单独的角色命名、弱监督、总量约束或加一个写入层都不足以主张原创。

## 观测和可行集合

对一个 TCP 流中非空方向的一种标志记报文数 n、置位包数 k。只约束二元向量 z 的和为 k，可行向量数为 C(n,k)。k=0 或 n 时逐包值被强制确定，但位置没有差异。0<k<n 时每个位置都可取 0 或 1，连续松弛维数 n−1。两个标志的共现数仅落在 [max(0,k+h−n),min(k,h)]。例如 n=2 时 SYN 与 ACK 均计 1，既可能重叠也可能分离。只计算计数允许的集合，不外推完整 TCP 状态机。

若假定外部锚点恰好固定 p 个阳性和 m 个阴性，剩余 u=n−p−m。k−p 不在 [0,u] 时已证伪该次迁移。否则剩 C(u,k−p) 种分配。只在这个额外假设下讨论唯一性。不同流的相同局部输入未必扮演同一角色。相同本地特征多重集对应不同计数时，任何仅依赖这些特征的确定性求和器都无法同时精确重建。

## 候选映射和负控

未来若训练，局部头对每个标志产生独立 logit s_i，只看本包观测。令 p_i=σ(s_i)，条件独立是明确的工作模型。计数的概率是多项式 Π_i(1−p_i+p_i t) 的 k 次系数 L。删去第 i 项得到 L_{−i}，则 q_i=p_i L_{−i}(k−1)/L。可用前后缀递推计算，不枚举真实流的全部分配。本轮三档先验用整数系数精确计算。另用可微的对数递推检查任意分数。

* 计数负对数似然对 s_i 的导数为 p_i−q_i。投影后再惩罚 (Σq_i−k)² 恒为零。全流计数进入打分器还能产生人人输出 k/n 的捷径。禁止把目标计数或含该计数的 H1、Flow 向量输入先验。
* 同向全部分数同时加常量时 q 不变，L 一般改变。任意重排分数保持 L，q 随之重排。条件后验保留分数的次序，因为两个位置边缘概率的差正比于两者赔率之差。计数可改幅度，无法单独决定哪个位置排名更高。等分时 q=k/n，k=1 时退化为 softmax(s)，k=n−1 时为 1−softmax(−s)。
* 编码候选 r_i=q_i−k/n 在同向内零和。无角色差异时严格旁路。普通均值读出必然消去该项。把 r 投影到 p_i−均值(p) 的一维空间，得到逐袋最有利的仿射替代。若袋内只有两档先验，投影误差必为零。即使出现非仿射残余，灵活的条件查表或集合模型也可能等价。
* 协议锁定前用有理数穷举 n≤8 的 1154 组先验多重集和计数，均满足守恒、重排及单阳性恒等。对先验 (1,2,3,3)/4 与 k=2，L=13/32，q=(7,19,39,39)/52。前三档的二阶差为 8/52，故不能总化成一次缩放。该例只证明存在性。
