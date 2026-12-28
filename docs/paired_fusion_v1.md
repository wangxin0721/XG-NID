# D32 门控边际约束的 Flow–Packet 配对残差

## 研究范围与依据

本轮是独立的单种子正式筛选。基于 [ffd202b9](https://github.com/wangxin0721/XG-NID/tree/ffd202b94e018f389e64dfdf8fd4718d95e902b6)，只借用已有训练基础设施。第 26 阶段多尺度编码的效果未知，本轮不接入它，不依赖它的权重或结果。原模型保留。

- [原项目论文 XG-NID](https://arxiv.org/abs/2408.16021)使用流与报文的异构图。[TFE-GNN](https://arxiv.org/abs/2307.16713)关注报头与载荷及时间关系。这里把 Ordered 编码后的报文表示与 Flow 表示作为输入。二者均经过异构图，Packet 还使用 Flow 查询，不能称为统计独立的模态。
- [Liu 等，ACL 2018](https://aclanthology.org/P18-1209/)分解多模态融合张量。[Zhang 等，ICML 2023](https://proceedings.mlr.press/v202/zhang23ar.html)从质量和不确定性研究动态融合。D32 系数是任务学习的权重，没有校准为质量概率。[Xu 等，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_Multimodal_Optimal_Transport-based_Co-Attention_Transformer_with_Global_Structure_Consistency_for_ICCV_2023_paper.pdf)用最优传输匹配不同类型的实例。这里没有位置监督、最优传输求解或采样。
- [Lengerich 等，AISTATS 2020](https://proceedings.mlr.press/v108/lengerich20a.html)研究交互与主效应可辨识性。[Hessel 与 Lee，EMNLP 2020](https://aclanthology.org/2020.emnlp-main.62/)用 EMAP 检验可加近似。[Liang 等，NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/575286a73f238b6516ce0467d67eadb2-Abstract-Conference.html)把冗余、独有及协同信息分开。我们在单样本的通道对空间消去可加分数，随后在样本对上独立检验。没有估计信息量或证明输入去冗余。
- 本项目[旧交互对照](gate_interaction_results_20261106.md)中乘法相对等参加法低 0.006985 个百分点。[X 的同源重叠](https://github.com/wangxin0721/XG-NID/blob/f7c2254526355017cee8d331fc24319ee4ccaf91/outputs/residual_evidence_v1/report.md)与 [Y 的错配诊断](https://github.com/wangxin0721/XG-NID/blob/f7c2254526355017cee8d331fc24319ee4ccaf91/outputs/correspondence_value_v1/report.md)来自反复探索的训练内留出。真实消息和错配消息都可能比无消息有用。这里不预测伙伴标签或逐样本收益，不以错配损失训练。

待检验贡献是把同一条流 D32 已给出的两侧通道权重，同时用作配对约束和独立配对参照。保留 D32 原路，另向共享分类器写入相对独立配对的条件差。通道配对、门控、双中心化、反事实差分都有先例，不主张普遍首创。目标是识别超出通道整体受欢迎程度的配对偏好，并查明它是否改善分类。

## 数学与可证伪性

复用 JointOrdered 的 M2。Flow 表示与 H1/H2、查询池化、Ordered 一步和连续两步残差后的报文表示分别投影为 $f,p\in\mathbb R^{32}$。原有 D32 门控 $\alpha$ 仍读取两者、集中度、间隔、余弦。原融合 $z=\alpha f+(1-\alpha)p$ 可以隐式交互，缺少对跨维配对的显式约束。

在每个样本内定义 $a_i=(\alpha_i+10^{-6})/\sum_l(\alpha_l+10^{-6})$ 和 $b_j=(1-\alpha_j+10^{-6})/\sum_l(1-\alpha_l+10^{-6})$。这是分别归一的相对权重。保留到门控的梯度。对各支做无仿射 LayerNorm，四个独立通道仿射映射给出 $q_i,u_i$ 和 $k_j,v_j$，斜率 1、截距 0 起步。原通道索引不旋转。

$$K_{ij}=\exp[-(q_i-k_j)^2/2],\quad V_{ij}=\tanh(u_i+v_j)$$

$$r_i=\sum_j b_jK_{ij},\quad c_j=\sum_i a_iK_{ij},\quad \mu=\sum_i a_i r_i,\quad H_{ij}=K_{ij}-r_i-c_j+\mu.$$

$$\Pi_{ij}=a_i b_j(1+H_{ij}/2),\quad
m_i^F=\tfrac12\sum_j b_j H_{ij}V_{ij},\quad
m_j^P=\tfrac12\sum_i a_i H_{ij}V_{ij}.$$

$Hb=0,\ a^\top H=0$，且 $-2\le H\le2$，故 $\Pi$ 非负且两个边际正好为 $a,b$。消息是 $\Pi$ 与 $ab^\top$ 下同一联合值的条件期望差，代码直接收缩，避免除以微小概率。对已算出的 K 加任意行项与列项，H 不变。K 可加或任一侧所有键相同，H 为零。只用接收侧值或者把质量差直接求和也会消失。采用有界非线性联合值，分别保留 32 个接收位置。避免平方距离去中心后仅余单个外积。RBF 仍可能在窄区间近似低秩，值饱和、投影零空间或门控接近均匀都会削弱效果。

$$D(m)=m/\sqrt{\operatorname{mean}(m^2)+10^{-4}},\quad
R=W[D(m^F);D(m^P)],\quad \ell=\mathrm{head}(z+R).$$

D 按样本分侧，固定下限抑制近零噪声。无偏置 $W\in\mathbb R^{32\times64}$ 零初始化。首步更新 W，随后检查四组通道映射。时间与工作内存每流 $O(32^2)$，无跨流训练依赖。约束只对同一次前向的 K 和边际成立。联合值、输入归一化、门控和分类头均可能保留单侧信息，不能把 H 当作纯互补特征。通道没有预设物理语义。

## 锁定五臂与预算

|臂|新增消息|检验问题|
|---|---|---|
|M2|沿用原始 M2、Ordered、D32|相对共同主干的净收益|
|Add|分侧 $\tanh(q)\sigma(u)$ 与 $\tanh(k)\sigma(v)$，分别经 D 后拼接线性写入|新增容量和单侧加工|
|Row|Flow 使用 $K-r$，Packet 使用 $K-c$，分别保留各自条件归一|两个单向条件消息与共享双边际约束|
|Uniform|双中心，新增路径的 a、b 均为均匀向量|来自 D32 的自适应边际|
|Pair|完整公式|唯一主候选|

四个新增臂均增加 256 个通道参数和 2048 个写入参数。M2 用同构状态保存，旁路的 2304 个数不参与预测、梯度或 Adam 更新。共同主干 866696 个参数。参数匹配不保证函数空间和运行时间相同。Row 是有界的中心化条件消息。Uniform 保留原 D32 主路。五臂都从相同 seed42 重新开始，初始输出一致，全部共同路径及 BN 参与训练。

- 固定原划分，训练 107621、验证 13446，锁定样本、组、顺序、类别和图校验。清单 SHA256 为 b8e9b0810471d0c2b52033488fab640625c3731315afd5d2add1571bd2518827。输入绑定 0bdf5ec78b2a53dea26b8224c29dfa8d4923b6f9f263fa173291a04125bf58bb。验证索引 bb30fba369f2994325bd67561ef41987b27486a3a915cda0be08b4ba1eec99cb。只按 train 与 val 条目加载。测试图、标签、预测封存。
- 40 轮，训练批量 512，不丢尾批，每臂 8440 步，验证批量 256。按同一排列逐批五臂配对。Adam，学习率 0.001，betas 0.9/0.999，eps 1e-8，权重衰减 0，平均 NLL。无辅助损失、增广、预训练、动态预算、自动加种子。关闭 TF32，CUDA 确定性为 warn_only，散射可能有细微浮点差异。
- **主终点为固定末轮**，主比较 Pair 对 Row，另对 Add、Uniform、M2，附其余三臂对 M2。第 0 轮只查同起点。独立报告各臂 1 至 40 轮验证 Macro-F1 最高且并列取最早的一轮及最后 10 轮稳定性。报告正确修复、退步、错类切换、NLL、逐类、单包、双包、载荷、方向、未重复模板、10/20 包贡献及删除敏感性。2000 次按 group_id 成组配对重采样，固定 42，报告 95% 描述区间，不覆盖种子和选模不确定性。以百分点计差。历史门槛及基准不变。

## 同权机制证据与解释

在最佳与末轮重载权重、重读验证图。只在新增路径入口干预，固定接收流 i 的原融合、门控、分类头及 BN。按相同协议向量、包数、逐包方向和三长度、载荷可用性，跨组、异载荷直方图模板，依照既有 partners 的固定顺序选 j。配对不用标签、预测或学习表示，可复用，报告供体数、分层数、混合标签层、层等权和逐层删除敏感性。无匹配者索引为自身，排除于错配估计。这里替换已编码的分支，无法分离原始输入或保证反事实在分布内。

每个新增臂保存真实 ii、关闭 off、错 Packet 的 ij、错 Flow 的 ji、双换 jj 和可加参照 $R_{ij}+R_{ji}-R_{jj}$ 的预测和逐行 NLL。Pair 另切换为 Row 和 Uniform。用 $s=-\mathrm{NLL}$ 报告 $s_{ii}-s_{off}$、$s_{ii}-s_{ij}$、$s_{ii}-s_{ji}$、四角 $s_{ii}-s_{ij}-s_{ji}+s_{jj}$ 及相对可加参照的增量。比较 $R_{ii}-R_{ij}-R_{ji}+R_{jj}$ 的范数与 Add 零差分，并记录原消息、残差、门控偏离均匀程度和概率变化。非线性分类器本身能产生非零分数四角差，额外以接收侧原始 z 处真类 log 概率的局部导数乘残差四角差，辅助分离其影响。可加参照也可能超出训练分布。只将匹配层统计用于机制解释。

1. 结构依据需要边际恒等式、可加退化、真实图梯度和非零的写入四角差。梯度或幅度单独不足。
2. 使用依据要求末轮 Pair 开启相对关闭全体验证平均 NLL 改善，匹配层上真实相对错 Packet 及可加参照的平均 NLL 均改善。报告反例和层等权反转。支持不足或不同权比较不能证明对应价值。
3. 进入多种子复核的筛选信号预定为末轮 Pair 对四个对照 Macro-F1 全部为正，末十轮均值优于 Row 及 Add，同时满足使用依据。若只胜 M2 或 Uniform 持平，分别限制容量或自适应归因。未达标保留局部证据，禁用择优换臂、按最佳轮翻案或声称已确立核心创新。此轮只筛选，不自动追加任务。

## 运行与审计

启动器校验代码父提交和基线，隔离导出，独立会话运行并持有互斥锁。服务器 tmp/paired_fusion_v1.log 记录进度。相同命令重启，从最近完整配对事务恢复模型、优化器、随机状态、顺序和游标。完成后按白名单同步匿名证据、配置、摘要、报告与计算审计至 codex/server-outputs。读回计算提交复算，再上传 publication/github_audit.json 并读回最终提交。可捕获异常或中断自动归档故障类别和恢复位置。网络故障保留待同步记录。断电与 SIGKILL 只能重启恢复。原始图、权重、私有键、环境路径和认证信息不进入结果。只在服务器手动启动，避免与其他 GPU 任务争用。
