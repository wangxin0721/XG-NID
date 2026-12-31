# 第四阶段 · 局部状态如何改变相邻报文转移的解释

独立分支 `codex/state-transition-s42-v1`，基于 `4f0d09c0cd6d08c8ed846aef2ca734c87ebf2f3e`。先提交此方案，再提交实现。仅预注册 seed42 筛选。此处没有第四阶段实测成绩。当前不启动服务器任务。

## 研究问题和已有反证

固定两端表示的差，改变局部水平，模型对这段变化的响应能否随之转向？这种限制能否胜过普通非线性拼接和分开加工？全流条件能否替代局部条件？

以下均为既有验证记录，训练策略彼此不同，仅用于排除重复探索。

* [DPTI](https://github.com/wangxin0721/XG-NID/blob/4e25186bde9f309b0e6dd9b02df9fa586be06754/outputs/dpti_screen_v1/report.md) 各臂均选回第 0 轮。[Flow 条件转移](https://github.com/wangxin0721/XG-NID/blob/4e25186bde9f309b0e6dd9b02df9fa586be06754/outputs/flow_transition_screen_v1/report.md) 最佳轮 F3−F2 为 0，F3−F4 为 −0.013896 个百分点。放弃冻结主干后给转移加方向或 Flow 调制的路线。
* [连续配对](https://github.com/wangxin0721/XG-NID/blob/4e25186bde9f309b0e6dd9b02df9fa586be06754/outputs/transition_pair_shuffle_s42_v1/report.md) 最佳轮真实配对比重排高 0.044451 个百分点，未过原门槛。保留原连续性定义，本轮不改左右边配对。
* [多尺度](https://github.com/wangxin0721/XG-NID/blob/4e25186bde9f309b0e6dd9b02df9fa586be06754/outputs/scales_joint_v1/report.md) S2−M2 末轮三种子均值 −0.25368 个百分点，0/3 正差。[AddPair](https://github.com/wangxin0721/XG-NID/blob/4e25186bde9f309b0e6dd9b02df9fa586be06754/outputs/add_pair_s42_v1/report.md) 机制探针响应但独立分类判据失败。故不扩充窗口、不改融合头，机制与分类分别判定。

## 文献核查

通过会议论文集、期刊页面和论文原文核对题名和方法。跨领域文献仅支持设计动机，数据集和成绩不可横比。

|正式记录或原文|已覆盖的思想|本阶段限定的不同点|
|---|---|---|
|[Brockschmidt, GNN-FiLM, ICML 2020](https://proceedings.mlr.press/v119/brockschmidt20a.html)|目标节点条件化入边消息，逐通道仿射调制|用两端对称状态决定有符号差分的成对通道旋转，约束该分量的范数和方向反转性质|
|[Bodnar 等, Neural Sheaf Diffusion, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/75c45fca2aa416ada062b26cc4fb7641-Abstract-Conference.html)|从节点表示学习边上的映射，包含正交限制映射|不构造层丛拉普拉斯或扩散，专门约束读出前的差分分量。正交变换本身已有先例|
|[Su 等, RoFormer](https://arxiv.org/abs/2104.09864)|通过旋转编码注意力中的位置关系|角度来自内容状态，作用于转移值，位置不进入角度|
|[Wang 等, TDN, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_TDN_Temporal_Difference_Networks_for_Efficient_Action_Recognition_CVPR_2021_paper.html)|视频局部相邻差分和跨片段长程差分|保留已有一步与连续两步通路，检验同一变化的局部条件依赖|
|[Zheng 等, How Framelets Enhance Graph Neural Networks, ICML 2021](https://proceedings.mlr.press/v139/zheng21c.html)|多尺度图信号分解及不同频带处理|这里只在有效时间边上构造中点与差分，无频带分解或重建贡献|
|[MIETT, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/33748)|包内与包间注意力，报文相对位置预训练|直接使用相邻边的有符号差分，无新预训练任务|
|[TB-Graph, CMC 2025](https://www.techscience.com/cmc/v82n2/59498/html)|以突发为节点、三种突发关系边及关系位置编码|不引入突发或新图关系，只改已存在的时间边值|
|[XG-NID, Expert Systems with Applications](https://www.sciencedirect.com/science/article/pii/S0957417425017105) 和 [XMF-GNN, Neurocomputing](https://www.sciencedirect.com/science/article/pii/S0925231225019575)|流与包的异构图建模、跨模态融合|控制同一项目 Ordered 主干和 D32 融合，比较池化前局部边条件。B0 不等同原论文成绩|

可主张的候选贡献限于该任务中的约束形式、插入位置与隔离条件来源的验证方案。不能声称首次使用差分、正交变换、局部条件或多尺度，也不能凭检索断言全球首创。

## 代码逐层核对

1. [建图与打包](../scripts/directional_joint_data.py)、[编码器](../src/xgnid/attention_operator_pair.py) 在同一异构图上使用两个独立的两层 GAT。Flow 为 82 维，Packet 输入为 1500 维载荷表示，Flow↔Packet 两类边均有 4 维属性，Packet→Packet 有 1 维属性。图传播可带入流、邻包与方向等信息。局部输入对象中的直方图没有在 M0 另作分支。载荷缺失不等于隐藏状态为零。
2. [JointOrdered 的 M0](../src/xgnid/directional_joint.py) 用 Flow 分支均值查询第二层包节点，和第一层包节点均值拼合，经 128→64 映射得到基础包向量。Ordered 另用第二层包节点的流内均值作 query。两条查询路径不能混写。
3. [时间边](../scripts/run_packet_transition_readout.py) 只保留同流、唯一、元数据有效的正向相邻边，按源位置排列。对 64 维第二层表示 $h_i,h_j$，输入为 $[h_j-h_i,\mathrm{onehot}(2b_i+b_j),\log(1+\Delta t),\log(1+L_j)-\log(1+L_i)]$ 共 70 维。$b$ 为方向，$L$ 为载荷长度。正式数据另核对整条链完整。
4. [Ordered](../src/xgnid/ordered_transition_readout.py) 第 71 列只标记同流且前边终点就是后边起点。一步值 $e=\mathrm{GELU}(W_e x+b_e)$ 为 16 维。连续两步用 $\mathrm{GELU}(W_c[e_{ij};e_{jk}]+b_c)$。两种尺度分别与查询做缩放点积（除以 4）和流内 softmax，均存在时各占一半。无连续对时仅一步，无边时转移增量为零。16→64 零初始化输出加回基础包向量，送入 D32。
5. 完整有序链给出全部差分及均值时可恢复各节点，实际压缩池化未必可逆。$s=(h_i+h_j)/2,d=h_j-h_i$ 给出 $h_i=s-d/2,h_j=s+d/2$。原路径已隐含状态，新增中点只改变信息的使用方式。这里的局部指边上取样位置，GAT 节点已含上下文，不能解释为纯局部原始字节。

## 结构与可证伪假设

```mermaid
flowchart LR
  H[第二层相邻包] --> S[中点 s]
  H --> D[有符号差分 d]
  S --> U[状态投影 u]
  U --> A[8 个角度]
  D --> V[差分投影 v]
  A --> R[旋转 v]
  V --> R
  U --> W[相加并线性写回]
  R --> W
  D --> E[原边编码和元数据]
  E --> Z[增强边值]
  W --> Z
  Z --> O[一步池化]
  Z --> C[共享中间包的连续两步池化]
  O --> F[原尺度合并和 D32]
  C --> F
```

令 $N(x)=x/\sqrt{\mathrm{mean}(x^2)+10^{-6}}$，$p=W_sN(s),q=W_dN(d),u=\tanh p,v=\tanh q$。两个投影均为无偏置 64→16。令 $a$ 为角度来源的状态编码，$\theta_k=\pi(a_k-a_{k+8})/8,\ k=1,\ldots,8$。每个平面上

$$
\begin{pmatrix}v'_k\\v'_{k+8}\end{pmatrix} =
\begin{pmatrix}\cos\theta_k&-\sin\theta_k\\\sin\theta_k&\cos\theta_k\end{pmatrix}
\begin{pmatrix}v_k\\v_{k+8}\end{pmatrix},\qquad
\tilde e=e+W_o z.
$$

$W_o$ 为无偏置 16→16，零初始化，作用在原边 GELU 后，进入两种池化前。角度界为 $\pm\pi/4$。保持范数仅指 $v\mapsto Rv$，不保证整个写回等范数。固定状态时旋转分量关于差分为奇函数，差分为零时该项严格为零。对两状态、两差分取矩形混合差，B3 的 $z$ 恒为零混合差，B4 为 $(R_1-R_2)(v_1-v_2)/\sqrt2$，可以非零。例，某平面 $v=(1,0)$ 转过正负 $\pi/6$ 时第二坐标一正一负。B2 也能产生非线性交互，B3 后续读出仍能交互，所以只把此性质归于新增写回前的表示。

|编号|训练时的 z 或冻结干预|新增参与优化参数|
|---|---|---:|
|B0|直接使用原 JointOrdered M0|0|
|B1|$u$，仅新增状态支路，保留基线差分|1280|
|B2|$\tanh(p+q)$，等价于对 $[N(s);N(d)]$ 作一个无偏置线性层再激活|2304|
|B3|$(u+v)/\sqrt2$，两路独立投影激活|2304|
|B4|$(u+R(u)v)/\sqrt2$，局部条件|2304|
|B5|冻结 B4，仅错配旋转角度，原状态加项保持不变|不训练|
|B6|同 B4，只有角度改用 $a=\tanh(W_sN(\bar h_{\rm flow}))$|2304|

B1 保留未调用的差分矩阵以对齐初始化，存储增量为 2304。B6 保留局部加项以隔离角度来源。双包流的 $\bar h=s$，只有一条边，注意力恒为 1，仍可改变值。不能用双包流证明局部优于全流。没有 Z2、Pair、输出集成或新增损失。

## 预先锁定的执行与判据

* 固定原 grouped input v1，训练 107621、验证 13446。仅加载 train 和 val，校验既有划分清单哈希，不装载测试图、不评估测试。manifest `b8e9b0810471d0c2b52033488fab640625c3731315afd5d2add1571bd2518827`，输入绑定 `0bdf5ec78b2a53dea26b8224c29dfa8d4923b6f9f263fa173291a04125bf58bb`，验证索引 `bb30fba369f2994325bd67561ef41987b27486a3a915cda0be08b4ba1eec99cb`，沿用 [既有结构指纹](../scripts/run_pair_confirmation.py)。
* 仅 seed42，从头联合训练 B0、B1、B2、B3、B4、B6。共享参数同初始值，新增路径同初始化，零轮输出相同。每轮同一排列、同一批次，BN 训练。Adam，学习率 0.001，betas 0.9/0.999，eps 1e−8，零权重衰减，foreach 关闭，平均 NLL，TF32 关闭，确定性警告模式。训练批 512，验证批 256。每臂 150 轮 × 211 更新，共 189900 次。禁止提前选臂。恢复须匹配代码、优化器、BN、随机状态、排列和游标。中断回到最近完整配对检查点。
* **分类判据**以末轮验证八类 Macro-F1 为主。B4−B0、B4−B2、B4−B3 必须各自末轮与 121–150 轮均差都严格为正。另报 B1、B6、各臂零轮及 1–150 轮最佳（同分取最早），不以最佳替换末轮。配对验证组 bootstrap 2000 次，种子 42，共用整组抽样，报告双侧百分位 95% 区间。三个末轮下界均大于零另标强分类证据。区间仅反映给定训练的验证组不确定性，无多重比较校正。
* **冻结干预**在 B4 末轮和最佳轮分别重载，固定所有接收方节点、差分、元数据、连续标记、查询、加项、权重与 BN。只替换角度。B5 跨流按 [原匹配](../scripts/evidence_scale_match.py) 同协议、同逐包方向和长度布局、同载荷可用性，异组且内容模板不同，取相同边序号。匹配禁止看标签或分数，无匹配时保持原样且排除出该效应分母。另将同流角度循环左移一边（至少三包）、角度清零（恒等旋转）、角度改全流均值。后两项对应冻结参数下的 B3/B6 公式，不代替独立训练。所有重放仅在验证集，禁止做训练增强。
* **条件使用判据**在末轮分别对有边流的恒等旋转、跨流匹配有边流的 B5、至少三包流的循环错配，要求均有可测写回变化和预测分布变化（每项至少一流最大绝对变化超过 $10^{-6}$），且三项平均 NLL 损伤均严格为正。分母为空按未通过。**局部优势判据**另要求至少三包流上 B4 相对独训 B6 的末轮 Macro-F1 更高，且冻结改全流角度使该层平均 NLL 严格上升并有可测响应。错配可造成分布偏移，不能据此断言因果。
* **晋级**仅当三类判据全部满足才建议另立多种子确认。任一未满足分别报告结构、使用和分类边界，不补跑、不访问测试、不自动晋级。不给 0.05 个百分点设置新的通用门槛。报告各类 F1 和 WebBased↔Recon 双向混淆，修复、退步，覆盖数、双包、十包、二十包、其余长度、无/部分/全载荷及长度交叉，空层不报收益。分层沿用固定八类分母，并列真实类别支持和错误数，避免缺类层误读。
* 仅用户确认空卡后手动启动，启动器不抢卡、不排队。沿用独立目录、锁、可捕获异常与中断状态同步、正常结果提交和 GitHub 回读复算。发布匿名预测、结构标记和统计证据，模型和可恢复张量保留服务器。预注册时尚未验证服务器环境或完成正式实验。
