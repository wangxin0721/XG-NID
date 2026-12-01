# 报文节点级时序编码：P0–P3，首轮50轮

结束 Flow 调制路线。本轮只在 Packet 第一层与第二层图卷积之间加入节点残差，不同时调整原模型或新增其他交互机制。

源模型仍是验证选出的 seed42 Ordered（epoch191），C 编码器源 checkpoint 为 epoch48。固定权重来源沿用 `configs/conditional_complement_v1.json` 中的 SHA256 清单及 `b6ca40cfb1abef54c669bdcf932ce95bdd272a66` 来源锁；不继承 S1–S3 或 R1–R3 训练后的参数。前一轮 [R1–R3结果](https://github.com/wangxin0721/XG-NID/blob/fea7736f27592b05ace74692fae251149b7bd51a/outputs/node_training_diagnostic_v1/summary.json) 未达到投入门槛，不继续降低学习率或延长该版调制训练。

TCN 是已有序列建模工具，本实验借鉴 [Bai、Kolter、Koltun 的卷积序列建模研究](https://arxiv.org/abs/1803.01271)。待验证点是报文节点、真实连续片段与后续异构图消息传递的衔接，不把 TCN 本身或未验证的收益写为贡献。

## 固定结构及参数匹配

| 组别 | 新增模块 | 更新原参数 |
|---|---|---|
| P0 | 无；固定 Ordered | 否 |
| P1 | 等参纯节点 MLP 残差 | 否 |
| P2 | 有效顺序的因果时序残差 | 否 |
| P3 | 相同结构，内部过去邻居对应打乱 | 否 |

P2、P3 为 `64→16→16→64`：第一层 Conv1d kernel3/dilation1，第二层 kernel3/dilation2，层间及第二层后 ReLU，最后逐节点16→64线性投影。两层因果卷积的最大感受野为7个节点。无 Flow 条件、蒸馏、类别加权、新门控、dropout或新BN。最后投影权重/偏置均为0，epoch0为恒等残差。

为支持缺口边界和P3内部映射，代码用显式邻居gather与线性运算执行稀疏因果卷积；独立测试验证P2与对每段分别左填充的标准Conv1d完全对应（浮点容差内）。不向有效报文序列中插入真实零节点，也不让填充成为有效邻居。

三组新增参数均为 **4,960**：`64*16*3+16=3088`，`16*16*3+16=784`，`16*64+64=1088`。全部初始张量逐元素相同，均由CPU seed42初始化后移动设备。

P1将同样的两组卷积核张量展开成纯节点 `64→48→16→64` MLP；第一层16个偏置在三个16维组上共享，之后是同样的16个中间偏置和64个输出偏置。它不读取任何邻居。所有参数均参与有效计算，没有未使用的占位参数；这也使P1与P2/P3不仅参数数目相同，初始张量也相同。P1作为增容对照不要求隐藏层宽度与TCN相同，TCN本体两层均为16通道。

## 连续片段和因果掩码

1. 在CPU上调用既有 `chronological_edges()`，复用原有有效性判定：同流、索引真实相邻、唯一有效正向链、方向/载荷/时间字段合法。随后才执行PyG原地CUDA转移，避免旧的CPU NumPy错误。
2. 每条有效 `i→i+1` 链连接两个节点；没有有效入链的位置开始新片段。每个Packet节点恰好归入一段，包含单节点段。重复链、无效元数据、缺失边、跨流边都不会补成新时序链。
3. 检查片段导出的有效链数与旧接口相等，并用真实 `dst[k]==src[k+1]` 及同流关系核对连续两步数量。不能以“有效链总数≥2”当作连续片段。
4. P1/P2/P3共享输出资格掩码：本节点在同一片段中至少有一个有效前驱，才应用残差。每段第一个节点及单节点段保持原表示；其隐藏表示仍可作为本段后来节点的因果上下文。原 cross-layer 第一层旁路使用未改动的节点，第二层GNN使用残差后的节点。

覆盖报告保存逐流的全部片段长度、精确长度直方图、真实连续两步数量，以及按类别统计的资格节点与打乱率。分类输出是流级的，因此验证分组以**该流最长连续片段**分为 `1`、`2`、`3–4`、`5–6`、`7+`；定义明确且互斥。另按“实际有打乱／有上下文但无法打乱／无上下文”分组。精确长度直方图仍统计该流内所有片段，不只统计最长片段。

## P3到底打乱什么

- 每层原始槽位依次为 `[t-2d,t-d,t]`，d分别为1、2；保留原来的有效掩码和padding位置，中心槽位始终为当前节点自己。
- 只给有效的非中心槽位重新分配来源；在**同一真实片段、严格早于目标节点**的过去节点中无放回抽取，保持有效邻居数量与来源互异性。节点身份、原图边和边属性、后续query读出、Ordered及门控逻辑均不改。
- 使用由 `shuffle_seed=42、sample_id、段在流内的起点、层dilation` 派生的局部RandomState。映射固定，不随epoch、批次顺序、批次偏移或进程全局RNG改变。
- 若随机抽取恰好等于原对应且存在其他合法对应，则确定性旋转到另一对应；这保证“实际打乱”有可核对的含义。只有唯一过去节点的情况不能有效打乱，保留原对应；长度2片段单独统计。长度1没有有效上下文。
- 分母同时给出全部节点和有有效前驱的资格节点；记录每层变化槽位、实际变化目标节点、不可打乱的资格节点、映射SHA256。来源映射变化不等于数值特征一定变化，两者不混为一谈。

这是一组**因果随机过去邻域对照**：数量和边界匹配，但时间距离分布不匹配。P2−P3可以支持有效顺序局部邻域相对于该随机过去邻域的作用，不能进一步宣称已控制时间距离或证明因果机制。若训练集完全没有可实际打乱的节点，预检停止并保留覆盖报告，不启动无效P3对照。

## 冻结、预算与选择

原Flow/Packet编码器、BN参数及统计、cross-layer、query读出、Ordered读出、投影和门控融合全部冻结。只有新增模块进入独立Adam；第二层GNN与后续读出虽然不更新权重，仍保留输入梯度路径。只有冻结Flow上下文编码可在no_grad中执行，不包住Packet后半段。

正式设置：seed42，原划分，训练107,621条、验证13,446条，batch512；每轮211次更新，P1–P3各50轮/10,550次，共31,650次。lr=1e-4，Adam betas=(0.9,0.999)、eps=1e-8、weight_decay=0，普通八类NLL。每轮完整验证，包含epoch0，Macro-F1同分保留最早轮；不早停、不追加200轮。

第0轮完整回放P0–P3的验证样本身份、标签和锁定Ordered预测。小样本log probability采用atol/rtol=1e-5容差，同时要求预测逐样本相同；CUDA下有梯度路径和无梯度路径可有末位浮点差，不把它误当作源模型变化。

正式训练前，对每类选择一个尽可能有可打乱上下文的图，作两步可丢弃梯度探测；检查原权重/BN不变、新投影首步梯度及后续上游梯度、真实参数变化、训练/eval计算一致性。探测副本及其更新全部丢弃，RNG恢复；这些预检更新不计入正式31,650次更新账本。

每个完整配对batch才原子提交所有模型、各自Adam、Python/NumPy/Torch/CUDA RNG、采样顺序/游标、损失账本、最佳记录。半批失败不能提交；恢复到上一完整事务。固定P3映射由样本/片段局部种子重建，无需消耗或恢复共享RNG。

## 投入规则

P2分别比较P0、P1、P3各自按完整验证Macro-F1选择的最佳模型，不能为通过门槛而另选某个类别表现更好的epoch。

| 阶段 | Macro-F1提升要求 | 类别保护 |
|---|---|---|
| 50轮筛选 | P2−P0、P2−P1、P2−P3均≥0.05个百分点 | P2相对P0的WebBased、Recon、Spoofing、BruteForce F1各下降≤0.30个百分点 |
| 计划中的100轮末 | P2−P0、P2−P1均≥0.10个百分点；P2−P3≥0.05个百分点 | 同上 |

当前交付只运行50轮筛选及发布/审计。达到50轮门槛才具备三组**共同**延长到100轮的资格；延长需另行启动并继承本轮各自模型、Adam、RNG和采样位置，不从头重训择高。本次不自动延长，不自动开43/44，不访问测试集。100轮投入条件已在配置与判定函数中锁定，但本启动入口不接受任意epoch覆盖。

解释范围：P2胜过P1和P3才支持额外时序作用；P2/P3接近且都提升只支持上下文混合；三组无提升则结束这一版，不围绕同一结构扩大搜索。资源门槛不是统计显著性，单版负结果不代表所有时序编码永久无效。

## 逐轮输出和独立核验

除训练在线NLL，还保留上轮已固定的类别均衡训练诊断子集：每类64条、共512条，按 `sha256(420064:sample_id)` 事前确定，整轮正式训练数据及其分布不变。逐轮验证NLL与固定训练NLL均在eval模式计算。该512条子集不是原分布训练风险的无偏估计。

输出目录 `outputs/packet_temporal_specialization_v1/`：

- `coverage/train.jsonl.gz`、`coverage/val.jsonl.gz`、对应summary：每流片段和P3实际映射覆盖；预扫描缓存绑定来源及样本身份哈希。
- `observations/epoch_0`至`epoch_50`：完整验证和固定训练子集预测/真实类别log probability；八类指标、片段/打乱分组、原正确样本退步及原错误样本修复、参数变化。
- `P1/P2/P3`：epoch0、最佳、末轮完整权重；`recovery.pt`为所有组恢复权威，组内`last.pt`仅代表最后完整轮视图。
- `summary.json`、`report.md`、`selected_validation.jsonl.gz`、`changes/`：最佳权重原图回放、逐类/分组指标及全部修复/退步/错误间变化样本；`history.json`保留全部验证轨迹。
- `publication/`：日志、训练和上传退出码、精确GitHub提交读回审计收据。该目录不计入计算产物封印，避免日志关闭破坏封印。

启动器在正常完成、可捕获异常、SIGINT/SIGTERM后选择性上传本目录至 `codex/server-outputs`，沿用Git LFS；旧实验目录保留。SIGKILL或断电无法执行finally，只能依赖上一完整事务恢复。

成功上传后，审计器读取精确Git提交的Git/LFS实际字节：从片段长度和局部种子重建映射、覆盖率和分组；逐轮复算NLL、完整指标、变化样本、选择轮、采样预算和投入门槛。另读取已锁定的seed42原始C/Ordered检查点，以及本轮三组epoch0/最佳/末轮权重，独立核对全部原参数/BN和新增模块参数变化。这里不声称重放每个历史epoch的原图；最佳模型原图回放由服务器运行器完成。审计关闭后再次上传收据，上传失败和训练失败分别记录。

## 服务器运行

保持原wx环境，不升级依赖。替换CODE_SHA为交付的完整SHA：

```bash
conda activate wx
set -o pipefail
xgnid_repo='/home/nzxn/下载/WX/load/XG-NID'
cd "$xgnid_repo" || exit 1
git fetch --no-tags origin codex/packet-temporal-specialization-v1 || exit 1
xgnid_revision='CODE_SHA'
git show "$xgnid_revision":scripts/launch_packet_temporal_specialization.sh \
  | bash -s -- "$xgnid_repo" "$xgnid_revision"
tail -F "$xgnid_repo/outputs/packet_temporal_specialization_v1/publication/training.log"
```

启动脚本按SHA前12位后缀创建独立工作树，已有源树或旧结果不覆盖；同一命令为真正续训。若先只做片段统计，给bash命令末尾加 `--coverage-only`；只做来源锁加 `--lock-only`；覆盖统计及梯度/完整epoch0探测加 `--probe-only`。随后去掉该选项即可正式跑50轮，协议不变。原图根目录需覆盖时加 `--data-root '/真实图目录'`。

旧提交 `b6c726be4290` 在覆盖统计结束后，将 CUDA 参数与 CPU 快照传给 `torch.equal`，导致初始化等价检查失败。修复后在 CPU 上完成比较，再把新模块移至目标设备。[旧失败记录](https://github.com/wangxin0721/XG-NID/blob/976249e58f827183ddd5465ea928caf7273bef13/outputs/packet_temporal_specialization_v1/failure.json)

从这次故障恢复时，等待旧启动器完成上传，按上面命令指定修复提交即可。运行器保存旧锁、故障和覆盖收据到 `previous_attempts/b6c726be4290/`。确认拓扑代码、来源、图目录、样本清单和覆盖文件哈希后，直接复用 train、val 的覆盖文件。看到 `reused_preflight_coverage_train` 和 `reused_preflight_coverage_val` 表示复用成功。随后从初始化等价检查继续。旧提交仅在确认故障发生于优化器更新前、且未留下训练检查点时才切换。修复后的正式训练由原有恢复机制保存更新进度。

查看完成情况：

```bash
cat "$xgnid_repo/outputs/packet_temporal_specialization_v1/status.json"
cat "$xgnid_repo/outputs/packet_temporal_specialization_v1/publication/training_exit.json"
tail -n 30 "$xgnid_repo/tmp/packet_temporal_specialization_v1.launcher.log"
```

仅`completed`表示计算完成；还需启动器上传成功、审计passed。最小结果文件为`report.md`、`summary.json`、`coverage/val_summary.json`、`final_verification.json`和`publication/*_github_audit.json`；逐样本诊断及权重均已自动归档，无需为查看报告手动下载全部权重。
