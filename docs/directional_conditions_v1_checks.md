# 第二十一阶段检查记录与读表说明

[锁定协议](directional_conditions_v1.md) 的提交为 `ea72ec40057a4cf0572b355b07ec3b2638cbb433`。启动器限制源码的父提交为上述协议，祖父提交为第二十阶段源码。服务器需保留原项目中的 `tmp/directional_replication_v1-e6550a70d7b95e1a9dbe7abcdf7b4ee8720e4b0a/seed*/models/` 和原验证图。任务缺少权重时停止并记录失败阶段，不会补训。

## 已完成的本地检查

* 对 GitHub 读回的第二十阶段 27 件结果运行原审计，逐字节重建收据，核对三个种子的最佳轮、末轮和 24 个预测摘要。另用本阶段逐流公式分解旧预测，求和得到下表。表内是**第二十阶段已知差值**，单位为 Macro-F1 百分点。
* 在 Windows、Python 3.10、PyTorch 2.3.1 CPU、PyG 2.5.3 下运行 19 项检查。使用合成图和临时未训练权重，验证 1–20 包、全空与全非空、相对分组不变、可用性约束、真实查询固定、16 次替换与完整前向一致、冻结状态、错误绑定、损坏批次单独恢复和匿名复算。
* 手算类别 F1 对照、错类互换、稀疏及无共同支持、共同抽次等流权重、整组展开抽样均通过。另以 13,446 行、13,444 组的合成表跑通全尺寸 2,000 次抽样和完整报表。合成样本不作为结果。
* Bash 语法检查通过。隔离本地 Git 仓库仅允许 file 协议，模拟中断后核对失败收据、重入、计算与最终收据的两次发布和读回、已完成重入及防重锁。该测试用合成产物替代正式服务器输入。
* 未在本地载入原始数据、服务器权重或运行训练。原验证图、CUDA 复现、机制效应与真实结果发布须由用户启动后核验。

|旧终点|种子均值|M4−M2|M4−R|M4−M0|
|---|---|---:|---:|---:|
|最佳|42/43/44|−0.095518|+0.036076|−0.022660|
|最佳|43/44|−0.189226|−0.005292|−0.058325|
|末轮|42/43/44|−0.210268|−0.076703|−0.184902|
|末轮|43/44|−0.209375|−0.099901|−0.149246|

## 可复核的输出

* `config.json` 绑定来源、固定协议、环境与置换摘要。`reference.npz` 只带已发布的第二十阶段收据、配置、匿名行表、原实变标志、三份检查和三份冻结对照。读取时用 `numpy.load(..., allow_pickle=False)`，按键取回字节，不解包为目录。
* `index.npz` 中 n0、filled0、switches 分别是方向 0 包数、其中非空包数、方向切换次数。changed 的前 8 列是自由置换，后 8 列是受限置换。每列均相对原生分组判断，整流翻转视为相同。
* 六份 `evidence/seed{seed}_{tag}.npz` 中 pred 和 nll 为 N×20 的类别编号与真实类损失，列序见配置。dm 和 dp 是 N×16 的消息与概率变化标志。旧 swap、global、R-true 沿用旧冻结回放中共享同一主干的成对记录。
* `summary.json` 中 endpoints 分 best、last。各 pairs 中 42、43、44、mean、mean43_44 均为配对后汇总。正值表示左项相对右项有益。conditional 的每个二元数组依次为准确率差百分点和 NLL 收益。agreement 的 sign 为各种子净正确数中出现的非零方向，另保留逐种子数值和逐行三种子一致或反转计数。
* responses 的双列顺序为自由、受限。any_draw_rows 为至少一次响应的行数，draw_rates 以全部抽取为分母。common_free_keep_acc_pp_nll 前两数是原生减两种替换的准确率百分点，后两数为两种替换减原生的 NLL，均只使用两者同时实变的流内配对抽次。
* `panels.json.gz` 保存完整边际和互斥交叉表。grid_by_true 的下标为 8 × 格序号 + 真实类序号，从 0 开始。true 表按真实流归因，class_credit_pp 按受影响的 F1 类别归因。两种分解各自闭合，不相加。
* `audit.json` 属于计算产物。只有同目录 `publication/github_audit.json` 绑定计算提交且两次读回一致，日志出现 `Verified GitHub result commit` 才表示发布验证完成。异常产生独立的失败目录。保留 tmp 与 outputs，使用原命令恢复。

## 本地复查

在已安装依赖、Git LFS 的隔离环境运行。不会连接服务器。

```bash
bash -n scripts/launch_directional_conditions.sh
PYTHONPATH=src:scripts XGNID_LOCAL_GIT_TEST=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest -v test_directional_conditions test_directional_replication.Control test_directional_joint.Model
```
