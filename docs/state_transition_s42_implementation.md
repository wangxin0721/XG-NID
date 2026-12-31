# 第四阶段实现说明

[预注册方案、公式、结构图和判据](state_transition_s42_v1.md) 随协议提交 `c396041fad44b409b31a13ab932b48809d2e548b` 锁定。本页补充近邻工作、运行和复核细节，不改变训练或晋级判据。

## 最接近的入侵检测与流量分类工作

[Li 等，Interaction matters，Applied Soft Computing 155 (2024) 111423](https://doi.org/10.1016/j.asoc.2024.111423) 的[出版方摘要](https://www.sciencedirect.com/science/article/pii/S1568494624001972) 已明确把交互动作的转移状态和交互状态分别表示在图边与顶点上。因此，“用状态或相邻报文交互描述流量”不能作为独立创新。该文的公开摘要没有提供本方案的等参比较和固定差分错配证据。这里不据摘要推断其全部实现细节。

更窄的问题是，在已有 Ordered 保留流级和节点上下文后，能否以边上对称状态控制有符号变化的方向，且这种依赖不能被普通联合映射、独立加工或全流条件替代。与 [GNN-FiLM](https://proceedings.mlr.press/v119/brockschmidt20a.html) 的逐通道调制、[Neural Sheaf Diffusion](https://proceedings.neurips.cc/paper_files/paper/2022/hash/75c45fca2aa416ada062b26cc4fb7641-Abstract-Conference.html) 的正交限制映射都有联系。与 [MIETT 原文](https://ojs.aaai.org/index.php/AAAI/article/download/33748/35903) 的报文层交互、[TDN 原文](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_TDN_Temporal_Difference_Networks_for_Efficient_Action_Recognition_CVPR_2021_paper.pdf) 的不同时间尺度差分分开讨论。此处高低尺度沿用原读出，未重新发明多尺度结构。

## 实现和可复核边界

|位置|复核内容|
|---|---|
|[模型](../src/xgnid/state_transition.py) 和 [Ordered](../src/xgnid/ordered_transition_readout.py)|B0 直接构造 M0。B1 至 B4、B6 共用原图编码与融合结构，只给原读出增加可选的边值残差接口。旋转为八组二维运算，无额外可学习角度层|
|[配对训练和重放](../scripts/state_transition_replay.py)|前 3 个批次核对梯度和 Adam 状态。按普通验证顺序预存角度输入，第二遍只换角度，跨批供体按全局验证索引定位。报告用同一流的最大写回变化和最大类别概率变化共同超过阈值的数量|
|[复算](../scripts/state_transition_report.py)|从逐轮预测、分组、结构表、端点对数概率和写回变化复核。B5 分母为跨流匹配成功且有边的接收方数，供体可复用。载荷层用图内非空包数划分，非空不代表载荷一定含有攻击语义|
|[启动入口](../scripts/run_state_transition_s42.py) 和 [测试](../scripts/test_state_transition_s42.py)|同一轮内按臂顺序使用同一批图，防止数据顺序不同。重放检验不重新拟合。自动复算依赖发布的匿名证据，重建隐藏状态仍需服务器私有检查点和原图|

B0 存储 864696 个参数，其余训练臂各 867000。以进入 Adam 状态的张量计，B0 为 838520，B1 为 839800，B2、B3、B4 和 B6 均为 840824。张量被优化不意味着所有分量在每一批均有非零梯度。基线和新增投影都从零输出开始，初轮一致只说明起点对齐。

## 操作

[启动器](../scripts/launch_state_transition_s42.sh) 只接受完整实现提交号，校验其父提交和共同基线，使用 git archive 导出版本，不切换服务器工作树。仅待用户确认设备空闲后，才在服务器仓库根目录的 wx 环境手动运行。以下命令使用远端独立分支当前提交，正式复现优先使用交付消息里的固定提交号。

```bash
git fetch --no-tags origin codex/state-transition-s42-v1 &&
rev=$(git rev-parse FETCH_HEAD) &&
read -rp 'Confirmed idle GPU index: ' gpu &&
git show "$rev:scripts/launch_state_transition_s42.sh" | bash -s -- "$PWD" "$rev" --idle-gpu "$gpu"
```

禁止选择仍在执行其他阶段的设备。启动器不扫描或抢占其他卡。NVML 可用时指定卡已有计算进程即退出。NVML 不可用时默认退出，只有用户从其他渠道独立确认空闲后才可将 `XGNID_CONFIRMED_IDLE_GPU` 显式设置为同一 CUDA 索引。无 NVML 时不提供占用保证。

* 日志位于 `tmp/state_transition_s42_v1.log`。进程号只表示已派生子进程。实际进度以日志和 `tmp/state_transition_s42_v1-提交号/seed42/checkpoint.json` 为准。
* 发生可捕获异常或中断时，沿用原发布器同步失败记录和恢复进度。相同服务器、相同环境、同一版本和同一命令可恢复。断网会保留待传记录，强制断电或 SIGKILL 不能保证即时上传。
* 正常完成后只上传本任务输出到 `codex/server-outputs`。日志中的 `Verified GitHub result commit` 表示计算提交和回执提交均已回读。复核以回执指向的计算提交和哈希为准。先看 `report.md`，再看 `summary.json` 的分层和端点、`checks.json` 的路径和模型哈希、`audit.json` 及 `publication/github_audit.json`。
* 无需访问数据集即可在已有 CPU 环境做合成回归。下面的可选集成测试使用临时文件仓库，需要 Git LFS，不向网络发布。

```bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=src:scripts XGNID_LOCAL_GIT_TEST=1 python -B -m unittest -v \
  test_state_transition_s42 test_ordered_transition_readout test_directional_joint.Model
```
