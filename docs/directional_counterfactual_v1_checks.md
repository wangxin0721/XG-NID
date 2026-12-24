# 第十九阶段 · 发布前核验

[锁定协议](directional_counterfactual_v1.md) 的提交为 `d96ffd0cdbf7b1a374d4bba34b9416e9c7790c6e`。本阶段沿用第十八阶段验证集及其既有选模结果。服务器上的原始 CUDA 检查点尚待手动启动后验证。

## 本地已完成

* 在 CPU 环境运行 40 项检查，全部通过。包括本阶段 11 项、第十八阶段模型 4 项和第十七阶段 25 项回归检查。Git Bash 语法检查通过。
* 在 23 张合成图上，用 8 份含非零消息权重的合成检查点验证原生前向、冻结状态、模式对应、远端扰动、同结构配对、真实接收者保留、Brier 恒等式和空支持。分别用直接组抽样和手算例子复核抽样与两种交互分解。
* 使用仅允许 file 协议的临时 Git 仓库检查中断发布、续跑、计算结果与收据分两次发布和读回、完成后重入及防重。另检查损坏批次重算、摘要复算和篡改拒绝。
* 对 GitHub 第十八阶段计算归档和最终收据核验来源及文件摘要。把读回的匿名产物交给本阶段的上游核验代码，复核 13,446 行、M2–M5 最佳轮和末轮预测摘要。依据既有最佳轮逐流预测以 2,000 次组抽样重现四项跨模型差及交互的区间。此项只用历史预测，没有生成真实反事实结果。

## 服务器检查与复核入口

保留原项目下的 `tmp/directional_joint_s42_v1-734f529378ffe895aaf0f98c2f5ae7a7be1ae4ae/models/M{2,3,4,5}/{best,last}.pt`。缺失或摘要不符时停止，不重训。所有原始预测和 NLL 通过回放核验后才计算反事实。日志在 `tmp/directional_counterfactual_s42_v1.log`，同一命令可重入。

结果目录见日志中的 `Result directory`。按 `config.json` 的顺序读取 `index.npz` 和 `evidence/{best,last}_M*.npz`，禁用 pickle。每行按匿名序号对应，供体编号从 0 开始，−1 表示无供体。预测、真实类负对数似然和最大概率差依次为 `pred`、`nll`、`dp`，按各模型的 `cases` 取列。最大消息差 `dm` 按 `message_cases` 取列。原生、仅局部和错配概率见 `native`、`local`、`donors`。

`audit.json` 记录计算核验，`publication/github_audit.json` 绑定首次发布的计算提交。启动器还会复查包含收据的第二次提交，成功时日志给出 `Verified GitHub result commit`。正式分析以第二次提交为准。
