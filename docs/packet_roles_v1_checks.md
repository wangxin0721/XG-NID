# 第二十四阶段 · 预检复核说明

协议与查新提交 `9c4ed15b358ac936e8e5810719e880ed15b6829f`。本地用合成图和公开配置核验，未运行服务器训练或读取真实样本。真实角色支持、锚点矛盾和非仿射转移覆盖要等待原训练图预检。

## 本地核验

* 用 GitHub 上的第二十三阶段配置、计算审计和最终收据测试启动前核对逻辑。seed42 M2 末轮的张量摘要与第二十阶段相同。只在新文件缺失时允许读取旧文件，若新文件存在而绑定不匹配则中止。
* Git Bash 语法检查通过。Windows CPU、PyTorch 2.3.1、PyG 2.5.3。test_packet_roles 的 12 项与 test_directional_residual 的 13 项共 25 项通过。包含锚点组去重与方向隔离、无效字段、有效零字节、模板冲突、均匀旁路、连续两步、冻结、断点恢复、损坏块重算、篡改拒绝和本地 Git 双提交读回。发布测试仅允许 file 协议。
* n≤8 的 1154 种先验组成与计数组合逐分配验证。另对 43 个可微检验用例核对边缘概率、计数似然梯度、平移与置换等性质，最大误差约 4.1×10⁻¹⁴。二包反例保持计数损失不变，交换分数会使第一包的条件概率变化约 0.7616。
* 另对 n=1…20 的全部 28335 种三档组成与计数组合检查排序和仿射拟合。16762 种存在非仿射残余，最小正残余峰值约 0.000272。这里每种组合只计一次，不能用作数据覆盖率。107621 行模拟输入的无混合计数情形正确返回 no_mixed_bag，14 件计算产物可重建。
* 首次合成测试错误地只预期一个矛盾。一条四包流中 SYN 有两个正锚点、计数仅 1，ACK 有三个负锚点、计数却为 2。改为分别核对两项。协议、算法和判定阈值均未改变。

## 启动、恢复、复算

日志为 `tmp/packet_roles_v1.log`。重入同一锁定命令，保留 `tmp/packet_roles_v1-源码完整提交号/`，inputs 和 responses 是两次扫描的私有恢复块。前者含局部特征，严禁发布。A 参照表从已核验的输入块重建。第二遍只计算 B、C。进程异常时发布不含原始内容的恢复进度，离线时下次重入补发。不可捕获中断只能从已落盘的块恢复。

* 先读配置和 `audit.json`，再用 `publication/github_audit.json` 的 result_commit 核对第一次计算快照和全部 SHA256。以最终读回成功日志为准。两次发布均在 codex/server-outputs，结果目录通常为 outputs/packet_roles_v1，重名时按日志标示。
* 用 allow_pickle=False 按分片编号拼接 evidence/part00 至 part07。fold 的 0、1、2 为 A、B、C。status 按配置解码。bad 和 present 按八种标志记录超界与有效 TCP 中的存在性。mixed、interior、varied 等按流内方向与标志组合计数，overlap_open 按方向，edge、pair、ordered 分别按边、连续两步和流。beyond_ 对照最优仿射替代。A 上的角色写入与读出不参与测量。
* evidence/bags.npz 的 bags 是联合频数表。列序见 config.json 的 bag_fields。按折、方向、标志、袋长、置位计数和两套键的锚点构成独立复算。conflict 是 A 中同键同时见到正负证据，contradiction 是迁移到当前混合袋后违反总数。repeated 和 collision 在本折同方向的细键多重集上比较不同组。未公开逐包顺序，无法从匿名表恢复真值或重跑神经网络。
* summary.json 的 bags 按折、标志、方向和混合条件分组。bits 为可行分配数的 log₂ 之和。mean_base、mean_layout_nll、mean_nll 分别为频率、粗键、细键计数负对数似然。mean_flat 为将细键先验改成同均值常数的对照。无支持时不计算均值。coverage 中 flows_hit 与 units 分别是至少一次命中的流数与相应单位总数。
