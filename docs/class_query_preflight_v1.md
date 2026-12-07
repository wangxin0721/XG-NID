# Q0–Q2 1A 零轮预检

输入锁定 seed42 Ordered 第191轮及第0步已核验的 Flow 八分类头。`run_class_query_preflight.py` 用原划分顺序逐批读取 107,621 条训练图和 13,446 条验证图，批大小为16。`extract_batch` 返回池化前 Packet H2 节点、相邻转移、逐边字段、Ordered 八类分数、Flow 分数与由模型产生的 Top-2。下一阶段可以复用这个提取入口。预检只发布字段清单、逐样本对齐记录和审计，H2 和逐边字段在服务器内按批使用。

有效一步沿用原 Ordered 的边判定。逐边的两个端点都必须在同一张图，方向取自 contain 边属性第0列，时间来自 link 边属性第0列，载荷长度取自两个端点的 contain 边属性第3列。无效字段的边沿用原模型的排除规则。保留图中的零值原样记录在批输入中。上游来源无法核实的零时间及零载荷在新增检索输入中附加不可用掩码，避免当成实测的零。一对两步必须共享中间节点且属于同一连续片段。默认只用一步，代码另有按已验证的两步索引附加证据的接口。

Q0 只读取原分数和 Flow 分数。Q1 和 Q2 使用相同的 Packet 窗口和两组等形查询参数，纠错头都接收同一候选。Q1 的检索使用两个固定槽位的可训练查询。Q2 在同形查询上按模型候选追加固定类别编码，两个检索臂的新增参数量完全一致。三臂输出八类分数，无一步时由可用性掩码直接保留 Ordered 分数。零轮输出投影的权重和偏置均为零。

`--archive-only` 在现有真实缓存上核验全验证集的 Ordered D32 输出，并对含72个共同错误的649条验证 H2 缓存逐条回放三臂。此模式的逐边未知字段一律掩蔽。正式入口额外读取完整的原图和逐边字段，核验全 train/val 的样本顺序、每图转移覆盖、已缓存的 H2、全验证预测和固定 Flow 候选。两个模式都只做无梯度前向和统计。

服务器从确切 Git 提交运行 `launch_class_query_preflight.sh <仓库> <源码SHA> --data-root <原图目录>`。完成时 `outputs/class_query_preflight_v1/preflight.json` 的 `full_raw_train_val_passed` 和 `publication/github_audit.json` 的 `passed` 均应为 `true`。`train_alignment.jsonl.gz` 与 `val_alignment.jsonl.gz` 对照既有覆盖文件校验，包含每图一步/两步数、源节点数、缺失字段掩码计数和三臂零轮预测。该入口的工作止于 1A。
