# 第六阶段准备 · CIC-IDS2017

[数据来源与兼容性](DATA.md) · [复现清单、实验协议和正式表格](PROTOCOL.md)

当前交付是离线预处理、开发集读取和前向兼容检查。没有下载器、训练入口或测试集导出器。代码位于独立目录，服务器产物默认在 `$HOME/xgnid_cicids17_v1/runs` 下按执行分开。原始报文、修复副本、标签、锁清单和开发缓存必须留在受控本地存储。不要指向 CIC-IoT2023 目录。

## 本地证据

在仓库根目录执行以下命令。预处理只依赖 Python 3.10+ 标准库，图检查需要项目现有依赖。复核环境为 Windows、Python 3.10、NumPy 1.26.4、torch 2.3.1+cpu、PyG 2.5.3。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B experiments/cicids17_v1/test_local.py
```

本机 8 项测试通过，覆盖大小端及纳秒 PCAP、VLAN、TCP/UDP、反向计数、1500 字节截断、零载荷、21 包截断、重复五元组、重叠、未遂、坏文件、截断窗口、传递分组、覆盖失败、重复生成、篡改拒绝、封存隔离和结果摘要复算。合成五日 45 条流得到 27/9/9，因每类仅 5 个组且强制保留独立组而偏离目标比例。单包、3 包及 20 包组成的批次有 21 条有效正向转移。GNN4ID Edge、M0、M2、Pair 在 CPU 产生有限的 3 × 9 输出。以上仅验证接口，不构成真实配对率和性能证据。

本地裸 Git 仓库另行演练四阶段及输入文件缺失失败路径，回执分支仅含 receipt.json，独立程序重算得到两次 45/45 匹配与相同锁摘要。尚未在共享服务器运行，未做信号注入、磁盘容量或吞吐压力测试。

## 后续服务器操作

条件为已按 [DATA.md](DATA.md) 准备并核实五对工作文件。沿用 wx 环境，固定本次交付给出的 40 位提交号 REV，从 Git 对象读启动器。无需切换服务器分支、合并代码或改变既有训练目录。

```bash
conda activate wx
cd /home/nzxn/下载/WX/load/XG-NID
git fetch --no-tags origin refs/heads/codex/cicids17-prep-v1
: "${REV:?请先设置交付的完整提交号}"
RAW="$HOME/xgnid_cicids17_v1/paired"
c17_prepare() {
  git show "$REV:experiments/cicids17_v1/launch.sh" | bash -s -- "$REV" "$1" "$RAW" "${@:2}"
}
c17_prepare inventory
```

上面只读取 5 个 PCAP 全局头和 5 个 CSV 表头及文件大小，不扫描样本或创建图。先复核回执，下一次手动运行下列限量检查。

```bash
c17_prepare pilot friday
```

pilot 最多读取所选日期前 10000 行标签和 10000 帧，不输出样本。两个文件的前缀未必覆盖相同时间，窗口末端未闭合的流不计，未读到的标签也可能改变唯一性。零匹配需要查证，正匹配不能外推全库。

**仅限后续独占空闲窗口**。两张 GPU 正忙期间不得运行如下全量步骤。先规划本地磁盘及 SQLite 临时空间，完整处理包含前后哈希与按日重读，属于高 I/O 任务。每次只做一步，禁止直接串联。

```bash
c17_prepare lock --offline-window
```

锁定成功后记录打印的 run 目录和从回执复算的 lock_sha。失败须保留回执并停止。仅在复核通过后手动设置 LOCK_DIR 为该 run 下的 out 路径、PIN 为 lock_sha，再单独执行。

```bash
c17_prepare materialize --offline-window "${LOCK_DIR:?}" "${PIN:?}"
```

生成 train.jsonl.gz、val.jsonl.gz、ready.json 和 summary.json。仅接受正常退出、已复核回执对应的 ready_sha 与 lock_sha。将仓库根、src、scripts、experiments/cicids17_v1 放入 Python 导入路径。用 `prepare.development(out, "train", ready_sha, lock_sha)` 或 val 得到 id、group、x、y。树模型仅消费 `x["flow"]`，图模型由 `graphs.graph(x, y)` 构造 PyG HeteroData。不可向模型传 id 或 group。每次打开先核对压缩文件摘要，后续训练应在一次验证后建立受控缓存。

## 结果回读与失败恢复

启动器禁用可见 GPU、限制 CPU 线程、从准确提交单独归档源码，正常退出、非零退出或捕获 INT/TERM/HUP 后尝试发布唯一分支 `codex/cicids17-receipt-<运行号>`。分支只含聚合计数、版本、摘要和退出状态。不发布数据或路径。推送失败时在同一仓库执行本次 run 下的 retry.sh 重试原提交。中断不能继续使用半成品，重新执行该步会产生新目录，可从已通过的锁重新生成。SIGKILL、断电、Git 不可用或磁盘耗尽无法保证回传。

从 GitHub 按确切回执提交读回后，在对应源码提交的本地目录执行 `python -B experiments/cicids17_v1/audit.py receipt.json "$REV"`。对比两阶段输入摘要、锁摘要与 split 数量，检查资料完整性。程序独立复算计数守恒、覆盖门槛、清单元数据摘要。只靠回执无法逐包重验归属、证明原始数据真实性或还原成员清单。正式实验前仍须在受控数据环境核对原始来源和样本级证据。
