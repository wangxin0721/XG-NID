# Packet 节点级时序编码：50轮筛选

| 模型 | 最佳轮 | 验证 Macro-F1 % | 验证 NLL |
|---|---:|---:|---:|
| P0 | 0 | 97.914032917 | 0.134565741 |
| P1 | 49 | 97.951718903 | 0.134276362 |
| P2 | 0 | 97.914032917 | 0.134565741 |
| P3 | 4 | 97.918353606 | 0.134373575 |

投入规则：{'stage_epochs': 50, 'deltas_macro_f1_pp': {'P0': 0.0, 'P1': -0.03768598551181501, 'P3': -0.004320688584691368}, 'thresholds_pp': {'P0': 0.05, 'P1': 0.05, 'P3': 0.05}, 'focus_class_f1_delta_pp': {'WebBased': 0.0, 'Recon': 0.0, 'Spoofing': 0.0, 'BruteForce': 0.0}, 'checks': {'P0': False, 'P1': False, 'P3': False, 'focus_classes': True}, 'passed': False, 'next_action': 'stop_this_version', 'automatic_extension': False, 'automatic_replication': False, 'test_authorized': False, 'scope': 'validation_resource_allocation_not_statistical_significance'}

P2−P1排除普通节点增容；P2−P3比较真实顺序邻域与随机过去邻域（邻居数量匹配，时间距离分布不匹配）。
全部八类指标、变化样本、连续片段长度分组和实际打乱覆盖率见summary.json、changes/与coverage/。
本次仅完成50轮筛选；不自动延长、不自动开43/44、不访问测试。失败保留，不将本版失败外推为时序建模永久无效。
