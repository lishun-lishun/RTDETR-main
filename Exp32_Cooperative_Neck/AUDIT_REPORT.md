# Exp32_Cooperative_Neck 集成审计与真实 GPU 验证报告

## 1. 源码审计与环境基线

- **仓库与分支**：`lishun-lishun/RTDETR-main`，分支 `codex/uav-research-integration`，HEAD 提交 `505e8b71041aeb5d8945adff89d4494f0903bfe7`（与 `install.py` 审计基准完全一致）。
- **上游 6 文件 Git Blob SHA 审计**：通过 `python -m Exp32_Cooperative_Neck.install` 逐项核对，6 个上游文件均 100% 匹配：
  - `Exp32_Demand_Fusion/ops.py`: `f70fb59b23303c0b63bf1e301d1b48d68ea546f1`
  - `Exp32_Demand_Fusion/specs.py`: `31d151b43e06cc151236c4bbb9fde592e1044a3d`
  - `Exp32_Demand_Fusion/trainer.py`: `3241f4ddd6c7cd0f37bb7bbbdd6b1ce88d19c956`
  - `ultralytics/nn/modules/exp32_demand.py`: `dff4205d951dc6c87b67f4345cbf04fef89b210e`
  - `ultralytics/nn/modules/hrnet_lite_suite.py`: `f4170050c8cf8a115054290efc5447b0b588d2ec`
  - `RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml`: `3c8c0e1b2871bf4c562e2f473308a2d3ef636548`
- **本机验证硬件与软件**：`NVIDIA GeForce RTX 5060 Ti`，`PyTorch 2.7.0+cu128`，`CUDA 12.8`，Python `E:\envs\my_env\python.exe`（正式训练与延迟对标仍须在目标空闲 Linux GPU 服务器上按统一环境运行）。
- **解析器注册改动**：通过 `python -m Exp32_Cooperative_Neck.install --apply` 仅向 `ultralytics/nn/tasks.py` 注入 `CooperativeBackboneNeck` 与 `FrozenL2Backbone` 的导入和 `parse_model` 类元组分支，已自动备份原文件为 `ultralytics/nn/tasks.py.before_cooperative_neck`（请勿提交备份文件；旧 `Exp32_Demand_Fusion` 严格哈希评测请在未打补丁的独立工作树或原检出中执行）。

---

## 2. 本次集成工程兼容性修改清单

未改动任何算子数学定义、路由预算规则、损失权重、训练配方或历史实验目录，仅修复以下 3 处真实环境工程兼容性问题：

1. **`Exp32_Cooperative_Neck/verify.py`（真实仓库循环导入修复）**
   - **现象**：运行 `python -m Exp32_Cooperative_Neck.verify` 时，`verify.py` 先于 `ultralytics` 导入 `.model`，触发 `Exp32_Cooperative_Neck.model -> ultralytics/__init__.py -> ultralytics/nn/tasks.py -> from Exp32_Cooperative_Neck.model import CooperativeBackboneNeck` 循环导入 `ImportError`。
   - **修复**：在 `verify.py` 导入 `.model` 之前先执行 `import ultralytics.nn.tasks`（与 `train.py`、`trainer.py`、`evaluate.py`、`benchmark.py`、`deploy.py` 保持完全一致的导入顺序）。
2. **`Exp32_Cooperative_Neck/prepare_configs.py`（Windows `os.link` 权限兼容修复）**
   - **现象**：在 Windows NTFS / 沙箱环境下，`write_once()` 调用 `os.link(tmp, p)` 触发 `PermissionError: [WinError 5]`。
   - **修复**：保留 POSIX 原生 `os.link` 原子硬链；仅当捕获 `PermissionError` 时回退为内核级独占创建 `open(p, 'xb')`，并发冲突校验与 UTF-8 编码读写语义 100% 保持不变。
3. **`Exp32_Cooperative_Neck/install.py`（UTF-8 显式编码）**
   - **现象**：Windows 默认区域编码（GBK）直接调用 `tasks.py.read_text()` 易因中文注释触发 `UnicodeDecodeError`。
   - **修复**：为 `read_text()` 与 `NamedTemporaryFile()` 显式指定 `encoding='utf-8'`。

---

## 3. 验证矩阵与结果汇总

### 3.1 已通过真实 GPU / CPU 的验证项

| 验证项 | 执行环境 | 覆盖范围与关键结果 | 状态 |
| :--- | :--- | :--- | :---: |
| `install.py` / `install.py --apply` | 本地仓库 (`505e8b7`) | 6 个上游文件 blob SHA 精确匹配，仅注册 `tasks.py` | PASS |
| `prepare_configs.py --exp all` | 本地仓库 | 生成 20 份独立 YAML+JSON；`NL1`/`LF0` 正确提示 `PENDING ACTUAL L2 PLAN` | PASS |
| `tests/test_ops.py` | CPU | 10/10 算子与计划单元测试通过（0.121s） | PASS |
| `tests/test_composition_stub.py` | CPU (真实 `Exp32_Demand_Fusion/ops.py`) | 22/22 组合测试替身通过 | PASS |
| `verify.py --exp all --device cuda:0 --imgsz 160 --backward` | 真实 RTX 5060 Ti | 全部 22 变体（含合成计划 `NL1`/`LF0`）通过前向、原生状态等价、AMP 3 步反向（非空+空 GT）、EMA、路线剪枝、双次 `fuse()` 与权重重载 | PASS |
| `verify.py --exp {NR2,NL2,ND1,NC3} --device cuda:0 --imgsz 640 --backward` | 真实 RTX 5060 Ti | `640x640` 真实分辨率全流程通过（输出网格 `80/40/20`） | PASS |
| 专项机制深度核查 | 真实 RTX 5060 Ti | 1) `not hasattr(bb, 'backbone')` 与 `ND3` 精确 36ch 旁路 (`atol=0`)；2) `NR3`/`NC1` 训练期真实注入 `neck_aux`、`noaux` 无辅助损失、`NC1` 推理期跳过 oracle；3) `NL2` 强制 mask 活跃/非活跃边梯度隔离 + `deploy.py` 物理删除与预测集最大误差 `6.94e-5`；4) `ND1` prior 更新后历史状态影响输出；5) `NC3` 增量更新误差与零跨图污染 | PASS |
| 2-epoch 独立小样本端到端训练 + `benchmark.py --flops` | 真实 RTX 5060 Ti (`SmokeMini`) | `NR2` 2 epochs 产出 `launch.json`、`routes_aux.jsonl`、`results.csv`、`weights/best.pt`、`complete.json`；`benchmark.py` 实测 `deploy_params=7,381,203`，`supported_gflops=43.10G` | PASS |

### 3.2 全部 22 个变体真实 GPU 参数量与梯度覆盖（`verify.py --imgsz 160 --backward`）

| 实验 ID | Backbone | Train Params | Deploy Params | 新参数梯度覆盖 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `NR1` | R0 | 7,448,741 | 7,369,553 | 0 / 0 | 无 CCFM 独立投影对照 |
| `NR2` | R0 | 7,460,391 | 7,381,203 | 4 / 4 | AIFI 差分单次编码广播 |
| `NR3` | R0 | 7,478,569 | 7,399,381 | 16 / 16 | 互补预测残差 + 0.02 预测辅助损失 |
| `NL1` | L2 (frozen) | 7,265,847 | 7,187,307 | 6 / 6 | 仅合成计划冒烟，正式须用真实 L2 计划 |
| `NL2` | L2 (joint) | 7,495,369 | 7,177,799 | 1 / 19 (router) | 非活跃候选边允许零梯度，部署物理删除 |
| `NL3` | L2 | 7,458,110 | 7,070,288 | 3 / 3 | `G5 -> P3` 32ch 长程桥接 |
| `ND1` | D3 | 7,093,906 | 7,016,014 | 15 / 15 | 真实 Stage4 需求先验延续 |
| `ND2` | D3 | 7,084,908 | 7,007,016 | 7 / 7 | P3 局部对比精细查询 |
| `ND3` | D3 | 7,091,316 | 7,013,460 | 13 / 13 | 36ch 精确旁路 + 28ch 细节 + 192ch 语义 |
| `NC1` | C3 | 7,082,575 | 7,004,683 | 13 / 13 | 预读缓存新鲜度校准（推理跳过 oracle） |
| `NC2` | C3 | 7,081,372 | 7,003,480 | 6 / 6 | 直接复用预读缓存 + AIFI 差分 |
| `NC3` | C3 | 7,081,372 | 7,003,480 | 6 / 6 | 复用 rank-4 因子边界增量更新 |
| `L2_NR1` | L2 | 7,448,765 | 7,078,475 | 0 / 0 | 跨骨干对照 |
| `L2_NR2` | L2 | 7,460,415 | 7,072,593 | 4 / 4 | 跨骨干对照 |
| `D3_NR1` | D3 | 7,070,059 | 6,992,167 | 0 / 0 | 跨骨干对照 |
| `D3_NR2` | D3 | 7,081,709 | 7,003,817 | 4 / 4 | 跨骨干对照 |
| `C3_NR1` | C3 | 7,071,443 | 6,993,551 | 0 / 0 | 跨骨干对照 |
| `C3_NR2` | C3 | 7,083,093 | 7,005,201 | 4 / 4 | 跨骨干对照 |
| `LF0` | L2 (frozen) | 10,540,085 | 10,324,329 | 0 / 0 | 冻结 L2 + 原生 slim CCFM 对照 |
| `NR3_noaux` | R0 | 7,478,569 | 7,399,381 | 16 / 16 | 去掉预测辅助损失 |
| `ND1_noprior` | D3 | 7,093,870 | 7,015,978 | 9 / 9 | 去掉历史先验分支 |
| `NC1_noaux` | C3 | 7,082,575 | 7,004,683 | 13 / 13 | 去掉新鲜度校准损失 |

### 3.3 尚未执行项（明确标注，未假造）

- 全部 22 组正式 150-epoch `DUT-Anti-UAV` 训练（按要求不自动启动）。
- 基于真实完成 150-epoch `L2` `best.pt` 提取的正式 `NL1` / `LF0` 路由计划与 7 组单边/零边验证 probe 训练。
- 目标空闲 Linux 服务器（如 RTX 4090 / PyTorch 2.3.1 + CUDA 12.1）上的正式 150-epoch 精度评测（`APsmall`、短边像素分桶、困难背景 FP、Encoder Top300 Recall）与全模型同口径 `benchmark.py` 延迟报告。
- 自动 `git commit` 与 `git push`（按要求未执行）。

---

## 4. 配置与输出路径说明

- **已生成独立配置目录**：`Exp32_Cooperative_Neck/configs/`（20 组 `.yaml` + `.json`，`NL1`/`LF0` 待真实 L2 计划后生成）。
- **正式训练输出目录**：`Final_Exp32_Cooperative_Neck/slim_exp32/<dataset>/<config_id>_seed0_e150/`（每个目录自动记录 `launch.json`、`model_config.yaml`、`routes_aux.jsonl`、`results.csv`、`weights/best.pt`、`complete.json`）。
- **本次 2-epoch 隔离冒烟目录**：`Final_Exp32_Cooperative_Neck/slim_exp32/SmokeMini/NR2_seed0_e2/`（与 `DUT-Anti-UAV` 完全隔离）。

---

## 5. 可复现实验启动指令（单卡单实验，不混用冲突 `CUDA_VISIBLE_DEVICES`）

### 5.1 优先验证批次（推荐按空闲卡先跑）

```bash
python -u -m Exp32_Cooperative_Neck.train --exp NR1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NR2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 1 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NL3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NL2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 3 --execute
python -u -m Exp32_Cooperative_Neck.train --exp ND1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 4 --execute
python -u -m Exp32_Cooperative_Neck.train --exp ND2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 5 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NC2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 6 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NC3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 7 --execute
```

### 5.2 其余主实验（4 组）

```bash
python -u -m Exp32_Cooperative_Neck.train --exp NR3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
python -u -m Exp32_Cooperative_Neck.train --exp ND3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 1 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NC1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --execute
# NL1 需待正式 L2 150-epoch best.pt 生成 plan 后运行（见 5.4）
```

### 5.3 6 组 Cross 对照与 3 组机制对照

```bash
python -u -m Exp32_Cooperative_Neck.train --exp L2_NR1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
python -u -m Exp32_Cooperative_Neck.train --exp L2_NR2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 1 --execute
python -u -m Exp32_Cooperative_Neck.train --exp D3_NR1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --execute
python -u -m Exp32_Cooperative_Neck.train --exp D3_NR2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 3 --execute
python -u -m Exp32_Cooperative_Neck.train --exp C3_NR1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 4 --execute
python -u -m Exp32_Cooperative_Neck.train --exp C3_NR2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 5 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NR3_noaux --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 6 --execute
python -u -m Exp32_Cooperative_Neck.train --exp ND1_noprior --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 7 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NC1_noaux --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
```

### 5.4 NL1 正式 Plan、单边 Probe 与 LF0 对照工作流

```bash
# 1) 从真实完成的 150-epoch L2 best.pt 生成零边与 6 组单边计划
L2_BEST=Final_Exp32_Demand_Fusion/slim_exp32/DUT-Anti-UAV/L2_seed0_e150/weights/best.pt
python -m Exp32_Cooperative_Neck.plans --weights $L2_BEST --edges none --out Exp32_Cooperative_Neck/configs/l2_plan_zero.json
for e in 0:1 0:2 1:0 1:2 2:0 2:1; do
  tag=${e/:/}
  python -m Exp32_Cooperative_Neck.plans --weights $L2_BEST --edges $e --out Exp32_Cooperative_Neck/configs/l2_plan_e${tag}.json
done

# 2) 分别训练零边 NL1、6 组单边 NL1 probe 及同拓扑 LF0 对照
python -u -m Exp32_Cooperative_Neck.train --exp LF0 --plan Exp32_Cooperative_Neck/configs/l2_plan_zero.json --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NL1 --plan Exp32_Cooperative_Neck/configs/l2_plan_zero.json --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 1 --execute
# 其余 6 组将 --plan 分别替换为 l2_plan_e01.json .. l2_plan_e21.json

# 3) 在 val 上评测 7 个 probe 并同卡测速，再生成经验证的最终选择计划
python -m Exp32_Cooperative_Neck.edge_scores --baseline reports/NL1_zero_val.json --probes reports/e01.json reports/e02.json reports/e10.json reports/e12.json reports/e20.json reports/e21.json --benchmark reports/edge_bench.json --out reports/edge_scores.json
python -m Exp32_Cooperative_Neck.plans --weights $L2_BEST --scores reports/edge_scores.json --out Exp32_Cooperative_Neck/configs/l2_validated.json
python -u -m Exp32_Cooperative_Neck.train --exp NL1 --plan Exp32_Cooperative_Neck/configs/l2_validated.json --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
```

### 5.5 NL2 真实部署转换、评测与统一测速

```bash
# 1) 验证集评测（使用 launch.json 记录的 resolved YAML；test 须等架构冻结后加 --split test --frozen-test）
python -m Exp32_Cooperative_Neck.evaluate --weights Final_Exp32_Cooperative_Neck/slim_exp32/DUT-Anti-UAV/NL2_budget0.5_seed0_e150/weights/best.pt --data <resolved_yaml_from_launch_json> --device 0 --out reports/NL2_val.json

# 2) NL2 物理删除未选边与 joint router 并导出推理专用 checkpoint
python -m Exp32_Cooperative_Neck.deploy --weights Final_Exp32_Cooperative_Neck/slim_exp32/DUT-Anti-UAV/NL2_budget0.5_seed0_e150/weights/best.pt --out reports/NL2_deploy.pt --device cuda:0

# 3) 空闲单卡同口径对比测速与 supported FLOPs
python -m Exp32_Cooperative_Neck.benchmark --weights <R0-best.pt> <NR2-best.pt> <NL2-best.pt> --device cuda:0 --flops --out reports/bench.json
```
