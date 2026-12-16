# C1–C3 骨干对照实验

[研究交接](HANDOFF_ZH.md) · [旧实验明细](HISTORY_ZH.md) · [结构实现](backbones.py)

三组独立改变同一个 R18 对照的不同位置，保持原生 RT-DETR 后端及其随机初值相同。正式训练使用既有纯 FP32 从零训练入口，150 轮。300 轮 HRNet 与 B4 属于另一项时长实验。

| 模型 | 改在哪里 | 希望观察的变化 | 融合整机 Params | GFLOPs |
|---|---|---|---:|---:|
| 原生 R18 | 原始 2/2/2/2 个 BasicBlock | 同批基线 | 19.873 M | 58.013 |
| C1 SignedCarry | P2–P5 把残差加法后的 ReLU 移至变换分支入口，捷径允许传递负值 | 观察训练早期损失及小目标召回，检查是否出现负值累积 | 19.873 M | 58.013 |
| C2 LateStride | 进入 P3、P4 时先在高分辨率上处理，再由第二个卷积降采样并增宽 | 观察短边小于 16 像素的 AP75 相关定位表现，留意中大目标回退和峰值显存 | 19.320 M | 58.013 |
| C3 ContextLattice | P3、P4 首次下采样后，连续三个卷积的膨胀率为 2、1、3 | 检查扩大上下文能否压低误检，同时关注空洞卷积延迟 | 19.873 M | 58.013 |

C2 每处主路在输出面积和输入通道平方为单位时，两个 3×3 卷积的相对开销从 2+4 变为 4+2。该变化也会使主路局部感受野从 7×7 缩至 5×5，宽度、参数量和采样位置共同变化，不能把收益完全归因于延后下采样。三组属于已有残差、延迟降采样和空洞卷积思路的实验实现，尚未做学术新颖性认定。

## 本地验证

- 四项单测检查禁止读取预训练权重、相同后端初始化、整机初始化之后的梯度、负值保留和采样位置。C1 必须使用非原地函数式 ReLU，因框架会自动开启模块 ReLU 的原地写入。
- [两轮冒烟](measurements/smoke.tsv) 使用 DUT 24 张训练图、2 张验证图，四组均完成且后端哈希相同。只验证可训练、能保存，不能据此报告精度。CUDA 的 grid_sample 反向在 warn_only 下仍可能有微小差异。
- [本地零训练测速](measurements/rtx5060ti.json) 使用 RTX 5060 Ti，合成 640 输入，预热 12 次，每轮 25 次、共 4 轮，按配对 R18 取延迟比。FP16 b16 / FP32 b1 的比值为 C1 1.018 / 1.079，C2 1.012 / 0.958，C3 1.008 / 0.719。FP32 参照延迟在各配对中为 23.15–30.55 ms，且 P95 波动大。C1 本次未过 1.05 阈值，C2、C3 仅初筛通过，不能据此主张 C3 加速 28%。请在空闲 4090 上复测。

## 运行

从仓库根目录、已有 RT-DETR 环境中运行。补丁适配分支的 9f436a0 版本，新增注册位于 ultralytics/nn/tasks.py。若本地已经有新代码，无需再应用补丁。

先检查结构、速度与四卡计划。测速可加 --require-speed 让任一候选超过 1.05 时返回非零。

```bash
python -m unittest UAV_R18_C_Suite.test_suite -v
python UAV_R18_C_Suite/speed_gate.py --device 0 --warmup 20 --iters 50 --rounds 4
python UAV_R18_C_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3 --only all
```

正式训练示例。默认 GPU 0–3 依次分配 R18、C1、C2、C3，单卡单进程。若先比较最值得复核的两组，可将 --only 改为 R18,C2 并只指定两张空闲卡。输出在 Final_UAV_R18_C/DUT-Anti-UAV/ 下，已有非空目录会拒绝重跑。

```bash
mkdir -p Final_UAV_R18_C && { log=$(mktemp Final_UAV_R18_C/queue_XXXXXX.log) && { nohup python -u UAV_R18_C_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3 --only all --execute >"$log" 2>&1 </dev/null & echo "PID=$! LOG=$log"; }; }
```

训练完成后，--only 使用实际完成的组。验证集默认包含原生对照，输出标准表和按 640 输入下框短边分档的 size_recall.csv。该表统计前 10 个候选的召回和归一化中心偏差，不等同于分尺寸 AP。验证筛选后再将 --split 改为 test。

```bash
python UAV_R18_C_Suite/evaluate.py --device 0 --split val --only all --data dataset/DUT-Anti-UAV.yaml
```
