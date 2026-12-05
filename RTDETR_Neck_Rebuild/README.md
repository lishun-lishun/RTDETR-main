# Exp31、Exp32 的 N51–N57 Neck 实验

两个骨干分别使用 HRNetStarFast 和 HRNetRepStarFast，配置来自 `RTDETR_Exp31_32_Ablation` 的 03、04。七种 Neck 各自训练。共享层采用与各自父模型配对的初始化，Decoder 使用 P3、P4、P5 三尺度和 300 个查询。

| 编号 | 实验 |
|---|---|
| N51 | 原生 P3 通道旁路和低维上下文融合 |
| N52 | 对与检测分支冲突的 PAN 梯度做投影 |
| N53 | 融合粗尺度预测残差，并单独监督预测器 |
| N54 | 在原生特征宽度上做相邻尺度消息传递 |
| N55 | 通过共享的潜在 token 汇聚并分发上下文 |
| N56 | 细节向上与语义向下的独立传播路径 |
| N57 | 两级预测与更新的提升分解 |

## 八卡训练

在 Linux 仓库根目录激活现有的 `ultralytics_rtdetr` 环境，并确认 `dataset/DUT-Anti-UAV.yaml` 指向该服务器的数据。HRNet 预训练权重沿用仓库的查找方式。需要指定时，设置 `RTHRNET_PRETRAINED` 指向 W18 权重。

```bash
mkdir -p runs && nohup bash RTDETR_Neck_Rebuild/run_8gpu.sh dataset/DUT-Anti-UAV.yaml > runs/neck_rebuild_8gpu_master.log 2>&1 </dev/null &
```

- 第一批 8 项为 Exp31 N51–N57 和 Exp32 N51。
- 第二批 8 项为 Exp32 N52–N57、Exp31 N51_96 和 N51_control。
- 第三批 3 项为 Exp31 N52_control、N53_control 和 N53 辅助损失权重为零的对照。

每张卡同时只训练一个模型。每批所有进程退出后才启动下一批。单项失败记入主日志，其他任务继续执行，整轮返回失败状态。每个任务的输出路径由主日志中的 `[LOG DIR]` 标记给出，模型写入 `runs/neck_rebuild/DUT-Anti-UAV/`。

训练默认采用附件的 R18_base 配方，150 轮、640 输入、batch 8、AdamW、lr0 0.0001、lrf 0.1、权重衰减 0.0001、AMP、warmup 3.0、mosaic 1.0、close_mosaic 15、workers 8、seed 0 和确定性模式。

## 单项训练与验证

```bash
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n52 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --diag-n52 --execute
python RTDETR_Neck_Rebuild/verify.py --backbone exp31 --variant n52 --device cuda:0
```

去掉 `--execute` 可预览单项配置。仓库已接入模型解析器。仅在将套件单独复制到旧版本仓库时，运行 `python RTDETR_Neck_Rebuild/install.py --apply` 安装解析器。
