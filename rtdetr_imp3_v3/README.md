# RT-DETR R18 训练监督消融

八个候选各自以 `Baseline_R18` 为父模型，使用原版 Backbone、CCFM 与 Decoder。默认沿用 `base_r18` 配方，150 轮、640 输入、batch 8、AdamW、AMP、seed 0、warmup 3.0、mosaic 1.0、close_mosaic 15。筛选阶段先测试独立收益，后续可把入选项与 N51 配对。

| 模型后缀 | 施加位置 | 机制与假设 |
|---|---|---|
| AxisOverlap | 最后一层正常查询的框损失 | 加入横纵一维 IoU 中较低的一轴的损失，检查它能否减少单轴定位短板 |
| EdgeTolerance | 最后一层正常查询的框损失 | 四边各允许半像素偏差，超出后按目标轴长归一化，检查小框标注扰动下的稳定性 |
| AreaAspect | 最后一层正常查询的框损失 | 分别校准对数面积和宽高比，中心越对齐形状项越强，与小框偏大、偏小率配对分析 |
| AmbiguityCost | 最后一层 Hungarian 匹配 | 按每个 GT 前两名的几何成本差缩放分类成本，检查类别分数是否抢占定位已明确的匹配 |
| LayerConsensus | 最后一层 Hungarian 匹配 | 用此前两层的同编号查询几何成本修正最终成本，保留各辅助层自己的匹配 |
| LocalQueryRank | 最后一层正常查询的分数 | 对同一 GT 附近定位较差、且未被匹配的查询加排序约束，抑制局部重复高分 |
| TightQuality | 最后一层 Varifocal 质量标签 | 用以 0.75 为中心的平滑曲线重标定 IoU 标签，检查紧框在高分预测中的排序 |
| DNPairMargin | 最后一层 DN 分数 | 使用原 CDN 的对应正负对，正样本定位优于负样本时才加分数间隔 |

新增项均在训练时计算，验证阶段使用原损失。结构上不增加可学习权重。部署速度仍由同机实测判断。

## 启动

在 Linux 仓库根目录激活训练环境后运行。八张卡各跑一项。把卡号列表换成 `1` 可在一张卡上按顺序运行。

```bash
mkdir -p muchuan_model && nohup bash rtdetr_imp3_v3/run_8gpu.sh 0,1,2,3,4,5,6,7 dataset/DUT-Anti-UAV.yaml >> muchuan_model/imp3_v3_master.log 2>&1 </dev/null &
```

每次启动创建独立的 `muchuan_model/imp3_v3/<本轮目录>/`。标准评测入口使用该目录作为 `--save-root`，优先对照相同配方和划分的 R18 Val。

## 相关工作

匹配和质量监督可对照 [DEIM](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_DEIM_DETR_with_Improved_Matching_for_Fast_Convergence_CVPR_2025_paper.html)、[Stable Matching](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Detection_Transformer_with_Stable_Matching_ICCV_2023_paper.html) 和 [VarifocalNet](https://arxiv.org/abs/2008.13367)。去噪分支沿用 [DINO](https://arxiv.org/abs/2203.03605) 的正负样本思想。AreaAspect 与 [QCAR](https://www.sciencedirect.com/science/article/pii/S0925231226018631) 的中心条件形状回归有直接近邻，作为候选消融验证。
