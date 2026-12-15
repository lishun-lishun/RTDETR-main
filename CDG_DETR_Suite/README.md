# CDG-DETR Suite — V1 精度优先，训练前审计版本

研究目标：复杂背景下通用微小目标检测的局部判别、几何保真及跨尺度融合。完全从零训练；保留 RT-DETR-R18 原生 Stem、P4/P5 容量、AIFI、P4 top-down、PAN 和 Decoder。无任何外部权重。此为可测试研究原型，不是已验证涨点的模型。

## 结构

- CDPC：P2/P3 最后一块 branch2b 的原生 ConvNormLayer 不变，额外注入 16ch 共享投影上的四方向对称预测残差。B_d=(z(p+d)+z(p-d))/2；w=softmax(-mean|z(p+d)-z(p-d)|/tau)，R=z-sum(w B_d)。alpha=0.1。局部仿射背景在内部位置残差为0；边界采用 replicate。对称斜线反例仍有残差（中心6、预测1.5、残差4.5），不能把残差解释为前景概率。动态算子不可折叠。只使用两个位置，避免密集堆叠。
- GPT：P2 64→16 通道，PixelUnshuffle(2) →64，1×1→128，残差注入 P3，之后进入 P4/P5 及 Neck。保持四相位的排列，空间重排可逆，但通道压缩并非无损。几何头直接监督同一 16ch 投影；无桥对照使用相同规格的独立投影。池化对照保持投影参数和输出形状。
- GPF：仅改原生 P3 top-down 节点。输入原生 P4 lateral 和 P3 projection 均256ch。Q=BN(Conv1x1(P3))，S=BN(Conv1x1(P4))，各64ch；G=Q+eta*nearest(S)，eta=0.1。另192ch 原生风格 RepC3(512,192,3,e=.5)。Concat 得256ch。保护性质只成立于对齐2×2区域、该64ch输出、空间差分意义下；后续原生 PAN/decoder 可改变它。不能宣称全网络定位严格保真。GPF 需要严格2:1特征尺寸（640等32倍数）。
- DGS：P2/P3各一个前景判别头；P2几何头输出中心 logit、两维连续 offset、两维 log(w,h)（单位为特征网格）。中心单元正样本、所有GT框及外扩1格为忽略区（正样本优先），其余为候选背景。中心碰撞选择较小GT（不能给同一单元回归两个框）。第0–5轮使用均匀空间采样，第5–15轮渐进增加按logit top-k困难负样本；每图最多32个、至少16个（有足够负样本时），无GT图像仅负分类，不排序。监督为balanced BCE+0.25 pairwise softplus rank；几何为balanced focal center+2*SmoothL1 offset+SmoothL1 log-size。总损失 L_native+0.1*L_disc+0.1*L_geo。权重是初始超参数，不能宣称最优。为避免对极小目标周围响应误罚，忽略区不作为负样本；漏标仍需人工抽检。不是像素级分割标签。辅助头仅在训练loss调用中激活，正常predict和eval均不调用，缓存finally清除。

## 八组主实验

| ID | CDPC | GPT | GPF | DGS |
|---|---:|---:|---:|---:|
| E0_R18 | 0 | 0 | 0 | 0 |
| E1_Aux | 0 | 0 | 0 | 1 |
| E2_CDPC_Aux | 1 | 0 | 0 | 1 |
| E3_GPT_Aux | 0 | 1 | 0 | 1 |
| E4_GPF_Aux | 0 | 0 | 1 | 1 |
| E5_Backbone_Aux | 1 | 1 | 0 | 1 |
| E6_Structure | 1 | 1 | 1 | 0 |
| E7_CDG_DETR | 1 | 1 | 1 | 1 |

附加5组：C0 uniform方向权重；C1 pool相位对照；C2 bilinear语义上采样；C3 不挖掘困难负样本；C4 去掉排序。不是完整四因素析因实验。C2保持相同参数但改变插值，不能单独证明所有收益来自差异保护。E1和E7的差异必须报告。C3同时去掉hard ranking；要独立分析采样需另加无rank的C4及对应随机采样对照。

## 使用（先审计再训练）

解压到 RTDETR-main 根目录下的 CDG_DETR_Suite。需要现有 ultralytics_rtdetr conda 环境。只读核对过 codex/uav-research-integration 上 tasks.py、block.py、rtdetr-r18.yaml。安装器仅修改 tasks.py 的 parser 和 RTDETRDetectionModel.loss 装饰器，复制两个模块文件，保存 tasks.py.cdg_backup；不执行 Git 操作。若源码布局改变必须人工适配。原生 E0 YAML 内容不变。注意不要覆盖其他实验修改。

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main
conda activate ultralytics_rtdetr
python -m unittest discover -s CDG_DETR_Suite/tests -v
python CDG_DETR_Suite/tools/install.py --repo .
python CDG_DETR_Suite/tools/install.py --repo . --apply
python CDG_DETR_Suite/tools/generate.py --base ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml --out CDG_DETR_Suite/configs/generated
python CDG_DETR_Suite/tools/host_smoke.py --repo . --device cuda:0 --size 128 --backward
python CDG_DETR_Suite/tools/host_smoke.py --repo . --device cuda:0 --size 640 --only E0,E1,E2,E3,E4,E5,E6,E7 --benchmark
```

建议先进行E0–E3首批，确认训练梯度、验证指标和速度后再启动E4–E7；若仍需原本8卡并行，则：

```bash
GPUS=0,1,2,3,4,5,6,7 EPOCHS=150 DATA=dataset/DUT-Anti-UAV.yaml bash CDG_DETR_Suite/launch_8.sh
```

仅指定实验：`GPUS=0,1,2,3 ONLY=E0,E1,E2,E3 EPOCHS=150 DATA=dataset/DUT-Anti-UAV.yaml bash CDG_DETR_Suite/launch_8.sh`。启动器是前台等待子进程的多GPU脚本，建议在tmux运行。每实验单卡（CUDA_VISIBLE_DEVICES映射到device=0），日志 runs/CDG_DETR/_logs。默认 batch=8, workers=4, seed=0, AdamW lr0=1e-4, lrf=1, patience=0, imgsz640, pretrained=False, AMP关闭（避免默认AMP检查可能下载权重）。这些是尚待核对的默认参数，不是声称与所有历史实验完全一致。若原基线使用AMP，统一追加 `--amp`，并审计AMP检查不引入外部初始化权重。请先以原基线args.yaml逐项复核增强、weight decay、warmup、batch及EMA等；不可将本套默认结果直接和不同协议历史结果比较。严格以val选模型，锁定test，最终多seed确认。

## 部署/指标

`tools/strip_checkpoint.py --repo . --weights <可信本地best.pt> --out <新路径.pt>` 删除训练期头，保留真实前向模块；仅推理，不可resume。先在主机对真实checkpoint比较预测后再发布。CDPC的动态分支不折叠。测速脚本给出 FP32 B1、FP16 B1/B16，batch latency及FPS，真实 GPU 待测。务必补原仓库同一Profiler的GFLOPs，披露softmax、padding、重排等未计数算子；目标不是预测达到≤60G，而是首轮实测验证。记录训练与部署参数分别统计。辅助损失最后一个训练batch在epoch末输出，不是epoch均值；保留host三列loss记录。

## 本地验证范围

CPU PyTorch 2.10：10项测试（见TEST_RESULTS.txt），13个配置（8主+5对照）、编译、bash语法检查。核心测试含仿射性质、斜线反例、相位逆变换、奇数尺寸、2×2差分保持、空标签、多目标中心碰撞、有限梯度、辅助头删除前后输出一致、loss wrapper缓存清除。没有安装完整用户仓库或GPU，未验证真实RT-DETR整网训练/AMP/EMA/导出/真实数据精度；host_smoke是待在目标环境执行的脚本，不是已通过的报告。原创性未确定。
