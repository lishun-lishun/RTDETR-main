# 给 Code Agent：SURE-HNP 第一阶段研究原型集成、审查及公平实验

你是熟悉 PyTorch、RT-DETR、Ultralytics 自定义模型解析器、动态路由、检测损失和 GPU profiler 的研究工程师。使用本目录中的已有实现，不重新随意发明架构。本次任务是实现并验证“检测效用引导的自适应邻域感知”，不是八个新 Backbone 搜索。优先保证代码正确、训练协议公平、结论可证伪。

仓库：`lishun-lishun/RTDETR-main`，分支 `codex/uav-research-integration`；Linux 路径 `/home/aigc/disk1/LiShun/muchuan/RTDETR-main`；conda `ultralytics_rtdetr`；数据 `dataset/DUT-Anti-UAV.yaml`；RTX4090 八卡。基线必须是用户已有 PResNet-R18 三层 Stem+MaxPool、P2/P3/P4/P5=(64,128,256,512)，原生 AIFI、CCFM、RepC3×3、三尺度 300 queries、3层 Decoder。历史 R18 scratch test AP50:95 约0.705（仅参考，不当作本次 val 基准）。不要更改历史目录、数据 split 或推送代码，未经用户批准不启动正式八卡训练。

## A. 先审计，不能直接运行

1. 查看本目录 README、`modules/sure_core.py`、`tools/generate.py`、`tools/install.py` 和测试。用 `git status`、`git rev-parse HEAD`、历史 baseline `args.yaml` 与 YAML 核对，不覆盖已有工作。核查历史 Exp32、CDG、CID、HRBridge、SK/LSK、动态融合、ring/annular conv、MoE、尺度辅助监督等实质重复机制，形成 `AUDIT.md`；无需把相关工作重命名为新贡献。
2. 明确 SURE V1 只在原生完整 P3 stage 后插入一个残差模块，送给 P4 和原生 Neck 的 P3 支路。不加入 P2 几何捷径、CDPC、GPF、动态 Neck、P5压缩、NWD 或任何额外外部权重。E0 必须与原生 YAML 完全相同。E1 是纯辅助 tap。E2–E7 共用相同16ch两环分支、32ch共享 probe、alpha=.1。检查 yaml 重映射：特别是 head 直接使用 y[j]，decoder 必须显式 [20,23,26]，不能用 -1。
3. 审查 loss wrapper，不能改变现有 loss 返回的三项 logging 形状或 VFL/匈牙利匹配/DN 路径。核查 `preds=None` 的真实训练调用、EMA deepcopy、AMP、trainer optimizer groups、weight decay、梯度累积、resume 时 epoch callback、eval loss、batch dict 中 bbox 格式和坐标变换；不能将 GT 传给推理路由。其他 loss 装饰器如 CDG 已安装则显式审查并组合 opt-in wrapper，而非覆写。确认未启用 SURE 时原始模型行为不变。
4. 核对候选数学：环半径2/3，有效位置16/24；实际使用 dense mask 计算。Y=Y0+0.1*Wo(g1 R1+g2 R2)。Wo 必须线性、无 bias/BN/activation，候选采样点投影与密集四模式计算等价。p=softmax(logits)，g1=p10+p11,g2=p01+p11；模式概率相关性不完全可辨识。温度/间隔阈值和辅助权重不是已优化。固定模式0.5/0.5；静态模式4个可学习常数；动态使用共享局部描述符；尺度模式增加 log2 sqrt(normalized w*h) 预测，且仅用预测值路由。第一版没有单独的推理 objectness head，前景监督由共享 probe 承担。不要添加未经授权的新变量。

## B. 测试与实现验收

- 运行本地15项 tests；在实际 fork 生成8组配置。真实整网128和640前向、至少2图含正常、边界、小/中/大框、多目标同 cell、无标签；FP32与CUDA AMP。验证所有 HNP、probe、scale 和 route 参数在适当阶段有有限梯度，不能只检查 not None：报告梯度范数、相对更新、门值饱和、probe 分类/几何/scale loss；零初始化 route head 允许 shared trunk 第一步梯度为0，后续须检查。检查 hard negatives 在所有 GT 扩展框外；人工抽样漏标，不能将可能真实目标无条件当负样本。
- 对每个 E2–E7，四模式共享同一 probe、采样坐标、监督目标和损失权重。probe 全模式训练，q=softmax(-stopgrad(ell)/T)，KL 禁止反传到 probe 或标签构造；warmup10 + ramp10，低间隔 confidence 不重新归一。检查效用 loss 开启前后实测梯度及损失比例，必要时提出**统一**调权方案，不针对某一实验私自调参。E1 单模式不是严格等效四模式对照，写明；E2–E7 路由头参数差异也要报告。
- CUDA full network smoke、保存/加载可信 checkpoint、EMA、strip_aux 的 eval 输出逐项一致、验证时无训练 cache、无残留 autograd graph。strip 只删除 probe，不能删除推理需要的 scale head。测试 model.fuse() 前后误差、实际 THOP 是否漏计 masked ring、pool、softmax 和 scatter。密集执行不能宣称稀疏加速。
- 若用户要求严格配对随机初始化：初始化共同 R18 scratch 状态，按节点映射仅复制原生层参数和 buffers，保证初始原生权重一致并记录 hash；新模块随机初始化；不得引入任何已经训练过的外部权重。否则报告 seed 相同不保证初始权重逐元素一致。
- 验收失败立即停止并报告，不以更换研究机制掩盖错误。可修复具体工程 bug；提供 diff 与修复原因。完成 `SMOKE_REPORT.md`、`PROTOCOL.md`、`AUDIT.md`。

## C. 固定八组矩阵

GPU0 E0_R18_Baseline；GPU1 E1_R18_Aux；GPU2 E2_Fixed_HNP；GPU3 E3_Static_HNP；GPU4 E4_Dynamic_HNP；GPU5 E5_Scale_HNP；GPU6 E6_Utility_HNP；GPU7 E7_SURE_HNP。

使用实际历史 R18 的 batch、imgsz、优化器、lr、weight_decay、warmup、数据增强、EMA、AMP、patience 与 seed。初始脚本默认 640、150、batch8、AdamW、1e-4、lrf1、seed0、AMP off、pretrained=False；如实际 args 不同，统一更正并记录。只使用 train 训练；val 选 best；test 在结构/超参冻结之后才评估。不要将 test 当 val 或凭 test 选模型。

执行（在用户批准后）：
`APPROVE_RUN=1 GPUS=0,1,2,3,4,5,6,7 EPOCHS=150 DATA=dataset/DUT-Anti-UAV.yaml bash SURE_HNP_Suite/launch_8.sh`

如需先短跑，用 ONLY=E0,E7、GPUS=0,1、EPOCHS=2 验证实际 dataset loss，但必须使用独立项目目录，不把短跑性能作为效果结论。生成独立完整日志，不覆盖历史 runs。正式实验至少3 seed 才宣称稳定。

## D. 机制验证而非只报 mAP

1. 总体 val AP50、AP75、AP90、AP50:95、P/R、标准 COCO APs/m/l。按照实际输入经过预处理的 sqrt(w*h) 0–8/8–16/16–32/32–96/96+ 分组；与标准原图COCO面积区分。报告组内实例数、缺少样本时不作结论。复杂背景人工分组且匹配尺度。用已保存预测做误检/漏检/定位分解，不能仅凭可视化证明背景抑制。
2. 记录 scale MAE、q 的损失极差/熵、KL、p 的空间和图间方差、按正负及尺度分组 near/far gate，训练全 epoch 加权统计（包内默认只输出最后一个 batch，需聚合）。按相同尺度比较不同背景。困难负样本标签抽检。给出 proxy q 与真实检测干预的相关性；不能直接称代理效用为因果效用。
3. `tools/route_eval.py` 完整 val 比较 learned、00、10、01、11、mean、shuffle。确保路由 override 真正到达 validator 实际推理模型（检查 forward hook 与权重记录；若 validator 重新创建模型，修复该工具再运行）。对 shuffle 用多个 seed，记录均值。E2–E7 共享环但 probe 训练不等于所有模式整网训练，干预仅为敏感性分析。
4. 以相同 GPU、CUDA、torch、输入尺寸和部署融合策略测 Params（train/deploy）、GFLOPs（声明 MAC=2FLOPs；自定义算子漏计单列）、FP32 b1、FP16 b1/b16 真实 latency/FPS、峰值显存、训练时间。30 warmup,100 iters,3 repeats，报告中位数及差异。包内 host_smoke 是 unfused quick benchmark；另按原项目 fused benchmark 规范执行。禁止用参数数量代替延迟。
5. 核心对照 E1−E0、E3−E2、E4−E3、E5−E4、E6−E4、E7−E5/E6。若 E4 不优于 E3、效用监督无收益或 learned 与 mean/shuffle 无明显差异，如实判断当前假设未获支持。不要为了凑创新点强行增加 P2/P5 或 Neck 模块。第二阶段仅在第一阶段有稳定证据后提出，需另行设计与批准。

最终交付：可复现代码、git diff、配置/日志、资源表、错误分解、机制对照和未解决问题。不要预测 mAP，不伪造运行结果，不声称已证明原创性或因果关系。当前压缩包 CPU 单元测试通过，真实 host/GPU 尚未测试，必须由你完成接入验证。
