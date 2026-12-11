# 给 Code Agent：Exp32 四种 Backbone 配套 Neck 实现集成与验证

## 任务
当前仓库 lishun-lishun/RTDETR-main，分支 codex/uav-research-integration。参考提交 505e8b71041aeb5d8945adff89d4494f0903bfe7。将本压缩包中的 Exp32_Cooperative_Neck 集成到仓库，完成12种独立 Neck 的真实检测器验证和可复现实验入口。不要另写一套只有名称相同的模块；不得用固定门控代替 ND1 的真实需求状态，不得用重新编码的普通特征替代 NC2 的真实缓存，也不得用原 L2 每层固定 Top-K 冒充 NL2 的全局预算。允许修复必要工程兼容性，所有修改记录在 AUDIT_REPORT.md，保留原逻辑和全部实验权重。**不自动启动正式150 Epoch训练，不自动提交或推送。**

## 一、源码审计
读取真实 `ultralytics/nn/modules/hrnet_lite_suite.py`、`exp28_plus.py`、`exp32_demand.py`、`Exp32_Demand_Fusion/{ops,specs,trainer,train,verify,benchmark}.py`、`ultralytics/nn/tasks.py` 及 `RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml`。对照 install.py 中 Git blob SHA。当前代码只允许修改 tasks.py 的模型注册，不影响旧版解析器和已有 checkpoint。已有 Demand Fusion 训练尚在运行时，不修改原 checkout；用独立工作树/环境验证。不得静默更新 hash 或旧 run 的 launch.json。

## 二、实现核对
- NR1 删除四个 RepC3、四个 Concat、两次 Upsample、两次 PAN 下采样；仅三个独立投影及原生 AIFI。它是无 CCFM 对照。
- NR2：S=E(G5−E5)，20²低维32ch编码一次，分别上采样读入 P3/P4，残差增益可学习。
- NR3：中间网格32ch编码；四条相邻尺度的 Rji=Zj−Hji(Zi)，残差注入；L_pred=mean L1(Hji(Zi),stopgrad(Zj))，weight=.02；NR3_noaux 去掉辅助损失但保留结构。不得将 residual 称为已证实独立信息；监控方差、预测误差、残差能量和目标贡献，防止 encoder collapse。
- NL1：从真实完成的 L2 validation-best best.pt/EMA 读取 Stage3/4 实际路由（8/4），路径选择必须按时间顺序传播，不允许单纯用邻接矩阵求全局静态连通性。固定拓扑新训练（不载入训练后的检测器权重），用 LF0 原生 Neck 作为严格对照。六条补偿候选分别训练，额外训练零补偿边 NL1（--edges none）作为严格边际增益对照，基于相对零边模型的 val mAP50:95 pp 增益减去延迟代价选至多两条；默认结构启发式必须明确标记 NOT_VALIDATED，不能写成已经验证。最终组合重新验证。LF0 使用同一个冻结 Backbone 路由，不改变 Native Neck。
- NL2：24个原始 Backbone 候选 +6个 Neck 同步有向候选，共30 logits。全局 MAC 预算统一单位、默认候选映射总 MAC×.5；硬 mask 必须满足成本上限。当前采用 score 排序的可行前缀，而非最优背包；保留这一语义或另建变体记录。STE 训练所有候选；成本代理 .02；禁止声称训练时跳过未选路径。部署真正删除不选 Conv/BN/read/gain，移除 joint router，不保留伪零边。部署前后预测等价；L2 原阶段预算只用于初始排序，不再单独约束。记录全局预算、实际 MAC、各 stage 数量、每轮路径稳定性和 EMA 差异。
- NL3：仅 G5→P3 的32ch直接桥，P4独立，不再原生 CCFM。与 NR2 的 AIFI 差分广播不同。
- ND1：D3 Stage4 最后一次 FeatureBank 真实 w[B,3,H,W]，顺序为两个其他尺度及 Null。复现实际 D3 读写顺序和原始输出，live tensor 传递，不用 diagnostic mean/CPU。Neck 当前 query/key score + learnable log(w) prior；prior zero-init；新一轮可覆盖历史需求。ND1_noprior 对照。同一图前向局部状态，无跨 batch cache。
- ND2：P3 原始和中心-邻域差分共同生成 query，P4/G5 keys/values，Null；只更新 P3；不强制前景激活必须大于背景。
- ND3：F3=[raw36, learned28, semantic192]，直接保证 F3 入口前36ch等于 raw P3；原生 Decoder 自身投影仍存在，不能声称整网无损或真实统计解耦。
- NC1/2/3：C3 最后一轮缓存对应最后 residual read 之前的特征。NC1 用4ch probes 估计偏差，训练期 full encoder oracle 计算相对误差 log1p 标靶，校准损失 .02；推理不运行 oracle。NC1_noaux。NC2 直接读预读缓存并补充 AIFI 差分，不重新生成完整 memory。NC3 重用原 C3 低秩 encoder U,V（rank4），M_new=M+UV(A(P_final)-A(X_pre_read))，另加16ch AIFI delta 到 M5。确认低秩近似而非数学全秩等价。禁止将 state 以 module 属性保存 activation graph，避免 EMA/deepcopy/显存泄漏。所有状态显式在当前 forward 内传递。

## 三、控制变量与实验矩阵
四组已有 R0/L2/D3/C3 N0 均保持 slim_exp32，AIFI[512,8]，Decoder 256 dim / 300 queries / 3 layers，输出80/40/20。新 Neck 同样保留上述 AIFI/Decoder 接口。原 Native Loss 无其他 patch；NR3/NC1 仅明确新增辅助 loss，L2 仍保留原成本约束，NL2 仅使用全局成本约束。固定150 epochs、batch8、imgsz640、AdamW、lr0 1e-4、lrf .1、warmup5、cosine、AMP、无 mosaic/mixup/copy-paste、相同 W18 预训练、seed0。所有新模型从头配对初始化。核对未改变的 Backbone tensor、AIFI、Decoder 逐项相等（考虑冻结路由缺失项和 ND3 P3 projection 差异），不得仅靠同 seed 声称相同。最终候选 seed0/1/2，独立 val/test，严格比较新 N0/已有 N0 的 provenance。

主12实验 NR1/2/3 NL1/2/3 ND1/2/3 NC1/2/3；6跨模型对照 L2_NR1,L2_NR2,D3_NR1,D3_NR2,C3_NR1,C3_NR2；固定路由 LF0；机制对照 NR3_noaux,ND1_noprior,NC1_noaux。22新实验+4旧N0，总26；NL1额外6个单边及1个零边验证 probe 另计。不得混用 paper_native 或原08。NL1 和 LF0 拓扑来自同一真实 plan，plan hash/预算进入实验名称。所有输出与原目录隔离。生成配置前确认源码版本；不能复用同名权重目录。暂不实现 resume 或 warm-start，除非另行验证完整优化器及架构一致性。

## 四、必须完成的实际验证
1. CPU 原始算子测试 + exact upstream ops test-double（已提供，但不是实际集成证据）。
2. 实际 `python -m Exp32_Cooperative_Neck.verify --exp all --device cuda:0 --imgsz 160 --backward`。逐项修复报错，不能通过删断言或放宽容差掩盖问题。NL1/LF0 synthetic topology 仅限 smoke；正式 plan 必须来自真实已完成 L2。
3. 640×640 全模型输出、空/非空 GT、AMP 3步优化、EMA、checkpoint reload、重复 fuse。断言 D3/C3 helper 在相同输入、权重、模式下 raw backbone 输出与原版一致，检查 train/eval/AMP。检查模型 parser 是否错误触发 `hasattr(m,'backbone')`，确认 Decoder 输入正确。核对 torch2.3.1、CUDA12.1、fork AIFI/Conv/RTDETRTrainer 接口。检查辅助损失真实加到总 loss，eval不计算 oracle。记录实际新增参数梯度和更新；NL2 inactive edge 无梯度允许但 logits 和激活路径必须更新，提供单独 forced mask 算子测试。验证 ND1 prior 更新后 history 影响输出。验证 NC1/2/3 不跨图污染，真实 memory 更新前后误差。验证 ND3 原36ch exact bypass。
4. L2/NL2 deploy 物理删除前后完整预测集合一致，记录具体保留路径，检查无残留 unused 算子和 logits。真实 fork `fuse()` 重入，AIFI/Neck BN fusion。验证保存/加载可信 checkpoint 的 class import。若 FP32 预测有 query 重排，使用匈牙利集合匹配，同时明确容差及最大误差，不做宽松兜底。
5. 在独立 smoke 目录运行至少一轮真实小数据训练（如2 epochs、只在用户允许/空闲GPU时）；不允许自动正式训练。保留全部日志；若无GPU/数据，明确标记未验证而不是假造报告。
6. 原始 N0 评估的严格 hash 检查可能因 tasks.py 注册变化拒绝旧 run，使用原 checkout 评价旧权重，不篡改旧 launch.json。新 benchmark 可显式统一加载所有可信 checkpoint。正式评估只用已完成150epoch validation-best，不自动扫描历史、不使用 test 选架构。
7. 性能报告必须包含 deploy Params、同一 FLOPs profiler（注明不支持算子）、FP32 b1、FP16 b1、FP16 b16 median/p95、同一GPU空闲条件；尽量补充 backbone/Neck/AIFI/Decoder分段时延、GPU kernel及内存访问。使用 APsmall、真实像素短边分桶 <4/[4,8)/[8,16)/[16,32)/≥32、AP75/85/90、中心/宽高误差、困难背景 false positives、Encoder Top300 Recall（与最终 Decoder recall 分开）。在 val 上比较机制诊断；不要用固定高频/均值强度替代前景真值。补充研究诊断时不要改变本轮网络和训练配方。

## 五、最终交付
输出 `AUDIT_REPORT.md`、验证日志、实现差异清单、配置与结果路径列表、12组单卡训练命令、6组 cross 与辅助对照命令、NL1 plan/单边 probe 工作流、NL2 真实部署转换及预算检查、可复现实验说明。明确哪些通过实际 GPU、哪些仅CPU/测试替身通过、哪些尚未做。不要自动启动所有150 Epoch任务，不要自动 git commit/push。评估/测速报告使用相同单位，不能直接比较不同历史 FLOPs 统计值。若用户只要先训练一批，建议 R0+NR1/NR2、L2+NL3/NL2、D3+ND1/ND2、C3+NC2/NC3；实际按GPU空闲分配。
