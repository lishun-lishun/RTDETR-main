# UAV_R18Budget_8Backbones_Suite: 8 Literature-Grounded Pure-Scratch Backbones at R18 Budget

## 1. Core Design Guarantees
- **100% Pure From Scratch (`pretrained=False`)**: Zero external pretrained weights.
- **R18 Speed & Parameter Budget (`<= 19.87M Params, <= 58.01 GFLOPs, <= 1.05x R18 Latency`)**: Reallocates R18's redundant `512ch` `P5` budget into wide high-resolution `P2/P3/P4` stages (`[64, 144~160, 256, 352~384]`) on an unattenuated (`gamma=1.0`, `ReLU`) Phase-Preserving ResNet-D highway.
- **100% Locked `anti_detr_default.yaml` (`0.707` Pure-FP32 Protocol)** + Untouched Native RT-DETR Neck & 3-Scale `RTDETRDecoder`.

## 2. Server Commands (`4090-63`)

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main
git pull origin codex/uav-research-integration
python UAV_R18Budget_8Backbones_Suite/install.py --apply
python UAV_R18Budget_8Backbones_Suite/prepare_configs.py

# Optional 2-minute speed, FLOPs & Step-1 gradient gate on an idle 4090
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python -u UAV_R18Budget_8Backbones_Suite/speed_gate.py --imgsz 640 --nc 1 --repeat 3

# Launch all 8 new backbones across 8 GPUs (1 GPU = 1 standalone non-DDP model)
mkdir -p Final_UAV_R18Budget8/DUT-Anti-UAV/_logs
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u UAV_R18Budget_8Backbones_Suite/train_queue.py \
  --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml \
  --gpus 0,1,2,3,4,5,6,7 --only all --force-restart --execute \
  > Final_UAV_R18Budget8/DUT-Anti-UAV/_logs/_master_queue.log 2>&1 </dev/null &

# Unified evaluation after training completes (auto-pairs 00_Baseline_R18)
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python -u UAV_R18Budget_8Backbones_Suite/eval_8exps.py \
  --project Final_UAV_R18Budget8/DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml \
  --split test --imgsz 640 --batch 8 --repeat 3 --min-epochs 50
```
