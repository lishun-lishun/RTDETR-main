"""SPARC: training-only fixes for confidence ranking failures of tiny UAVs in RT-DETR-R18.

PTQ   pixel-tolerant quality target for the IoU-aware classification loss.
CA-DN clutter-aware denoising: far-from-GT encoder peaks as denoising negatives.

Neither adds parameters or inference work; saved checkpoints are plain RT-DETR.
"""
