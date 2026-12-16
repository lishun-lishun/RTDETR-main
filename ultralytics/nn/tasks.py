# >>> [IMP3_V2_BEGIN] >>>
from ultralytics.nn.modules.imp3_v2 import (
    IMRDenseSupDecoder,
    LDCQuerySelDecoder,
    MRFDeformDecoder,
    SubPixelFDRDecoder,
)
# <<< [IMP3_V2_END] <<<
# >>> [IMP3_INNOVATIONS_BEGIN] >>>
from ultralytics.nn.modules.imp3_innovations import SaliencyRTDETRDecoder
# <<< [IMP3_INNOVATIONS_END] <<<
# >>> [NECK_V2_BEGIN] >>>
from ultralytics.nn.modules.neck_v2 import (
    AbsorbedScaleAdd,
    CachedFlashAIFI,
    CoarseBandFuse,
    ConvBNAct,
    HermiteStarCrossFusion,
    LaplacianDetailPreservingP3,
    OrthogonalSubspaceFusion,
    PartialSingleHeadAIFI,
    PolyphaseTransposeUpsample,
    RationalL2Downsample,
    RepAntiAliasDown,
    RepAsymPlainStage,
    RepIdentityStage,
    SoftSNREnergyCalibrator,
    SPCFuseP3,
    SPCFuseP4,
    SPCFuseP5,
)
# <<< [NECK_V2_END] <<<
# >>> [NECK_V3_BEGIN] >>>
from ultralytics.nn.modules.neck_v3 import (
    CrossDiffStarGate,
    FastCachedAIFI,
    GDDistributeInject,
    GlobalGatherEncoder,
    HighFreqProtectedC3,
    IdRepC3,
    IdRepConv,
    PKIAsymRepC3,
    PKIRepBlock,
    PreDecoderSNRCalibrator,
    RepDWConv5x5,
    SPDPeakDown,
    SubPixelALPFUpsample,
)
# <<< [NECK_V3_END] <<<
# >>> [NECK_INNOVATIONS_BEGIN] >>>
from ultralytics.nn.modules.neck_innovations import (
    LocalContrastEnhance,
    LCDRepPConvC3,
    StarRepC3,
    DySampleLite,
    SemanticGate,
    DyTStripAIFI,
    MaxConvDown,
    RepEdgeBlock,
    RepEdgeC3,
    RepEdgeAntiAliasDown,
    SemGateFuse,
)
# <<< [NECK_INNOVATIONS_END] <<<
# >>> [EXP33_ANTICOLLAPSE_BEGIN] >>>
from ultralytics.nn.modules.exp33_anticollapse import FCGHaarDownsample, AntiCollapseRTDETRDecoder
# <<< [EXP33_ANTICOLLAPSE_END] <<<
# >>> [EXP28_PLUS_BEGIN] >>>
# Geometry K01-K08
from UAV_Geometry_8Backbones_Suite.backbones import (
    K01_LatePyramidNet,
    K02_MeanConsistentNet,
    K03_BipolarNet,
    K04_RevStageNet,
    K05_CovarianceNet,
    K06_ScaleCommutatorNet,
    K07_MomentAlignedNet,
    K08_TransportNet,
)
from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from ultralytics.nn.modules.band_native import BandRepStarFast, NativeResidualFusion
from ultralytics.nn.modules.hrnet_detail import DetailReadoutHRNet, GuidedCellUpsample
# <<< [EXP28_PLUS_END] <<<
# >>> [ID_REALLOC_R18_BEGIN] >>>
from R18_IDRealloc_Suite.id_realloc_r18 import IDReallocResNet18
# <<< [ID_REALLOC_R18_END] <<<

# >>> [EXP6_SPEED_BEGIN] >>>
from ultralytics.nn.modules.exp6_speed import HRNetStarFast
# <<< [EXP6_SPEED_END] <<<
# >>> [NECK_ARENA_BEGIN] >>>
from ultralytics.nn.modules.neck_arena import (
    GatherDistributeGate,
    OrthogonalFreqFilter,
    HiLoLinearAIFI,
    StarC3,
    MultiScaleContrastModule,
)
# <<< [NECK_ARENA_END] <<<
# >>> [SFGD_NECK_BEGIN] >>>
from ultralytics.nn.modules.sfgd_neck import FreqDecoupledBridge, SoftplusZeroConcatFusion, DualFreqAIFI
# <<< [SFGD_NECK_END] <<<
# >>> [HRNET_LITE_SUITE_BEGIN] >>>
from ultralytics.nn.modules.hrnet_lite_suite import (
    BaseHRNetV2W18,
    HRNetPruneS4,
    HRNetPConvRep,
    HRNetStarRep,
    FastHRNetBackbone,
    StarHRFastBackbone,
    StarHRBalancedBackbone,
    StarHRTurboBackbone,
    SlimGhostRepC3,
    RepGhostC3,
    HaarDownsample,
)
# <<< [HRNET_LITE_SUITE_END] <<<
# >>> [RTHRNET_W18_BEGIN] >>>
from ultralytics.nn.modules.rt_hrnet import RTHRNetW18, RTHRNetW18Fast, RTHRNetW18Balanced
# <<< [RTHRNET_W18_END] <<<
# >>> [UAV_PAPER_INNOVATIONS_BEGIN] >>>
from ultralytics.nn.uav_innovations import (
    WCASFP,
    ShallowEllipseAuxLoss,
    FAGAFusion,
    UADCRDecoder,
    SAHNWDRTDETRLoss,
    DMBARepC3,
    DMBABlock,
    SSSCRepC3,
    SSSCLite,
    GLRoIDecoder,
    UAVDenseO2OAugmenter,
    AuxO2MRTDETRLoss,
    SAFDRDecoder,
    AWLSDDistillLoss,
    TOLFDecoder,
    TOLFUncertaintyLoss,
    DySample2x,
    HWDDownsample,
    SMAIFI,
    WCASFPv2,
    DMBASCRepC3,
    ZeroShiftSignedClutterGate,
    CAUADDecoder,
)
# <<< [UAV_PAPER_INNOVATIONS_END] <<<
# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.nn.backbone.lsnet import SKA
import contextlib
from copy import deepcopy
from pathlib import Path

import timm
import torch
import torch.nn as nn

from ultralytics.nn.modules import *
from ultralytics.nn.modules.scre_splf_loss import auxiliary_losses
from ultralytics.nn.extra_modules import *
from ultralytics.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER, colorstr, emojis, yaml_load
from ultralytics.utils.checks import check_requirements, check_suffix, check_yaml
from ultralytics.utils.loss import v8ClassificationLoss, v8DetectionLoss, v8PoseLoss, v8SegmentationLoss
from ultralytics.utils.plotting import feature_visualization
from ultralytics.utils.torch_utils import (fuse_conv_and_bn, fuse_deconv_and_bn, initialize_weights, intersect_dicts,
                                           make_divisible, model_info, scale_img, time_sync)

from ultralytics.nn.backbone.convnextv2 import *
from ultralytics.nn.backbone.fasternet import *
from ultralytics.nn.backbone.efficientViT import *
from ultralytics.nn.backbone.EfficientFormerV2 import *
from ultralytics.nn.backbone.VanillaNet import *
# from ultralytics.nn.backbone.revcol import *
from ultralytics.nn.backbone.lsknet import *
from ultralytics.nn.backbone.SwinTransformer import *
from ultralytics.nn.backbone.repvit import *
from ultralytics.nn.backbone.CSwimTramsformer import *
from ultralytics.nn.backbone.UniRepLKNet import *
from ultralytics.nn.backbone.TransNext import *
from ultralytics.nn.backbone.rmt import *
from ultralytics.nn.backbone.pkinet import *
from ultralytics.nn.backbone.mobilenetv4 import *
from ultralytics.nn.backbone.starnet import *
from ultralytics.nn.extra_modules.mobileMamba.mobilemamba import *
from ultralytics.nn.backbone.MambaOut import *
from ultralytics.nn.backbone.overlock import *
from ultralytics.nn.backbone.lsnet import *

try:
    import thop
except ImportError:
    thop = None


class BaseModel(nn.Module):
    """The BaseModel class serves as a base class for all the models in the Ultralytics YOLO family."""

    def forward(self, x, *args, **kwargs):
        """
        Forward pass of the model on a single scale. Wrapper for `_forward_once` method.

        Args:
            x (torch.Tensor | dict): The input image tensor or a dict including image tensor and gt labels.

        Returns:
            (torch.Tensor): The output of the network.
        """
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, visualize=False, augment=False):
        """
        Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool):  Print the computation time of each layer if True, defaults to False.
            visualize (bool): Save the feature maps of the model if True, defaults to False.
            augment (bool): Augment image during prediction, defaults to False.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize)

    def _predict_once(self, x, profile=False, visualize=False):
        """
        Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool):  Print the computation time of each layer if True, defaults to False.
            visualize (bool): Save the feature maps of the model if True, defaults to False.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        y, dt = [], []  # outputs
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
        return x

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference."""
        LOGGER.warning(f'WARNING ⚠️ {self.__class__.__name__} does not support augmented inference yet. '
                       f'Reverting to single-scale inference instead.')
        return self._predict_once(x)

    def _profile_one_layer(self, m, x, dt):
        """
        Profile the computation time and FLOPs of a single layer of the model on a given input. Appends the results to
        the provided list.

        Args:
            m (nn.Module): The layer to be profiled.
            x (torch.Tensor): The input data to the layer.
            dt (list): A list to store the computation time of the layer.

        Returns:
            None
        """
        if type(x) is tuple:
            x = list(x)
        c = m == self.model[-1] and isinstance(x, list)  # is final layer list, copy input as inplace fix
        if type(x) is list:
            bs = x[0].size(0)
        else:
            bs = x.size(0)
        flops = thop.profile(m, inputs=[x.copy() if c else x], verbose=False)[0] / 1E9 * 2 / bs if thop else 0  # FLOPs
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f'{dt[-1]:10.2f} {flops:10.2f} {m.np:10.0f}  {m.type}')
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True):
        """
        Fuse the `Conv2d()` and `BatchNorm2d()` layers of the model into a single layer, in order to improve the
        computation efficiency.

        Returns:
            (nn.Module): The fused model is returned.
        """
        # >>> [HRNET_LITE_FUSE_BEGIN] >>>
        for _m in self.model.modules():
            if hasattr(_m, "switch_to_deploy") and callable(_m.switch_to_deploy):
                _m.switch_to_deploy()
        for _p in self.parameters():
            _p.requires_grad = False
        # <<< [HRNET_LITE_FUSE_END] <<<
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, 'bn'):
                    if isinstance(m, Conv2):
                        m.fuse_convs()
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                    delattr(m, 'bn')  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvTranspose) and hasattr(m, 'bn'):
                    m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
                    delattr(m, 'bn')  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvNormLayer) and hasattr(m, 'norm'):
                    m.conv = fuse_conv_and_bn(m.conv, m.norm)  # update conv
                    delattr(m, 'norm')  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if hasattr(m, 'switch_to_deploy'):
                    m.switch_to_deploy()
            for p in self.parameters():
                p.requires_grad = False
            self.info(verbose=verbose)

        return self

    def is_fused(self, thresh=10):
        """
        Check if the model has less than a certain threshold of BatchNorm layers.

        Args:
            thresh (int, optional): The threshold number of BatchNorm layers. Default is 10.

        Returns:
            (bool): True if the number of BatchNorm layers in the model is less than the threshold, False otherwise.
        """
        bn = tuple(v for k, v in nn.__dict__.items() if 'Norm' in k)  # normalization layers, i.e. BatchNorm2d()
        return sum(isinstance(v, bn) for v in self.modules()) < thresh  # True if < 'thresh' BatchNorm layers in model

    def info(self, detailed=False, verbose=True, imgsz=640):
        """
        Prints model information.

        Args:
            detailed (bool): if True, prints out detailed information about the model. Defaults to False
            verbose (bool): if True, prints out the model information. Defaults to False
            imgsz (int): the size of the image that the model will be trained on. Defaults to 640
        """
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        """
        Applies a function to all the tensors in the model that are not parameters or registered buffers.

        Args:
            fn (function): the function to apply to the model

        Returns:
            (BaseModel): An updated BaseModel object.
        """
        self = super()._apply(fn)
        m = self.model[-1]  # Detect()
        if isinstance(m, (Detect, Segment)):
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        """
        Load the weights into the model.

        Args:
            weights (dict | torch.nn.Module): The pre-trained weights to be loaded.
            verbose (bool, optional): Whether to log the transfer progress. Defaults to True.
        """
        model = weights['model'] if isinstance(weights, dict) else weights  # torchvision models are not dicts
        csd = model.float().state_dict()  # checkpoint state_dict as FP32
        csd = intersect_dicts(csd, self.state_dict())  # intersect
        self.load_state_dict(csd, strict=False)  # load
        if verbose:
            LOGGER.info(f'Transferred {len(csd)}/{len(self.model.state_dict())} items from pretrained weights')

    def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on
            preds (torch.Tensor | List[torch.Tensor]): Predictions.
        """
        if not hasattr(self, 'criterion'):
            self.criterion = self.init_criterion()

        preds = self.forward(batch['img']) if preds is None else preds
        return self.criterion(preds, batch)

    def init_criterion(self):
        """Initialize the loss criterion for the BaseModel."""
        raise NotImplementedError('compute_loss() needs to be implemented by task heads')


class DetectionModel(BaseModel):
    """YOLOv8 detection model."""

    def __init__(self, cfg='yolov8n.yaml', ch=3, nc=None, verbose=True):  # model, input channels, number of classes
        """Initialize the YOLOv8 detection model with the given config and parameters."""
        super().__init__()
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml['ch'] = self.yaml.get('ch', ch)  # input channels
        if nc and nc != self.yaml['nc']:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml['nc'] = nc  # override YAML value
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.names = {i: f'{i}' for i in range(self.yaml['nc'])}  # default names dict
        self.inplace = self.yaml.get('inplace', True)

        # Build strides
        m = self.model[-1]  # Detect()
        if isinstance(m, (Detect, Segment, Pose)):
            s = 256  # 2x min stride
            m.inplace = self.inplace
            forward = lambda x: self.forward(x)[0] if isinstance(m, (Segment, Pose)) else self.forward(x)
            m.stride = torch.tensor([s / x.shape[-2] for x in forward(torch.zeros(1, ch, s, s))])  # forward
            self.stride = m.stride
            m.bias_init()  # only run once
        else:
            try:
                self.model.eval()
                m.training = True
                # This construction-time probe must not leave an autograd graph
                # attached to a module: ModelEMA deep-copies the model later.
                with torch.no_grad():
                    self.forward(torch.zeros(2, ch, 640, 640))
            except (RuntimeError, ValueError) as e:
                if 'Not implemented on the CPU' in str(e) or 'Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)' in str(e) or \
                'CUDA tensor' in str(e) or 'is_cuda()' in str(e) or 'carafe_forward_impl' in str(e) or 'Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)' in str(e):
                    self.model.to(torch.device('cuda'))
            except Exception:
                pass
            self.stride = torch.Tensor([32])  # default stride for i.e. RTDETR

        # Init weights, biases
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info('')

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference and train outputs."""
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = super().predict(xi)[0]  # forward
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, -1), None  # augmented inference, train

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        """De-scale predictions following augmented inference (inverse operation)."""
        p[:, :4] /= scale  # de-scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        """Clip YOLO augmented inference tails."""
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
        g = sum(4 ** x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[-1] // g) * sum(4 ** x for x in range(e))  # indices
        y[0] = y[0][..., :-i]  # large
        i = (y[-1].shape[-1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][..., i:]  # small
        return y

    def init_criterion(self):
        """Initialize the loss criterion for the DetectionModel."""
        return v8DetectionLoss(self)


class SegmentationModel(DetectionModel):
    """YOLOv8 segmentation model."""

    def __init__(self, cfg='yolov8n-seg.yaml', ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 segmentation model with given config and parameters."""
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the SegmentationModel."""
        return v8SegmentationLoss(self)


class PoseModel(DetectionModel):
    """YOLOv8 pose model."""

    def __init__(self, cfg='yolov8n-pose.yaml', ch=3, nc=None, data_kpt_shape=(None, None), verbose=True):
        """Initialize YOLOv8 Pose model."""
        if not isinstance(cfg, dict):
            cfg = yaml_model_load(cfg)  # load model YAML
        if any(data_kpt_shape) and list(data_kpt_shape) != list(cfg['kpt_shape']):
            LOGGER.info(f"Overriding model.yaml kpt_shape={cfg['kpt_shape']} with kpt_shape={data_kpt_shape}")
            cfg['kpt_shape'] = data_kpt_shape
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the PoseModel."""
        return v8PoseLoss(self)


class ClassificationModel(BaseModel):
    """YOLOv8 classification model."""

    def __init__(self, cfg='yolov8n-cls.yaml', ch=3, nc=None, verbose=True):
        """Init ClassificationModel with YAML, channels, number of classes, verbose flag."""
        super().__init__()
        self._from_yaml(cfg, ch, nc, verbose)

    def _from_yaml(self, cfg, ch, nc, verbose):
        """Set YOLOv8 model configurations and define the model architecture."""
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml['ch'] = self.yaml.get('ch', ch)  # input channels
        if nc and nc != self.yaml['nc']:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml['nc'] = nc  # override YAML value
        elif not nc and not self.yaml.get('nc', None):
            raise ValueError('nc not specified. Must specify nc in model.yaml or function arguments.')
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.stride = torch.Tensor([1])  # no stride constraints
        self.names = {i: f'{i}' for i in range(self.yaml['nc'])}  # default names dict
        self.info()

    @staticmethod
    def reshape_outputs(model, nc):
        """Update a TorchVision classification model to class count 'n' if required."""
        name, m = list((model.model if hasattr(model, 'model') else model).named_children())[-1]  # last module
        if isinstance(m, Classify):  # YOLO Classify() head
            if m.linear.out_features != nc:
                m.linear = nn.Linear(m.linear.in_features, nc)
        elif isinstance(m, nn.Linear):  # ResNet, EfficientNet
            if m.out_features != nc:
                setattr(model, name, nn.Linear(m.in_features, nc))
        elif isinstance(m, nn.Sequential):
            types = [type(x) for x in m]
            if nn.Linear in types:
                i = types.index(nn.Linear)  # nn.Linear index
                if m[i].out_features != nc:
                    m[i] = nn.Linear(m[i].in_features, nc)
            elif nn.Conv2d in types:
                i = types.index(nn.Conv2d)  # nn.Conv2d index
                if m[i].out_channels != nc:
                    m[i] = nn.Conv2d(m[i].in_channels, nc, m[i].kernel_size, m[i].stride, bias=m[i].bias is not None)

    def init_criterion(self):
        """Initialize the loss criterion for the ClassificationModel."""
        return v8ClassificationLoss()


# >>> CDG_SUITE_BEGIN >>>
from ultralytics.nn.modules.cdg_host import CDGStage, CDGProtectedFuse, GeometryBridge, AuxTap, cdg_loss_wrapper
# <<< CDG_SUITE_END <<<

# >>> SURE_HNP_SUITE >>>
from SURE_HNP_Suite.modules.sure_core import SureHNP, SureTap, sure_loss_wrapper
# <<< SURE_HNP_SUITE <<<

class RTDETRDetectionModel(DetectionModel):
    """
    RTDETR (Real-time DEtection and Tracking using Transformers) Detection Model class.

    This class is responsible for constructing the RTDETR architecture, defining loss functions, and facilitating both
    the training and inference processes. RTDETR is an object detection and tracking model that extends from the
    DetectionModel base class.

    Attributes:
        cfg (str): The configuration file path or preset string. Default is 'rtdetr-l.yaml'.
        ch (int): Number of input channels. Default is 3 (RGB).
        nc (int, optional): Number of classes for object detection. Default is None.
        verbose (bool): Specifies if summary statistics are shown during initialization. Default is True.

    Methods:
        init_criterion: Initializes the criterion used for loss calculation.
        loss: Computes and returns the loss during training.
        predict: Performs a forward pass through the network and returns the output.
    """

    def __init__(self, cfg='rtdetr-l.yaml', ch=3, nc=None, verbose=True):
        """
        Initialize the RTDETRDetectionModel.

        Args:
            cfg (str): Configuration file name or path.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes. Defaults to None.
            verbose (bool, optional): Print additional information during initialization. Defaults to True.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        # DetectionModel stores the resolved class count in yaml, while RT-DETR
        # criterion construction (including opt-in UAV losses) reads self.nc.
        self.nc = self.yaml['nc']
        tiny = self.yaml.get("tiny_uav") or {}
        if tiny and isinstance(self.model[-1], TinyUAVDecoder):
            self.model[-1].configure(tiny)

    def init_criterion(self):
        """Initialize the loss criterion for the RTDETRDetectionModel."""
        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        tiny = self.yaml.get("tiny_uav")
        if tiny:
            from ultralytics.models.utils.tiny_uav_loss import TinyUAVRTDETRLoss
            return TinyUAVRTDETRLoss(nc=self.nc, settings=tiny, use_vfl=True, use_sl=False, use_emasl=False, use_svfl=False, use_emasvfl=False, use_mal=False)
        imp3_v2_cfg = self.yaml.get('imp3_v2')
        if imp3_v2_cfg:
            from rtdetr_imp3_v2 import build_imp3_v2_criterion
            return build_imp3_v2_criterion(nc=self.nc, cfg=imp3_v2_cfg)
        imp3_v3_mode = self.yaml.get('imp3_v3')
        if imp3_v3_mode:
            from rtdetr_imp3_v3.criterion import Imp3V3Criterion
            return Imp3V3Criterion(nc=self.nc, mode=imp3_v3_mode)
        neck_aux_cfg = self.yaml.get('neck_quality_aux')
        if neck_aux_cfg and neck_aux_cfg.get('enabled', False):
            from rtdetr_neck_v7 import build_neck_quality_aux_criterion
            return build_neck_quality_aux_criterion(model=self, nc=self.nc, cfg=neck_aux_cfg)
        cfg = self.yaml.get('uav_research', {})
        size = cfg.get('size_loss', {})
        if size.get('enabled', False):
            from ultralytics.models.utils.uav_tiny_loss import SizeAwareRTDETRDetectionLoss
            return SizeAwareRTDETRDetectionLoss(
                nc=self.nc, use_vfl=True, use_sl=False, use_emasl=False,
                use_svfl=False, use_emasvfl=False, use_mal=False,
                geometry_weight=float(size.get('weight', 0.1)),
                min_target_px=float(size.get('min_target_px', 6.0)),
                max_scale_weight=float(size.get('max_scale_weight', 2.0)),
                input_size=float(size.get('input_size', 640)))
        # DUT-SPARSE-V3 OPT-IN -- training only; original R18 logic unchanged below.
        if self.yaml.get('dut_sparse_v3'):
            from ultralytics.models.utils.dut_sparse_supervision import DUTSparseCriterion
            criterion = DUTSparseCriterion(
                nc=self.nc, use_vfl=True, use_sl=False, use_emasl=False,
                use_svfl=False, use_emasvfl=False, use_mal=False,
                settings=self.yaml['dut_sparse_v3'])
            return criterion
        # >>> SGP_DETR_SUITE_CRIT_BEGIN >>>
        sgp_udbr_cfg = self.yaml.get('sgp_udbr')
        if isinstance(sgp_udbr_cfg, dict) and sgp_udbr_cfg.get('enabled', False):
            from SGP_DETR_Suite.criterion import build_udbr_criterion
            return build_udbr_criterion(nc=self.nc, cfg=sgp_udbr_cfg)
        # <<< SGP_DETR_SUITE_CRIT_END <<<
        return RTDETRDetectionLoss(nc=self.nc, use_vfl=True, use_sl=False, use_emasl=False, use_svfl=False, use_emasvfl=False, use_mal=False)

    @sure_loss_wrapper
    @cdg_loss_wrapper
    def loss(self, batch, preds=None):
        """
        Compute the loss for the given batch of data.

        Args:
            batch (dict): Dictionary containing image and label data.
            preds (torch.Tensor, optional): Precomputed model predictions. Defaults to None.

        Returns:
            (tuple): A tuple containing the total loss and main three losses in a tensor.
        """
        if not hasattr(self, 'criterion'):
            self.criterion = self.init_criterion()

        img = batch['img']
        # NOTE: preprocess gt_bbox and gt_labels to list.
        bs = len(img)
        batch_idx = batch['batch_idx']
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            'cls': batch['cls'].to(img.device, dtype=torch.long).view(-1),
            'bboxes': batch['bboxes'].to(device=img.device),
            'batch_idx': batch_idx.to(img.device, dtype=torch.long).view(-1),
            'gt_groups': gt_groups}
        has_imp3_v2 = bool(self.yaml.get('imp3_v2'))
        if has_imp3_v2:
            targets['epoch'] = int(batch.get('epoch', 0))
            targets['epochs'] = int(batch.get('epochs', 150))

        try:
            # DUT-SPARSE-V3 opt-in temporary encoder hook (no persistent hooks).
            if self.yaml.get('dut_sparse_v3') and preds is None:
                with self.criterion.capture_head(self.model[-1]):
                    preds = self.predict(img, batch=targets)
            else:
                preds = self.predict(img, batch=targets) if preds is None else preds
            dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds if self.training else preds[1]
            if dn_meta is None:
                dn_bboxes, dn_scores = None, None
            else:
                dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta['dn_num_split'], dim=2)
                dn_scores, dec_scores = torch.split(dec_scores, dn_meta['dn_num_split'], dim=2)

            dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # (7, bs, 300, 4)
            dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

            extra_kwargs = {'apply_extra': self.training} if self.yaml.get('dut_sparse_v3') else {}
            if self.yaml.get('imp3_v3'):
                extra_kwargs = {'apply_extra': self.training, 'image_hw': img.shape[-2:]}
            if has_imp3_v2 and self.training:
                train_cache = getattr(self.model[-1], '_train_cache', None)
                if train_cache is not None:
                    extra_kwargs['train_cache'] = train_cache
            loss = self.criterion((dec_bboxes, dec_scores),
                                  targets,
                                  dn_bboxes=dn_bboxes,
                                  dn_scores=dn_scores,
                                  dn_meta=dn_meta,
                                  **extra_kwargs)
        finally:
            if has_imp3_v2 and hasattr(self.model[-1], '_train_cache'):
                self.model[-1]._train_cache = None
        
        loss_moe = torch.tensor(0.0, device=img.device)
        # MoE auxiliary loss
        if hasattr(self, 'model'):
             for m in self.model.modules():
                 if hasattr(m, 'aux_loss'):
                     loss_moe += m.aux_loss
        loss.update({'loss_moe': loss_moe * 1.5})

        # Keep the original RT-DETR criterion untouched. For the opt-in
        # SCRE/SPLF YAMLs, add and log the three explicitly weighted terms.
        auxiliary_config = self.yaml.get('scre_splf')
        if auxiliary_config:
            scre = next((m for m in self.model if isinstance(m, SCRE)), None)
            fusion = next((m for m in self.model if isinstance(m, (SPLF, SCREFixedFusion))), None)
            try:
                center, offset, protect = auxiliary_losses(batch, auxiliary_config, scre, fusion)
            finally:
                if scre is not None:
                    scre.last = None
                if fusion is not None:
                    fusion.last = None
            items = [loss[k].detach() for k in ('loss_giou', 'loss_class', 'loss_bbox')]
            items.extend((center.detach(), offset.detach(), protect.detach()))
            return sum(loss.values()) + center + offset + protect, torch.stack(items)

        # NOTE: There are ~12 RT-DETR losses; all are optimized, only three shown.
        return sum(loss.values()), torch.as_tensor([loss[k].detach() for k in ['loss_giou', 'loss_class', 'loss_bbox']],
                                                   device=img.device)

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False):
        """
        Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool, optional): If True, profile the computation time for each layer. Defaults to False.
            visualize (bool, optional): If True, save feature maps for visualization. Defaults to False.
            batch (dict, optional): Ground truth data for evaluation. Defaults to None.
            augment (bool, optional): If True, perform data augmentation during inference. Defaults to False.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        y, dt = [], []  # outputs
        for m in self.model[:-1]:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            if hasattr(m, 'backbone'):
                x = m(x)
                # Some multi-output backbones return tuples.  The legacy
                # backbone route pads outputs with ``insert`` and therefore
                # needs a mutable list first.
                if isinstance(x, tuple):
                    x = list(x)
                for _ in range(5 - len(x)):
                    x.insert(0, None)
                for i_idx, i in enumerate(x):
                    if i_idx in self.save:
                        y.append(i)
                    else:
                        y.append(None)
                # for i in x:
                #     if i is not None:
                #         print(i.size())
                x = x[-1]
            else:
                x = m(x)  # run
                y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
        head = self.model[-1]
        x = head([y[j] for j in head.f], batch)  # head inference
        return x


class Ensemble(nn.ModuleList):
    """Ensemble of models."""

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Function generates the YOLO network's final layer."""
        y = [module(x, augment, profile, visualize)[0] for module in self]
        # y = torch.stack(y).max(0)[0]  # max ensemble
        # y = torch.stack(y).mean(0)  # mean ensemble
        y = torch.cat(y, 2)  # nms ensemble, y shape(B, HW, C)
        return y, None  # inference, train output


# Functions ------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def temporary_modules(modules=None):
    """
    Context manager for temporarily adding or modifying modules in Python's module cache (`sys.modules`).

    This function can be used to change the module paths during runtime. It's useful when refactoring code,
    where you've moved a module from one location to another, but you still want to support the old import
    paths for backwards compatibility.

    Args:
        modules (dict, optional): A dictionary mapping old module paths to new module paths.

    Example:
        ```python
        with temporary_modules({'old.module.path': 'new.module.path'}):
            import old.module.path  # this will now import new.module.path
        ```

    Note:
        The changes are only in effect inside the context manager and are undone once the context manager exits.
        Be aware that directly manipulating `sys.modules` can lead to unpredictable results, especially in larger
        applications or libraries. Use this function with caution.
    """
    if not modules:
        modules = {}

    import importlib
    import sys
    try:
        # Set modules in sys.modules under their old name
        for old, new in modules.items():
            sys.modules[old] = importlib.import_module(new)

        yield
    finally:
        # Remove the temporary module paths
        for old in modules:
            if old in sys.modules:
                del sys.modules[old]


def torch_safe_load(weight):
    """
    This function attempts to load a PyTorch model with the torch.load() function. If a ModuleNotFoundError is raised,
    it catches the error, logs a warning message, and attempts to install the missing module via the
    check_requirements() function. After installation, the function again attempts to load the model using torch.load().

    Args:
        weight (str): The file path of the PyTorch model.

    Returns:
        (dict): The loaded PyTorch model.
    """
    from ultralytics.utils.downloads import attempt_download_asset

    check_suffix(file=weight, suffix='.pt')
    file = attempt_download_asset(weight)  # search online if missing locally
    try:
        with temporary_modules({
                'ultralytics.yolo.utils': 'ultralytics.utils',
                'ultralytics.yolo.v8': 'ultralytics.models.yolo',
                'ultralytics.yolo.data': 'ultralytics.data'}):  # for legacy 8.0 Classify and Pose models
            try:
                return torch.load(file, map_location='cpu', weights_only=False), file  # load
            except:
                return torch.load(file, map_location='cpu'), file  # load

    except ModuleNotFoundError as e:  # e.name is missing module name
        if e.name == 'models':
            raise TypeError(
                emojis(f'ERROR ❌️ {weight} appears to be an Ultralytics YOLOv5 model originally trained '
                       f'with https://github.com/ultralytics/yolov5.\nThis model is NOT forwards compatible with '
                       f'YOLOv8 at https://github.com/ultralytics/ultralytics.'
                       f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
                       f"run a command with an official YOLOv8 model, i.e. 'yolo predict model=yolov8n.pt'")) from e
        LOGGER.warning(f"WARNING ⚠️ {weight} appears to require '{e.name}', which is not in ultralytics requirements."
                       f"\nAutoInstall will run now for '{e.name}' but this feature will be removed in the future."
                       f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
                       f"run a command with an official YOLOv8 model, i.e. 'yolo predict model=yolov8n.pt'")
        check_requirements(e.name)  # install missing module

        return torch.load(file, map_location='cpu', weights_only=False), file  # load


def attempt_load_weights(weights, device=None, inplace=True, fuse=False):
    """Loads an ensemble of models weights=[a,b,c] or a single model weights=[a] or weights=a."""

    ensemble = Ensemble()
    for w in weights if isinstance(weights, list) else [weights]:
        ckpt, w = torch_safe_load(w)  # load ckpt
        args = {**DEFAULT_CFG_DICT, **ckpt['train_args']} if 'train_args' in ckpt else None  # combined args
        model = (ckpt.get('ema') or ckpt['model']).to(device).float()  # FP32 model

        # Model compatibility updates
        model.args = args  # attach args to model
        model.pt_path = w  # attach *.pt file path to model
        model.task = guess_model_task(model)
        if not hasattr(model, 'stride'):
            model.stride = torch.tensor([32.])

        # Append
        ensemble.append(model.fuse().eval() if fuse and hasattr(model, 'fuse') else model.eval())  # model in eval mode

    # Module updates
    for m in ensemble.modules():
        t = type(m)
        if t in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU, Detect, Segment):
            m.inplace = inplace
        elif t is nn.Upsample and not hasattr(m, 'recompute_scale_factor'):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model
    if len(ensemble) == 1:
        return ensemble[-1]

    # Return ensemble
    LOGGER.info(f'Ensemble created with {weights}\n')
    for k in 'names', 'nc', 'yaml':
        setattr(ensemble, k, getattr(ensemble[0], k))
    ensemble.stride = ensemble[torch.argmax(torch.tensor([m.stride.max() for m in ensemble])).int()].stride
    assert all(ensemble[0].nc == m.nc for m in ensemble), f'Models differ in class counts {[m.nc for m in ensemble]}'
    return ensemble


def attempt_load_one_weight(weight, device=None, inplace=True, fuse=False):
    """Loads a single model weights."""
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**DEFAULT_CFG_DICT, **(ckpt.get('train_args', {}))}  # combine model and default args, preferring model args
    model = (ckpt.get('ema') or ckpt['model']).to(device).float()  # FP32 model

    # Model compatibility updates
    model.args = {k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS}  # attach args to model
    model.pt_path = weight  # attach *.pt file path to model
    model.task = guess_model_task(model)
    if not hasattr(model, 'stride'):
        model.stride = torch.tensor([32.])

    model = model.fuse().eval() if fuse and hasattr(model, 'fuse') else model.eval()  # model in eval mode

    # Module updates
    for m in model.modules():
        t = type(m)
        if t in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU, Detect, Segment):
            m.inplace = inplace
        elif t is nn.Upsample and not hasattr(m, 'recompute_scale_factor'):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model and ckpt
    return model, ckpt


# >>> NECK_REBUILD_BEGIN >>>
from RTDETR_Neck_Rebuild.modules import (NRFeature, NativePreservingFusion, ConflictAwarePAN,
    PredictiveResidualFusion, NativeMessagePyramid, LatentContextPyramid, CellResidualPyramid,
    DetailSemanticPyramid, LiftingPyramid)
# <<< NECK_REBUILD_END <<<

# >>> EXP32_DEMAND_FUSION >>>
from ultralytics.nn.modules.exp32_demand import HRNetDemandExp32
# <<< EXP32_DEMAND_FUSION <<<

# >>> EXP32_COOPERATIVE_NECK >>>
from Exp32_Cooperative_Neck.model import CooperativeBackboneNeck, FrozenL2Backbone
# <<< EXP32_COOPERATIVE_NECK <<<

# >>> AUTOPATH_L2_SUITE >>>
from ultralytics.nn.modules.autopath_l2 import AutoPathExp32, AutoPathHRNet, AutoPathV2Exp32, AutoPathV2HRNet, AutoPathV3Exp32, AutoPathV3HRNet
# <<< AUTOPATH_L2_SUITE <<<

def parse_model(d, ch, verbose=True, warehouse_manager=None):  # model_dict, input_channels(3)
    """Parse a YOLO model.yaml dictionary into a PyTorch model."""
    import ast

    # Args
    max_channels = float('inf')
    nc, act, scales = (d.get(x) for x in ('nc', 'activation', 'scales'))
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ('depth_multiple', 'width_multiple', 'kpt_shape'))
    if scales:
        scale = d.get('scale')
        if not scale:
            scale = tuple(scales.keys())[0]
            LOGGER.warning(f"WARNING ⚠️ no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    if act:
        Conv.default_act = eval(act)  # redefine default activation, i.e. Conv.default_act = nn.SiLU()
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")  # print

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    is_backbone = False
    for i, (f, n, m, args) in enumerate(d['backbone'] + d['head']):  # from, number, module, args
        try:
            if m == 'node_mode':
                m = d[m]
                if len(args) > 0:
                    if args[0] == 'head_channel':
                        args[0] = int(d[args[0]])
            t = m
            m = getattr(torch.nn, m[3:]) if 'nn.' in m else globals()[m]  # get module
        except:
            pass
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    try:
                        args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
                    except:
                        args[j] = a

        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain
        if m in (SureTap, SureHNP):
            if i != 6 or f != -1 or n != 1 or ch[f] != 128 or args[0] != ch[f]:
                raise ValueError("SURE requires a single 128-channel post-P3 R18 tap at layer 6")
            c2 = ch[f]
        elif m in (Classify, Conv, ConvTranspose, GhostConv, Bottleneck, GhostBottleneck, SPP, SPPF, DWConv, DSConv, Focus,
                 BottleneckCSP, C1, C2, C2f, C3, C3TR, C3Ghost, nn.Conv2d, nn.ConvTranspose2d, DWConvTranspose2d, C3x, RepC3,
                 ConvNormLayer, StemConvDown, AAStemPool, DWRC3, C3_DWR, C2f_DWR, C3_DCNv2_Dynamic, C2f_DCNv2_Dynamic, BasicBlock_DCNv2_Dynamic, BottleNeck_DCNv2_Dynamic,
                 C3_DCNv2, C2f_DCNv2, BasicBlock_DCNv2, BottleNeck_DCNv2, C3_DCNv3, C2f_DCNv3, BasicBlock_DCNv3, BottleNeck_DCNv3,
                 C3_iRMB, C2f_iRMB, C3_iRMB_Cascaded, C2f_iRMB_Cascaded, C3_Attention, C2f_Attention, C3_Ortho, C2f_Ortho,
                 C3_DySnakeConv, C2f_DySnakeConv, DySnakeConv,
                 C3_Faster, C2f_Faster, C3_Faster_EMA, C2f_Faster_EMA, C3_Faster_Rep, C2f_Faster_Rep, C3_Faster_Rep_EMA, C2f_Faster_Rep_EMA,
                 AKConv, C3_AKConv, C2f_AKConv, C3_RFAConv, C2f_RFAConv, C3_RFCAConv, C2f_RFCAConv, C3_RFCBAMConv, C2f_RFCBAMConv,
                 RFAConv, RFCAConv, RFCBAMConv, C3_Conv3XC, C2f_Conv3XC, C3_SPAB, C2f_SPAB, Conv3XCC3, DRBC3, DBBC3,
                 C3_UniRepLKNetBlock, C2f_UniRepLKNetBlock, C3_DRB, C2f_DRB, C3_DWR_DRB, C2f_DWR_DRB, DWRC3_DRB,
                 C2f_DBB, C3_DBB, CSP_EDLAN, GSConv, VoVGSCSP, VoVGSCSPC,
                 C3_AggregatedAtt, C2f_AggregatedAtt, SPDConv,
                 C3_DCNv4, C2f_DCNv4, BasicBlock_DCNv4, BottleNeck_DCNv4, HWD,
                 C3_SWC, C2f_SWC, C3_iRMB_DRB, C2f_iRMB_DRB, C3_iRMB_SWC, C2f_iRMB_SWC,
                 C3_VSS, C2f_VSS, C3_LVMB, C2f_LVMB, RepNCSPELAN4, DBBNCSPELAN4, OREPANCSPELAN4, DRBNCSPELAN4, Conv3XCNCSPELAN4, ADown,
                 C3_ContextGuided, C2f_ContextGuided, CSP_PAC, DGCST, DGCST2, RetBlockC3, C3_RetBlock, C2f_RetBlock, RepNCSPELAN4_CAA,
                 C3_PKIModule, C2f_PKIModule, C3_FADC, C2f_FADC, C3_PPA, C2f_PPA, SRFD, DRFD, RGCSPELAN, C3_Faster_CGLU, C2f_Faster_CGLU,
                 C3_Star, C2f_Star, C3_Star_CAA, C2f_Star_CAA, C3_KAN, C2f_KAN, KANC3, C3_DEConv, C2f_DEConv, C3_SMPCGLU, C2f_SMPCGLU,
                 C3_Heat, C2f_Heat, CSP_PTB, SimpleStem, VisionClueMerge, VSSBlock_YOLO, XSSBlock, GLSA, WTConv2d, C2f_FMB, gConvC3, C2f_gConv,
                 LDConv, C2f_AdditiveBlock, C2f_AdditiveBlock_CGLU, CSP_MSCB, C2f_MSMHSA_CGLU, CSP_PMSFA, C2f_MogaBlock,
                 C2f_SHSA, C2f_SHSA_CGLU, C2f_SMAFB, C2f_SMAFB_CGLU, CSP_MutilScaleEdgeInformationEnhance, C2f_FFCM, C2f_SFHF, CSP_FreqSpatial,
                 C2f_MSM, CSP_MutilScaleEdgeInformationSelect, C2f_HDRAB, C2f_RAB, LFEC3, C2f_FCA, C2f_CAMixer, MANet, MANet_FasterBlock, MANet_FasterCGLU,
                 MANet_Star, C2f_HFERB, C2f_DTAB, C2f_JDPM, C2f_ETB, C2f_FDT, PSConv, C2f_AP, C2f_ELGCA, C2f_ELGCA_CGLU, C2f_Strip, C2f_StripCGLU,
                 C2f_KAT, C2f_Faster_KAN, C2f_DCMB, C2f_DCMB_KAN, C2f_GlobalFilter, C2f_DynamicFilter, RepHMS, C2f_SAVSS, C2f_MambaOut,
                 C2f_EfficientVIM, C2f_EfficientVIM_CGLU, CSP_MSCB_SC, C2f_MambaOut_UniRepLK, C2f_IEL, IELC3, C2f_RCB, C2f_FAT, C2f_LEGM, C2f_MobileMamba,
                 C2f_LFEM, LoGStem, C2f_SBSM, C2f_LSBlock, C2f_MambaOut_LSConv, C2f_TransMamba, C2f_EVS, C2f_EBlock, C2f_DBlock, C2f_FDConv, C2f_MambaOut_FDConv,
                 C2f_PFDConv, C2f_FasterFDConv, FDConvC3, C2f_DSAN, C2f_DSAN_EDFFN, C2f_MambaOut_DSA, C2f_DSA, C2f_RMB, GSConvE, C2f_SFSConv, C2f_MambaOut_SFSC,
                 C2f_PSFSConv, C2f_FasterSFSConv, C2f_GroupMamba, C2f_GroupMambaBlock, C2f_MambaVision, C2f_FourierConv, FourierConv, C2f_wConv, wConv2d,
                 C2f_GLVSS, C2f_ESC, C2f_MBRConv3, C2f_MBRConv5, MBRConv3C3, MBRConv5C3, C2f_VSSD, C2f_TVIM, C2f_CSI, C2f_SHSA_EPGO, C2f_SHSA_EPGO_CGLU, C2f_ConvAttn,
                 C2f_UniConvBlock, C2f_LGLB, C2f_ConverseB, C2f_Converse2D, Converse2DC3, Converse2D, RepStem, C2f_GCConv, GCConvC3, GCConv, C2f_CFBlock, C2f_FMABlock,
                 C2f_LWGA, C2f_CSSC, C2f_CNCM, C2f_HFRB, C2f_EVA, C2f_RMBC, C2f_RMBC_LA, C2f_SFMB, ESMoE, FSConv, LFP, DMSSP, C2f_MFEB, C2f_PartialNetBlock, C2f_DRG, C2f_GLGM,
                 C2f_MAC, C2f_TransMixer, C2f_DEGConv, C2f_GLSS2D, C2f_SPJFB, C2f_MSInit, C2f_PFG, C2f_CKConv, C2f_RFGM,
                 C2f_IRA, C2f_PatchMamba, C2f_GradMamba, C2f_GLCDM, C2f_SMS, C2f_SMB,
                 C2f_DSEBlock, C2f_LaSEA, C2f_SFEB, C2f_FourierSR, C2f_FrequencyCM, C2f_AMCM, C2f_EDDConv):
            if args[0] == 'head_channel':
                args[0] = d[args[0]]
            c1, c2 = ch[f], args[0]
            if c2 != nc:  # if c2 not equal to number of classes (i.e. for Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)

            args = [c1, c2, *args[1:]]
            if m in (DySnakeConv,):
                c2 = c2 * 3
            if m in (RepNCSPELAN4, DBBNCSPELAN4, OREPANCSPELAN4, DRBNCSPELAN4, Conv3XCNCSPELAN4, RepNCSPELAN4_CAA):
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
                args[3] = make_divisible(min(args[3], max_channels) * width, 8)
            
            if m in (BottleneckCSP, C1, C2, C2f, C3, C3TR, C3Ghost, C3x, RepC3, DWRC3, C3_DWR, C2f_DWR, C3_DCNv2_Dynamic, C2f_DCNv2_Dynamic,
                     C3_DCNv2, C2f_DCNv2, C3_DCNv3, C2f_DCNv3, C3_iRMB, C2f_iRMB, C3_iRMB_Cascaded, C2f_iRMB_Cascaded, 
                     C3_Attention, C2f_Attention, C3_Ortho, C2f_Ortho, C3_DySnakeConv, C2f_DySnakeConv,
                     C3_Faster, C2f_Faster, C3_Faster_EMA, C2f_Faster_EMA, C3_Faster_Rep, C2f_Faster_Rep, C3_Faster_Rep_EMA, C2f_Faster_Rep_EMA,
                     C3_AKConv, C2f_AKConv, C3_RFAConv, C2f_RFAConv, C3_RFCAConv, C2f_RFCAConv, C3_RFCBAMConv, C2f_RFCBAMConv,
                     C3_Conv3XC, C2f_Conv3XC, C3_SPAB, C2f_SPAB, C3_UniRepLKNetBlock, C2f_UniRepLKNetBlock, C3_DRB, C2f_DRB, C3_DWR_DRB, C2f_DWR_DRB, DWRC3_DRB,
                     Conv3XCC3, DRBC3, DBBC3, C2f_DBB, C3_DBB, CSP_EDLAN, VoVGSCSP, VoVGSCSPC,
                     C3_AggregatedAtt, C2f_AggregatedAtt, C3_DCNv4, C2f_DCNv4, C3_SWC, C2f_SWC, C3_iRMB_DRB, C2f_iRMB_DRB, C3_iRMB_SWC, C2f_iRMB_SWC,
                     C3_VSS, C2f_VSS, C3_LVMB, C2f_LVMB, C3_ContextGuided, C2f_ContextGuided, RetBlockC3, C3_RetBlock, C2f_RetBlock,
                     C3_PKIModule, C2f_PKIModule, C3_FADC, C2f_FADC, C3_PPA, C2f_PPA, RGCSPELAN, C3_Faster_CGLU, C2f_Faster_CGLU,
                     C3_Star, C2f_Star, C3_Star_CAA, C2f_Star_CAA, C3_KAN, C2f_KAN, KANC3, C3_DEConv, C2f_DEConv, C3_SMPCGLU, C2f_SMPCGLU, 
                     C3_Heat, C2f_Heat, CSP_PTB, XSSBlock, C2f_FMB, C2f_gConv, gConvC3, C2f_AdditiveBlock, C2f_AdditiveBlock_CGLU, CSP_MSCB,
                     C2f_MSMHSA_CGLU, CSP_PMSFA, C2f_MogaBlock, C2f_SHSA, C2f_SHSA_CGLU, C2f_SMAFB, C2f_SMAFB_CGLU, CSP_MutilScaleEdgeInformationEnhance,
                     C2f_FFCM, C2f_SFHF, CSP_FreqSpatial, C2f_MSM, CSP_MutilScaleEdgeInformationSelect, C2f_HDRAB, C2f_RAB, LFEC3, C2f_FCA, C2f_CAMixer, MANet,
                     MANet_FasterBlock, MANet_FasterCGLU, MANet_Star, C2f_HFERB, C2f_DTAB, C2f_JDPM, C2f_ETB, C2f_FDT, C2f_AP, C2f_ELGCA, C2f_ELGCA_CGLU, 
                     C2f_Strip, C2f_StripCGLU, C2f_KAT, C2f_Faster_KAN, C2f_DCMB, C2f_DCMB_KAN, C2f_GlobalFilter, C2f_DynamicFilter, C2f_SAVSS, C2f_MambaOut,
                     C2f_EfficientVIM, C2f_EfficientVIM_CGLU, CSP_MSCB_SC, C2f_MambaOut_UniRepLK, C2f_IEL, IELC3, C2f_RCB, C2f_FAT, C2f_LEGM, C2f_MobileMamba,
                     C2f_LFEM, C2f_SBSM, C2f_LSBlock, C2f_MambaOut_LSConv, C2f_TransMamba, C2f_EVS, C2f_EBlock, C2f_DBlock, C2f_FDConv, C2f_MambaOut_FDConv,
                     C2f_PFDConv, C2f_FasterFDConv, FDConvC3, C2f_DSAN, C2f_DSAN_EDFFN, C2f_MambaOut_DSA, C2f_DSA, C2f_RMB, C2f_SFSConv, C2f_MambaOut_SFSC,
                     C2f_PSFSConv, C2f_FasterSFSConv, C2f_GroupMamba, C2f_GroupMambaBlock, C2f_MambaVision, C2f_FourierConv, C2f_wConv, C2f_GLVSS, C2f_ESC,
                     C2f_MBRConv3, C2f_MBRConv5, MBRConv3C3, MBRConv5C3, C2f_VSSD, C2f_TVIM, C2f_CSI, C2f_SHSA_EPGO, C2f_SHSA_EPGO_CGLU, C2f_ConvAttn, C2f_UniConvBlock,
                     C2f_LGLB, C2f_ConverseB, C2f_Converse2D, Converse2DC3, C2f_GCConv, GCConvC3, C2f_CFBlock, C2f_FMABlock, C2f_LWGA, C2f_CSSC, C2f_CNCM, C2f_HFRB, C2f_EVA, 
                     C2f_RMBC, C2f_RMBC_LA, C2f_SFMB, C2f_MFEB, C2f_PartialNetBlock, C2f_DRG, C2f_GLGM, C2f_MAC,  C2f_TransMixer, C2f_DEGConv, C2f_GLSS2D, C2f_SPJFB, C2f_MSInit, C2f_PFG, C2f_CKConv, C2f_RFGM,
                     C2f_IRA, C2f_PatchMamba, C2f_GradMamba, C2f_GLCDM, C2f_SMS, C2f_SMB,
                     C2f_DSEBlock, C2f_LaSEA, C2f_SFEB, C2f_FourierSR, C2f_FrequencyCM, C2f_AMCM, C2f_EDDConv):
                args.insert(2, n)  # number of repeats
                n = 1
        elif m in (AIFI, AIFI_LPE, TransformerEncoderLayer_LocalWindowAttention, TransformerEncoderLayer_DAttention, TransformerEncoderLayer_HiLo, 
                   TransformerEncoderLayer_EfficientAdditiveAttnetion, AIFI_RepBN, TransformerEncoderLayer_AdditiveTokenMixer,
                   TransformerEncoderLayer_MSMHSA, TransformerEncoderLayer_DHSA, TransformerEncoderLayer_DPB, DTAB, ETB, FDT,
                   TransformerEncoderLayer_Pola, TransformerEncoderLayer_TSSA, TransformerEncoderLayer_ASSA, TransformerEncoderLayer_Pola_CGLU,
                   TransformerEncoderLayer_Pola_FMFFN, AIFI_SEFN, TransformerEncoderLayer_ASSA_SEFN, TransformerEncoderLayer_Pola_SEFN, AIFI_Mona,
                   TransformerEncoderLayer_Pola_SEFN_Mona, TransformerEncoderLayer_ASSA_SEFN_Mona, AIFI_DyT, TransformerEncoderLayer_ASSA_SEFN_Mona_DyT,
                   TransformerEncoderLayer_Pola_SEFN_Mona_DyT, AIFI_SEFFN, TransformerEncoderLayer_Pola_SEFFN_Mona_DyT, AIFI_EDFFN, TransformerEncoderLayer_Pola_EDFFN_Mona_DyT,
                   TransformerEncoderLayer_MSLA, TransformerEncoderLayer_EPGO, TransformerEncoderLayer_SHSA, TransformerEncoderLayer_SHSA_EPGO, AIFI_DML,
                   TransformerEncoderLayer_LRSA, TransformerEncoderLayer_MALA, TransformerEncoderLayer_EGSA, TransformerEncoderLayer_SWSA, TransformerEncoderLayer_DWMMSA,
                   TransformerEncoderLayer_BinaryAttn, TransformerEncoderLayer_WCA, TransformerEncoderLayer_LCGA, TransformerEncoderLayer_CGTA, AIFI_AFFN, TransformerEncoderLayer_AFFN,
                   TransformerEncoderLayer_CirculantAttn, TransformerEncoderLayer_WDAM, TransformerEncoderLayer_SDTA,
                   TransformerEncoderLayer_MSAM, TransformerEncoderLayer_PolyMLP, TransformerEncoderLayer_SAA, HIFI):
            c2 = ch[f]
            args = [ch[f], *args]
        elif m in (HGStem, HGBlock, Ghost_HGBlock, Rep_HGBlock, HGBlock_Attention):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m in (HGBlock, Ghost_HGBlock, Rep_HGBlock, HGBlock_Attention):
                args.insert(4, n)  # number of repeats
                n = 1
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m in (Concat, CoarseDropConcat, GroupedCoarseDropConcat, TileDropConcat):
            c2 = sum(ch[x] for x in f)
        elif m is CoarseDropGain:
            c2 = args[1] if len(args) > 1 else 1
        elif m is MaskedUpsampleConcat:
            coarse, lateral, _ = f
            c2 = ch[coarse] + ch[lateral]
        elif m is ConditionalPANDown:
            fine, _ = f
            c2 = args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [ch[fine], c2, *args[1:]]
        elif m is SARepBlocks:
            c2 = args[0]
            args = [ch[f], *args]
        elif m is SPASFF:
            channels = [ch[x] for x in f]
            if len(channels) != 3:
                raise ValueError(f'SPASFF expects final F3/F4/F5, got {channels}')
            c2 = channels[0]
            args = [*channels, *args]
        elif m is Res2Blocks:
            c2 = args[0]
            args = [ch[f], *args]
        elif m in {CSPResidualStage, CSPContextStage}:
            c2 = args[0]
            args = [ch[f], *args]
        elif m is LiteGDNeck:
            channels = [ch[x] for x in f]
            if len(channels) != 3:
                raise ValueError(f'LiteGDNeck expects P3/P4/AIFI-P5, got {channels}')
            c2 = (args[1],) * 3  # tuple: do not enter the parser's list-backbone path
            args = [*channels, *args]
        elif m is GDFeature:
            c2 = ch[f][args[0]]
        elif m in {HRNetV2W18, RBHRNetA, RBHRNetB}:
            # One backbone layer returns [P3, P4, P5]. Keep actual channels
            # for the three explicit HRNetFeature selectors below.
            # Tuple avoids the parser's special list-valued timm-backbone path,
            # which assigns a class instead of constructing a module.
            c2 = ((36, 72, 144) if m in {HRNetV2W18, RBHRNetA}
                  else (36, 64, 112))
        elif m in (
            K01_LatePyramidNet,
            K02_MeanConsistentNet,
            K03_BipolarNet,
            K04_RevStageNet,
            K05_CovarianceNet,
            K06_ScaleCommutatorNet,
            K07_MomentAlignedNet,
            K08_TransportNet,
        ):
            c2 = tuple(m.out_channels)
        elif t == "ScratchPyramid":
            from UAV_Scratch_8_Suite.backbones import ScratchPyramid as m
            c2 = m.out_channels
        elif t == "R18APyramid":
            from UAV_R18_A_Suite.backbones import R18APyramid as m
            c2 = m.out_channels
        elif t == "R18DSPyramid":
            from UAV_R18_DualStream_Suite.backbones import R18DSPyramid as m
            c2 = m.out_channels
        elif t == "FrontierR18Pyramid":
            from UAV_Frontier_R18_Suite.backbones import FrontierR18Pyramid as m
            c2 = m.out_channels
        elif t == "R18TPyramid":
            from UAV_R18_T_Suite.backbones import R18TPyramid as m
            c2 = m.out_channels
        elif t == "T8Pyramid":
            from UAV_T8_Suite.backbones import T8Pyramid as m
            c2 = m.out_channels
        elif t == "R18LiftPyramid":
            from UAV_R18_Lift_Suite.backbones import R18LiftPyramid as m
            c2 = m.out_channels
        elif t == "R18CPyramid":
            from UAV_R18_C_Suite.backbones import R18CPyramid as m
            c2 = m.out_channels
        elif t == "B4_FullStage1_S3":
            from UAV_10Backbones_Suite.backbones import B4_FullStage1_S3 as m
            c2 = (80, 160, 224)
        elif m is HRNetFeature:
            c2 = ch[f][args[0]]
        elif m is DynamicUpsample:
            channels = [ch[x] for x in f] if isinstance(f, (tuple, list)) else [ch[f]]
            if len(channels) == 2 and channels[0] != channels[1]:
                raise ValueError(f'LAF-0 source and target channels differ: {channels}')
            c2 = channels[0]
            args = [c2, *args]
        elif m is IsolatedLAF:
            c1 = [ch[x] for x in f]
            if c1 != [256, 256]:
                raise ValueError(f'LAF-1 requires [256, 256] channels, got {c1}')
            c2 = c1[0]
            args = [c2, *args]
        elif m is BAPS:
            # Multi-input pluggable module: from [p2_idx, p3_idx] -> c_p3.
            # args: (c_p2, c_p3, hidden_channels). Output channels = c_p3.
            c1 = [ch[x] for x in f]
            c2 = c1[1]
            args = [*c1, *args]
        elif m is RDCF:
            # Multi-input pluggable module: from [f3_idx, p2_idx, f4_idx] -> c_p3.
            # args: (c_p3, c_p2, c_p4, hidden_channels). Output channels = c_p3.
            c1 = [ch[x] for x in f]
            c2 = c1[0]
            args = [*c1, *args]
        elif m is LSCE:
            # Single-input pluggable module: from [-1] -> P2. Output channels = input.
            # args: (channels, hidden_channels). Output channels = channels.
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m is ADCF:
            # Multi-input pluggable module: from [f3_idx, f4_idx] -> c_p3.
            # args: (c_p3, c_p4, hidden_channels). Output channels = c_p3.
            c1 = [ch[x] for x in f]
            c2 = c1[0]
            args = [*c1, *args]
        elif m is PHR:
            # Multi-input pluggable backbone: from [p2_idx, p3_idx, p4_idx] -> c_p3.
            # args: (c_p2, c_p3, c_p4, hr_channels, num_hr_blocks, use_p3_feedback, use_p4_feedback).
            # Output channels = c_p3 (the enhanced P3 fed into the Neck P3 lateral).
            c1 = [ch[x] for x in f]
            c2 = c1[1]
            args = [*c1, *args]
        elif m in (Detect, Segment, Pose):
            args.append([ch[x] for x in f])
            if m is Segment:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
        elif m is Fusion:
            args[0] = d[args[0]]
            c1, c2 = [ch[x] for x in f], (sum([ch[x] for x in f]) if args[0] == 'concat' else ch[f[0]])
            args = [c1, args[0]]
        # >>> [UAV_PAPER_INNOVATIONS_BEGIN] >>>
        elif m in (WCASFP, WCASFPv2):
            c1 = [ch[x] for x in f] if isinstance(f, list) else ch[f]
            c2 = args[0] if len(args) > 0 else 256
            args = [c1, c2, *args[1:]]
        elif m is FAGAFusion:
            c1 = [ch[x] for x in f]
            c2 = sum(c1)
            args = [c1, *args]
        elif m in (DMBARepC3, SSSCRepC3, DMBASCRepC3):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        elif m in (SSSCLite, DMBABlock, DySample2x, SMAIFI, ZeroShiftSignedClutterGate):
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m is HWDDownsample:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in (UADCRDecoder, GLRoIDecoder, SAFDRDecoder, TOLFDecoder, CAUADDecoder):
            args.insert(1, [ch[x] for x in f])
        # <<< [UAV_PAPER_INNOVATIONS_END] <<<
        # >>> [RTHRNET_W18_BEGIN] >>>
        # >>> [EXP28_PLUS_BEGIN] >>>
        elif m in (HRNetRepStarFast, BandRepStarFast, HRNetDemandExp32, CooperativeBackboneNeck, FrozenL2Backbone, AutoPathExp32, AutoPathHRNet, AutoPathV2Exp32, AutoPathV2HRNet, AutoPathV3Exp32, AutoPathV3HRNet, IDReallocResNet18):
            m_ = m(*args)
            c2 = list(m_.out_channels)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
            continue
        # <<< [EXP28_PLUS_END] <<<
        # >>> [EXP6_SPEED_BEGIN] >>>
        elif m is HRNetStarFast:
            m_ = m(*args)
            c2 = list(m_.out_channels)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
            continue
        # <<< [EXP6_SPEED_END] <<<
        # >>> [NECK_ARENA_BEGIN] >>>
        elif m is GatherDistributeGate:
            c1 = [ch[x] for x in f]
            c2 = args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2]
        elif m in (OrthogonalFreqFilter, MultiScaleContrastModule):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2]
        elif m is HiLoLinearAIFI:
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m is StarC3:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        # <<< [NECK_ARENA_END] <<<
        # >>> [SFGD_NECK_BEGIN] >>>
        elif m in (FreqDecoupledBridge, SoftplusZeroConcatFusion):
            c1 = [ch[x] for x in f]
            c2 = args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1[0], c1[1], c2]
        elif m is DualFreqAIFI:
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        # <<< [SFGD_NECK_END] <<<
        # >>> [HRNET_LITE_SUITE_BEGIN] >>>
        elif m in (BaseHRNetV2W18, DetailReadoutHRNet, HRNetPruneS4, HRNetPConvRep, HRNetStarRep, FastHRNetBackbone, StarHRFastBackbone, StarHRBalancedBackbone, StarHRTurboBackbone):
            m_ = m(*args)
            c2 = list(m_.out_channels)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
            continue
        elif m in (SlimGhostRepC3, RepGhostC3):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        elif m is HaarDownsample:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        # <<< [HRNET_LITE_SUITE_END] <<<
        elif m in (RTHRNetW18, RTHRNetW18Fast, RTHRNetW18Balanced):
            m_ = m(*args)
            c2 = list(m_.out_channels)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
            continue
        # <<< [RTHRNET_W18_END] <<<
        # >>> [EXP33_ANTICOLLAPSE_BEGIN] >>>
        elif m is FCGHaarDownsample:
            c1, c2 = ch[f], args[0]
            args = [c1, c2, *args[1:]]
        elif m is AntiCollapseRTDETRDecoder:
            args.insert(1, [ch[x] for x in f])
        # <<< [EXP33_ANTICOLLAPSE_END] <<<
        # >>> [NECK_INNOVATIONS_BEGIN] >>>
        elif m in (LCDRepPConvC3, StarRepC3, MaxConvDown):
            c1, c2 = ch[f], args[0]
            args = [c1, c2, *args[1:]]
        elif m in (LocalContrastEnhance, DySampleLite, DyTStripAIFI):
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m is SemanticGate:
            c2 = ch[f[0]]
            args = [ch[f[1]], *args]
        # <<< [NECK_INNOVATIONS_END] <<<
        # >>> [CDG_SUITE_PARSER] >>>
        elif m in (CDGStage, AuxTap):
            c1, c2 = ch[f], args[0]
            args = [c1, c2, *args[1:]]
        elif m in (GeometryBridge, CDGProtectedFuse):
            c2 = args[0]
            args = [[ch[x] for x in f], c2, *args[1:]]
        # <<< [CDG_SUITE_PARSER] <<<
        # >>> [NECK_V2_BEGIN] >>>
        elif m in (
            ConvBNAct,
            RepAntiAliasDown,
            RepEdgeAntiAliasDown,
            PhasePriorDown,
            NullSpaceDown,
            PartialSpatialProjection,
            PANGradientDown,
            RepIdentityStage,
            RationalL2Downsample,
            SoftSNREnergyCalibrator,
            RepAsymPlainStage,
            SwishBetaConv,
            PeakEnergyRepDown,
        ):
            c1 = ch[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in (CachedFlashAIFI, PartialSingleHeadAIFI, PolyphaseTransposeUpsample):
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m in (
            SPCFuseP3,
            SPCFuseP4,
            SPCFuseP5,
            OrthogonalSubspaceFusion,
            LaplacianDetailPreservingP3,
            CoarseBandFuse,
            HermiteStarCrossFusion,
            AbsorbedScaleAdd,
        ):
            c1_list = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1_list, c2, *args[1:]]
        # <<< [NECK_V2_END] <<<
        # >>> [NECK_V3_BEGIN] >>>
        elif m in (IdRepC3, HighFreqProtectedC3, PKIAsymRepC3):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        elif m in (SPDPeakDown, PreDecoderSNRCalibrator):
            c1 = ch[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in (FastCachedAIFI, SubPixelALPFUpsample):
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m in (GlobalGatherEncoder, GDDistributeInject, CrossDiffStarGate):
            c1_list = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1_list, c2, *args[1:]]
        # <<< [NECK_V3_END] <<<
        # >>> [REPEDGE_PAN_BEGIN] >>>
        elif m in (RepEdgeC3, PackedSplitStage, SumDiffRepC3, CentroidShiftRepC3,
                   P3PackedSplit, CoarseScaleRepC3, ShuffleFoldRepC3):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        elif m is SemGateFuse:
            c1 = [ch[x] for x in f]
            c2 = sum(c1)
            args = [c1[0], c1[1]]
        # <<< [REPEDGE_PAN_END] <<<
        # >>> [NECK_V4_BEGIN] >>>
        elif m is DoGStarRefiner:
            c1 = ch[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in (NearestSubPixelUpsample, MomentUpsample):
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m in (
            HiResPeakTokenInjector,
            DirectP3BoundaryResidual,
            LosslessSPDFuseDown,
            SubPixelRefineP3,
            PeakGlobalGatherHub,
            CoordCrossHairInject,
        ):
            c1_list = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1_list, c2, *args[1:]]
        # <<< [NECK_V4_END] <<<
        # >>> [NECK_V7_BEGIN] >>>
        elif m in (LateralBypassRepC3, LatentCDCBypassRepC3):
            merged, lateral = f
            if ch[merged] != 2 * ch[lateral]:
                raise ValueError(f"{m.__name__} needs [merged, lateral] with a 2:1 width ratio")
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [ch[merged], c2, n, *args[1:]]
            n = 1
        elif m is NativeP3ReadoutRepC3:
            merged, p3 = f
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            if c2 != 2 * ch[p3]:
                raise ValueError("NativeP3ReadoutRepC3 needs an output twice the raw P3 width")
            args = [ch[merged], c2, n, *args[1:]]
            n = 1
        elif m in (PreUpScaleNormBlock, PreUpCDCBypassBlock):
            coarse, lateral = f
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [ch[coarse], ch[lateral], c2, n, *args[1:]]
            n = 1
        elif m in (LaplacianFoldRepC3, CDCRepC3, PairedTrimRepC3, DualBandCDCRepC3, CSCRRepC3, BoundedRepC3,
                   AxialMomentRepC3, MexicanHatRepC3, LocalContrastRepC3, AnisoClampRepC3, ScaleTempRepC3,
                   BypassDropRepC3, SplitNormRepC3, DCTransferRepC3, SwishBetaRepC3, ZeroIdRepC3):
            if m in (CSCRRepC3, BoundedRepC3, BypassDropRepC3, SplitNormRepC3):
                merge = layers[f]
                if not isinstance(merge, Concat) or len(merge.f) != 2 or merge.d != 1:
                    raise ValueError(f"{m.__name__} expects a channel Concat of [coarse, lateral]")
                inputs = [ch[j if j >= 0 else merge.i + j] for j in merge.f]
                if inputs[0] != inputs[1]:
                    raise ValueError(f"{m.__name__} requires equal feature widths, got {inputs}")
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        elif m in (HaarFoldDown, GSDown):
            c1 = ch[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in (CachedDeviceAIFI, NeckQualityAuxTap, LocalAIFI):
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m in (SubPixelF4ToF3, HaarUnshuffleF3ToF4):
            c1_list = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1_list, c2, *args[1:]]
        # <<< [NECK_V7_END] <<<
        # >>> [IMP3_V2_BEGIN] >>>
        elif m in (SubPixelFDRDecoder, MRFDeformDecoder, IMRDenseSupDecoder, LDCQuerySelDecoder):
            args.insert(1, [ch[x] for x in f])
        # <<< [IMP3_V2_END] <<<
        # >>> [IMP3_INNOVATIONS_BEGIN] >>>
        elif m is SaliencyRTDETRDecoder:
            args.insert(1, [ch[x] for x in f])
        # <<< [IMP3_INNOVATIONS_END] <<<
        # >>> NECK_REBUILD_BEGIN >>>
        elif m is GuidedCellUpsample:
            c2 = ch[f[0]]
            args = [c2, ch[f[1]], *args]
        elif m in (NativePreservingFusion, NativeResidualFusion, PredictiveResidualFusion):
            assert isinstance(f, list) and len(f) == 2 and n == 1
            c2 = int(args[0])
            args = [[ch[x] for x in f], *args]
        elif m is ConflictAwarePAN:
            assert isinstance(f, int) and n == 1
            c2 = (ch[f], ch[f])
        elif m in (NativeMessagePyramid, LatentContextPyramid, CellResidualPyramid, DetailSemanticPyramid, LiftingPyramid):
            assert isinstance(f, list) and len(f) == 3 and n == 1
            c2 = (int(args[0]),) * 3
            args = [[ch[x] for x in f], *args]
        elif m is NRFeature:
            c2 = ch[f][int(args[0])]
        # <<< NECK_REBUILD_END <<<
        # >>> SGP_DETR_SUITE_PARSE_BEGIN >>>
        elif t == "HRPCBackbone":
            from SGP_DETR_Suite.backbone import HRPCBackbone as m
            m_ = m(*args)
            c2 = tuple(m_.out_channels)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
            continue
        elif t == "DPADNeck":
            from SGP_DETR_Suite.neck import DPADNeck as m
            assert isinstance(f, list) and len(f) == 3 and n == 1
            out_c = int(args[0]) if len(args) > 0 else 256
            c2 = (out_c, out_c, out_c)
            args = [[ch[x] for x in f], *args]
        elif t == "BSDDecoder":
            from SGP_DETR_Suite.decoder import BSDDecoder as m
            args.insert(1, [ch[x] for x in f])
        # <<< SGP_DETR_SUITE_PARSE_END <<<
        elif m in (RTDETRDecoder, UAVResearchDecoder, TinyUAVDecoder):  # special case, channels arg must be passed in index 1
            args.insert(1, [ch[x] for x in f])
        elif isinstance(m, str):
            t = m
            if len(args) == 2:        
                m = timm.create_model(m, pretrained=args[0], pretrained_cfg_overlay={'file':args[1]}, features_only=True)
            elif len(args) == 1:
                m = timm.create_model(m, pretrained=args[0], features_only=True)
            c2 = m.feature_info.channels()
        elif m in {convnextv2_atto, convnextv2_femto, convnextv2_pico, convnextv2_nano, convnextv2_tiny, convnextv2_base, convnextv2_large, convnextv2_huge,
                   fasternet_t0, fasternet_t1, fasternet_t2, fasternet_s, fasternet_m, fasternet_l,
                   EfficientViT_M0, EfficientViT_M1, EfficientViT_M2, EfficientViT_M3, EfficientViT_M4, EfficientViT_M5,
                   efficientformerv2_s0, efficientformerv2_s1, efficientformerv2_s2, efficientformerv2_l,
                   vanillanet_5, vanillanet_6, vanillanet_7, vanillanet_8, vanillanet_9, vanillanet_10, vanillanet_11, vanillanet_12, vanillanet_13, vanillanet_13_x1_5, vanillanet_13_x1_5_ada_pool,
                #    RevCol,
                   lsknet_t, lsknet_s,
                   SwinTransformer_Tiny,
                   repvit_m0_9, repvit_m1_0, repvit_m1_1, repvit_m1_5, repvit_m2_3,
                   CSWin_tiny, CSWin_small, CSWin_base, CSWin_large,
                   unireplknet_a, unireplknet_f, unireplknet_p, unireplknet_n, unireplknet_t, unireplknet_s, unireplknet_b, unireplknet_l, unireplknet_xl,
                   transnext_micro, transnext_tiny, transnext_small, transnext_base,
                   RMT_T, RMT_S, RMT_B, RMT_L,
                   PKINET_T, PKINET_S, PKINET_B,
                   MobileNetV4ConvSmall, MobileNetV4ConvMedium, MobileNetV4ConvLarge, MobileNetV4HybridMedium, MobileNetV4HybridLarge,
                   starnet_s050, starnet_s100, starnet_s150, starnet_s1, starnet_s2, starnet_s3, starnet_s4,
                   MobileMamba_T2, MobileMamba_T4, MobileMamba_S6, MobileMamba_B1, MobileMamba_B2, MobileMamba_B4,
                   mambaout_femto, mambaout_kobe, mambaout_tiny, mambaout_small, mambaout_base,
                   overlock_xt, overlock_t, overlock_s, overlock_b,
                   lsnet_t, lsnet_s, lsnet_b
                   }:
            # if m is RevCol:
            #     args[1] = [make_divisible(min(k, max_channels) * width, 8) for k in args[1]]
            #     args[2] = [max(round(k * depth), 1) for k in args[2]]
            m = m(*args)
            c2 = m.channel
        elif m in {EMA, SpatialAttention, BiLevelRoutingAttention, BiLevelRoutingAttention_nchw,
                   TripletAttention, CoordAtt, CBAM, BAMBlock, LSKBlock, SEAttention, CPCA, EfficientAttention, 
                   MPCA, deformable_LKA, EffectiveSEModule, LSKA, SegNext_Attention, DAttention, MLCA,
                   FocusedLinearAttention, TransNeXt_AggregatedAttention, HiLo, ChannelAttention_HSFPN, ELA_HSFPN, CA_HSFPN, CAA_HSFPN,
                   DySample, CARAFE, ELA, CAA, CAFM, LocalWindowAttention, EfficientAdditiveAttnetion, AFGCAttention, EUCB, ContrastDrivenFeatureAggregation,
                   FSA, AttentiveLayer, EUCB_SC
                #    ScConv, LAWDS, EMSConv, EMSConvP, Partial_conv3, FocalModulation
                   }:
            c2 = ch[f]
            args = [c2, *args]
            # print(args)
        elif m in {SimAM, SpatialGroupEnhance}:
            c2 = ch[f]
        elif m is ContextGuidedBlock_Down:
            c2 = ch[f] * 2
            args = [ch[f], *args]
        # elif m is BiFusion:
        #     c1 = [ch[x] for x in f]
        #     c2 = make_divisible(min(args[0], max_channels) * width, 8)
        #     args = [c1, c2]
        # --------------GOLD-YOLO--------------
        elif m in {SimFusion_4in, AdvPoolFusion}:
            c2 = sum(ch[x] for x in f)
        elif m is SimFusion_3in:
            c2 = args[0]
            if c2 != nc:  # if c2 not equal to number of classes (i.e. for Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [[ch[f_] for f_ in f], c2]
        elif m is IFM:
            c1 = ch[f]
            c2 = sum(args[0])
            args = [c1, *args]
        elif m is InjectionMultiSum_Auto_pool:
            c1 = ch[f[0]]
            c2 = args[0]
            args = [c1, *args]
        elif m is PyramidPoolAgg:
            c2 = args[0]
            args = [sum([ch[f_] for f_ in f]), *args]
        elif m is TopBasicLayer:
            c2 = sum(args[1])
        # --------------GOLD-YOLO--------------
        # --------------ASF--------------
        elif m is Zoom_cat:
            c2 = sum(ch[x] for x in f)
        elif m is Add:
            c2 = ch[f[-1]]
        elif m in {ScalSeq, DynamicScalSeq}:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(args[0] * width, 8)
            args = [c1, c2]
        elif m is asf_attention_model:
            args = [ch[f[-1]]]
        # --------------ASF--------------
        elif m is SDI:
            args = [[ch[x] for x in f]]
        elif m is Multiply:
            c2 = ch[f[0]]
        elif m in {AttentionUpsample, AttentionDownsample}:
            c2 = ch[f]
            args = [c2]
        elif m is FocusFeature:
            c1 = [ch[x] for x in f]
            c2 = int(c1[1] * 0.5 * 3)
            args = [c1, *args]
        elif m is DASI:
            c1 = [ch[x] for x in f]
            args = [c1, c2]
        elif m is CFC_CRB:
            c1 = ch[f]
            c2 = c1 // 2
            args = [c1, *args]
        elif m is SFC_G2:
            c1 = [ch[x] for x in f]
            c2 = c1[0]
            args = [c1]
        elif m in {CGAFusion, CAFMFusion, SDFM, PSFM}:
            c2 = ch[f[1]]
            args = [c2, *args]
        elif m in {ContextGuideFusionModule}:
            c1 = [ch[x] for x in f]
            c2 = 2 * c1[1]
            args = [c1]
        elif m in {PSA}:
            c2 = ch[f]
            args = [c2, *args]
        elif m is SCRE:
            channels = [ch[x] for x in f]
            c2 = int(args[0]) + 1
            args = [*channels, *args]
        elif m in {SPLF, SCREFixedFusion}:
            channels = [ch[x] for x in f] if isinstance(f, list) else [ch[f]]
            c2 = channels[0]
            args = [channels[0], channels[1] if len(channels) > 1 else None, *args]
        elif m in {SBA, MCAM}:
            c1 = [ch[x] for x in f]
            c2 = c1[-1]
            args = [c1, c2]
        elif m in {WaveletPool}:
            c2 = ch[f] * 4
        elif m in {WaveletUnPool}:
            c2 = ch[f] // 4
        elif m in {CSPOmniKernel}:
            c2 = ch[f]
            args = [c2]
        elif m in {ChannelTransformer, PyramidContextExtraction}:
            c1 = [ch[x] for x in f]
            c2 = c1
            args = [c1]
        elif m in {GetIndexOutput}:
            c2 = ch[f][args[0]]
        elif m in {RCM}:
            c2 = ch[f]
            args = [c2, *args]
        elif m in {DynamicInterpolationFusion}:
            c2 = ch[f[0]]
            args = [[ch[x] for x in f]]
        elif m in {FuseBlockMulti}:
            c2 = ch[f[0]]
            args = [c2]
        elif m in {CrossLayerChannelAttention, CrossLayerSpatialAttention}:
            c2 = [ch[x] for x in f]
            args = [c2[0], *args]
        elif m in {FreqFusion}:
            c2 = ch[f[0]]
            args = [[ch[x] for x in f], *args]
        elif m in {DynamicAlignFusion, ConvEdgeFusion}:
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [[ch[x] for x in f], c2]
        elif m in {MutilScaleEdgeInfoGenetator}:
            c1 = ch[f]
            c2 = [make_divisible(min(i, max_channels) * width, 8) for i in args[0]]
            args = [c1, c2]
        elif m is HyperComputeModule:
            c1, c2 = ch[f], args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in {MultiScaleGatedAttn}:
            c1 = [ch[x] for x in f]
            c2 = min(c1)
            args = [c1]
        elif m in {WFU, MultiScalePCA, MultiScalePCA_Down}:
            c1 = [ch[x] for x in f]
            c2 = c1[0]
            args = [c1]
        elif m in {HAFB, MFM, LCA, HFFE}:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in {CrossAttentionBlock}:
            c1 = [ch[x] for x in f]
            c2 = c1[1]
            args = [c1, *args[1:]]
        elif m in {GDSAFusion}:
            c1 = [ch[x] for x in f]
            c2 = sum(c1)
            args = [*c1, *args]
        elif m is SNI:
            c2, up_f = ch[f], args[0]
            args = [up_f]
        elif m is MIRDetBackbone:
            # MIRDetBackbone returns [P3, P4, P5]. Keep a tuple in the parser
            # so the normal multi-output route can be selected explicitly by
            # FeatureSelect layers below it.
            c2 = (args[1] if len(args) > 1 else 128, 256, 512)
            args = [*args, ch[f]]
        elif m is DLA34Backbone:
            # Official DLA-34 keeps its stride-1 7x7 stem and returns the
            # genuine level3/4/5 tensors.  Pass the graph input channel count
            # into the module while retaining a tuple for explicit selectors.
            if ch[f] != 3:
                raise ValueError(f'DLA34Backbone expects a 3-channel image input, got {ch[f]}')
            c2 = (128, 256, 512)
            args = [*args, ch[f]]
        elif m is BackboneAdapter:
            if ch[f] != 3:
                raise ValueError(f'BackboneAdapter expects a 3-channel image input, got {ch[f]}')
            c2 = (128, 256, 512)
            args = [*args, ch[f]]
        elif m is FeatureSelect:
            if not isinstance(ch[f], (tuple, list)) or len(ch[f]) < 2:
                raise ValueError(f'FeatureSelect expects a multi-scale source, got {ch[f]}')
            index = int(args[0])
            if index < 0 or index >= len(ch[f]):
                raise ValueError(f'FeatureSelect index {index} out of range for source {ch[f]}')
            c2 = ch[f][index]
        elif m is HRStreamInit:
            c1 = ch[f]
            c2 = args[0] if args else 64
            args = [c1, *args]
        elif m in {HRUpdate3, HRUpdate4}:
            if not isinstance(f, (list, tuple)) or len(f) != 2:
                raise ValueError(f'{m.__name__} expects [hr, semantic] sources, got {f}')
            # YAML contract is [H_previous, S_i].
            c_hr, c_s = ch[f[0]], ch[f[1]]
            c2 = c_hr
            args = [c_s, c_hr, *args]
        elif m in {HRInjectP3, HRInjectP4}:
            if not isinstance(f, (list, tuple)) or len(f) != 2:
                raise ValueError(f'{m.__name__} expects [semantic, hr] sources, got {f}')
            c_s, c_hr = ch[f[0]], ch[f[1]]
            c2 = c_s
            args = [c_s, c_hr, *args]
        elif m in {LateDownStage, WidthMatchedEarlyDownStage}:
            # LDW stages take [c2, hidden_channels, num_blocks, stage_num, dilation?].
            # ``c1`` comes from the graph so YAML cannot accidentally duplicate it.
            if len(args) < 2:
                raise ValueError(f'{m.__name__} expects at least [c2, hidden_channels]')
            c1 = ch[f]
            requested_c2, requested_hidden = args[:2]
            c2 = make_divisible(min(requested_c2, max_channels) * width, 8)
            hidden = make_divisible(min(requested_hidden, max_channels) * width, 8)
            args = [c1, c2, hidden, *args[2:]]
        elif m in {Blocks, ResNetDBlocks, P4DilatedBlocks, P4DeformableBlocks, P5PConvBlocks,
                   LIPStage3Blocks, PhaseStage3Blocks, ABSRStage3Blocks, LCRStage3Blocks,
                   CoordRefineStage3Blocks, SKStage4Blocks, SFRStage3Blocks}:
            block_type = globals()[args[1]]
            c1, c2 = ch[f], args[0] * block_type.expansion
            args = [c1, args[0], block_type, *args[2:]]
        elif m is SDFStage4Blocks:
            # SDFStage4 computes Stage4 and returns both refined P3 and the
            # original P4. Keep this as a tuple so FeatureSelect can route the
            # two outputs to the unchanged neck/head graph.
            block_type = globals()[args[1]]
            c1, c4 = ch[f], args[0] * block_type.expansion
            c2 = (c1, c4)
            args = [c1, args[0], block_type, *args[2:]]
        elif m is SemanticDetailFeedback:
            channels = [ch[x] for x in f]
            if len(channels) != 2:
                raise ValueError(f'SemanticDetailFeedback expects [P3, P4], got {channels}')
            c2 = channels[0]
            args = [channels[0], channels[1], *args]
        elif m in {Pzconv, FCM, FCM_1, FCM_2, FCM_3}:
            c2 = ch[f]
            args = [c2]
        elif m is PST:
            c1, c_up, c2 = ch[f[0]], ch[f[1]], args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c_up, c2, *args[1:]]
            args.insert(3, n)  # number of repeats
            n = 1
        elif m is HFP:
            c2 = ch[f]
            args = [c2, *args]
        elif m is SDP:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m is HyperACE:
            c1 = ch[f[1]]
            c2 = args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            he = args[1] 
            args = [c1, c2, n, he, *args[2:]]
            n = 1
        elif m is FullPAD_Tunnel:
            c2 = ch[f[0]]
        elif m is DPCF:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2]
        elif m in {MFPM, ERM, CAFM_Fusion, SFSFusion, FAAFusion, HAFFormer, LPRMAlignUpModule, MAFusion, CFDM, WFAM}:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        else:
            c2 = ch[f]

        if isinstance(c2, list) and m not in {ChannelTransformer, PyramidContextExtraction, CrossLayerChannelAttention, CrossLayerSpatialAttention, MutilScaleEdgeInfoGenetator}:
            is_backbone = True
            m_ = m
            m_.backbone = True
        else:
            m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module
            t = str(m)[8:-2].replace('__main__.', '')  # module type
        
        m_.np = sum(x.numel() for x in m_.parameters())  # number params
        m_.i, m_.f, m_.type = i + 4 if is_backbone else i, f, t  # attach index, 'from' index, type
        if verbose:
            LOGGER.info(f'{i:>3}{str(f):>20}{n_:>3}{m_.np:10.0f}  {t:<45}{str(args):<30}')  # print
        save.extend(x % (i + 4 if is_backbone else i) for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        if isinstance(c2, list) and m not in {ChannelTransformer, PyramidContextExtraction, CrossLayerChannelAttention, CrossLayerSpatialAttention, MutilScaleEdgeInfoGenetator}:
            ch.extend(c2)
            for _ in range(5 - len(ch)):
                ch.insert(0, 0)
        else:
            ch.append(c2)
    if "b4_neck" in d:
        from UAV_B4_Neck_Suite.necks import adapt_b4_neck
        adapt_b4_neck(layers, save, d["b4_neck"])
    return nn.Sequential(*layers), sorted(save)


def yaml_model_load(path):
    """Load a YOLOv8 model from a YAML file."""
    import re

    path = Path(path)
    if path.stem in (f'yolov{d}{x}6' for x in 'nsmlx' for d in (5, 8)):
        new_stem = re.sub(r'(\d+)([nslmx])6(.+)?$', r'\1\2-p6\3', path.stem)
        LOGGER.warning(f'WARNING ⚠️ Ultralytics YOLO P6 models now use -p6 suffix. Renaming {path.stem} to {new_stem}.')
        path = path.with_name(new_stem + path.suffix)

    unified_path = re.sub(r'(\d+)([nslmx])(.+)?$', r'\1\3', str(path))  # i.e. yolov8x.yaml -> yolov8.yaml
    yaml_file = check_yaml(unified_path, hard=False) or check_yaml(path)
    d = yaml_load(yaml_file)  # model dict
    d['scale'] = guess_model_scale(path)
    d['yaml_file'] = str(path)
    return d


def guess_model_scale(model_path):
    """
    Takes a path to a YOLO model's YAML file as input and extracts the size character of the model's scale. The function
    uses regular expression matching to find the pattern of the model scale in the YAML file name, which is denoted by
    n, s, m, l, or x. The function returns the size character of the model scale as a string.

    Args:
        model_path (str | Path): The path to the YOLO model's YAML file.

    Returns:
        (str): The size character of the model's scale, which can be n, s, m, l, or x.
    """
    with contextlib.suppress(AttributeError):
        import re
        return re.search(r'yolov\d+([nslmx])', Path(model_path).stem).group(1)  # n, s, m, l, or x
    return ''


def guess_model_task(model):
    """
    Guess the task of a PyTorch model from its architecture or configuration.

    Args:
        model (nn.Module | dict): PyTorch model or model configuration in YAML format.

    Returns:
        (str): Task of the model ('detect', 'segment', 'classify', 'pose').

    Raises:
        SyntaxError: If the task of the model could not be determined.
    """

    def cfg2task(cfg):
        """Guess from YAML dictionary."""
        m = cfg['head'][-1][-2].lower()  # output module name
        if m in ('classify', 'classifier', 'cls', 'fc'):
            return 'classify'
        if m == 'detect':
            return 'detect'
        if m == 'segment':
            return 'segment'
        if m == 'pose':
            return 'pose'

    # Guess from model cfg
    if isinstance(model, dict):
        with contextlib.suppress(Exception):
            return cfg2task(model)

    # Guess from PyTorch model
    if isinstance(model, nn.Module):  # PyTorch model
        for x in 'model.args', 'model.model.args', 'model.model.model.args':
            with contextlib.suppress(Exception):
                return eval(x)['task']
        for x in 'model.yaml', 'model.model.yaml', 'model.model.model.yaml':
            with contextlib.suppress(Exception):
                return cfg2task(eval(x))

        for m in model.modules():
            if isinstance(m, Detect):
                return 'detect'
            elif isinstance(m, Segment):
                return 'segment'
            elif isinstance(m, Classify):
                return 'classify'
            elif isinstance(m, Pose):
                return 'pose'

    # Guess from model filename
    if isinstance(model, (str, Path)):
        model = Path(model)
        if '-seg' in model.stem or 'segment' in model.parts:
            return 'segment'
        elif '-cls' in model.stem or 'classify' in model.parts:
            return 'classify'
        elif '-pose' in model.stem or 'pose' in model.parts:
            return 'pose'
        elif 'detect' in model.parts:
            return 'detect'

    # Unable to determine task from model
    LOGGER.warning("WARNING ⚠️ Unable to automatically guess model task, assuming 'task=detect'. "
                   "Explicitly define task for your model, i.e. 'task=detect', 'segment', 'classify', or 'pose'.")
    return 'detect'  # assume detect

# >>> [UAV_PAPER_INNOVATIONS_BEGIN] >>>
_ORIG_RTDETR_INIT_CRITERION = RTDETRDetectionModel.init_criterion
_ORIG_RTDETR_LOSS = RTDETRDetectionModel.loss


def _uav_init_criterion(self):
    yaml_cfg = getattr(self, "yaml", {}) or {}
    inno4_cfg = yaml_cfg.get("innovation_4", {})
    if isinstance(inno4_cfg, dict) and inno4_cfg.get("enabled", False):
        return SAHNWDRTDETRLoss(
            nc=self.nc, aux_loss=True, use_fl=True, use_vfl=True,
            tau_s=float(inno4_cfg.get("tau_s", 0.0025)),
            constant_c=float(inno4_cfg.get("constant_c", 12.8)),
            img_size=float(inno4_cfg.get("img_size", 640.0)),
            r_min=float(inno4_cfg.get("r_min", 1.00)),
            r_max=float(inno4_cfg.get("r_max", 1.30)),
            omega_nwd=float(inno4_cfg.get("omega_nwd", 0.50)),
            gamma_mal=float(inno4_cfg.get("gamma_mal", 1.5)),
            lambda_lsd=float(inno4_cfg.get("lambda_lsd", 0.50)),
            enabled=True,
        )

    base_crit = _ORIG_RTDETR_INIT_CRITERION(self)
    inno8_cfg = yaml_cfg.get("innovation_8", {})
    if isinstance(inno8_cfg, dict) and inno8_cfg.get("enabled", False):
        return AuxO2MRTDETRLoss(
            base_criterion=base_crit, nc=self.nc,
            topk_o2m=int(inno8_cfg.get("topk_o2m", 3)),
            o2m_weight=float(inno8_cfg.get("o2m_weight", 0.25)),
            mal_gamma=float(inno8_cfg.get("mal_gamma", 1.5)),
            enabled=True,
        )
    return base_crit


def _uav_loss(self, batch, preds=None):
    yaml_cfg = getattr(self, "yaml", {}) or {}

    inno8_cfg = yaml_cfg.get("innovation_8", {})
    if self.training and preds is None and isinstance(inno8_cfg, dict) and inno8_cfg.get("enabled", False):
        if not hasattr(self, "_uav_dense_o2o_aug"):
            self._uav_dense_o2o_aug = UAVDenseO2OAugmenter(
                max_paste_per_img=int(inno8_cfg.get("max_paste_per_img", 3)),
                prob=float(inno8_cfg.get("paste_prob", 0.75)),
                max_obj_area=float(inno8_cfg.get("max_obj_area", 0.04)),
                enabled=True,
            )
        self._uav_dense_o2o_aug.train(self.training)
        batch = self._uav_dense_o2o_aug(batch)

    total_loss, loss_items = _ORIG_RTDETR_LOSS(self, batch, preds=preds)

    if self.training:
        for m in self.model:
            if isinstance(m, (WCASFP, WCASFPv2)) and m.enabled and m.last_obj_logits is not None:
                if not hasattr(self, "_shallow_aux_criterion"):
                    c1_cfg = yaml_cfg.get("innovation_v2_a", yaml_cfg.get("innovation_1", {}))
                    w = float(c1_cfg.get("aux_shallow_loss_weight", 0.20)) if isinstance(c1_cfg, dict) else 0.20
                    self._shallow_aux_criterion = ShallowEllipseAuxLoss(loss_weight=w)
                total_loss = total_loss + self._shallow_aux_criterion(m.last_obj_logits, batch)
                m.last_obj_logits = None
                m.last_obj_map = None

            if isinstance(m, SAFDRDecoder) and m.enabled and m.last_fdr_logits is not None:
                if not hasattr(self, "_awlsd_criterion"):
                    inno9_cfg = yaml_cfg.get("innovation_9", {})
                    self._awlsd_criterion = AWLSDDistillLoss(
                        temperature=float(inno9_cfg.get("awlsd_temp", 2.0)) if isinstance(inno9_cfg, dict) else 2.0,
                        tau_area=float(inno9_cfg.get("tau_area", 0.015)) if isinstance(inno9_cfg, dict) else 0.015,
                        loss_weight=float(inno9_cfg.get("awlsd_weight", 0.35)) if isinstance(inno9_cfg, dict) else 0.35,
                        enabled=True,
                    )
                total_loss = total_loss + self._awlsd_criterion(
                    m.last_fdr_logits, m.last_fdr_final_boxes, m.last_fdr_final_scores
                )
                m.last_fdr_logits = None
                m.last_fdr_final_boxes = None
                m.last_fdr_final_scores = None

            if isinstance(m, TOLFDecoder) and m.enabled and m.last_tolf_logvars is not None:
                if not hasattr(self, "_tolf_criterion"):
                    inno10_cfg = yaml_cfg.get("innovation_10", {})
                    self._tolf_criterion = TOLFUncertaintyLoss(
                        loss_weight=float(inno10_cfg.get("tolf_weight", 0.25)) if isinstance(inno10_cfg, dict) else 0.25,
                        tau_area=float(inno10_cfg.get("tau_area", 0.015)) if isinstance(inno10_cfg, dict) else 0.015,
                        enabled=True,
                    )
                total_loss = total_loss + self._tolf_criterion(
                    m.last_tolf_logvars, m.last_tolf_bboxes, batch, num_dn=m.last_tolf_num_dn
                )
                m.last_tolf_logvars = None
                m.last_tolf_bboxes = None
    return total_loss, loss_items


RTDETRDetectionModel.init_criterion = _uav_init_criterion
RTDETRDetectionModel.loss = _uav_loss
# <<< [UAV_PAPER_INNOVATIONS_END] <<<
