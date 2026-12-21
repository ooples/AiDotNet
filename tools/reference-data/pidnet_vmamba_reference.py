"""PIDNet and VMamba references (PIDNetVMambaArchitectureTests): the official implementations, run in float64 eval mode.

PIDNet: XuJiacong/PIDNet models/pidnet.py and models/model_utils.py at the commit pinned below, pure PyTorch, run
unchanged. Two small configurations keep every architectural element of the published ones: "pidnet_s" is PIDNet-S's
structure (m=2, n=3: the light D branch with a bottleneck stage, PAPPM and Light_Bag; PIDNet-M is the same structure
at width 64) and "pidnet_l" is PIDNet-L's (m=3, n=4: basic-block D branch, DAPPM and Bag), both at width 8 with
ppm_planes 8, 3 classes and 64x96 images. Each runs with augment=True (get_seg_model: the P-branch head, the main
output and the boundary head) and the S configuration also with augment=False (get_pred_model, inference only).
"pidnet_s_full" is PIDNet-S at its published widths (get_pred_model, 3 classes) on a 64x64 image, its logits resized to
the image as the official evaluation does, for the public PIDNet<T>.Predict.

VMamba: MzeroMiko/VMamba classification/models/vmamba.py (Backbone_VSSM, as segmentation/model.py's MM_VSSM wraps
it) with the settings of segmentation/configs/vssm1/upernet_vssm_4xb4-160k_ade20k-512x512_tiny.py: channel-first
LayerNorm2d, patch embed v2, downsample v3, forward_type v05_noz, ssm_d_state 1, ssm_conv 3 without bias, mlp_ratio
4. The repository's own pure-PyTorch paths run: csm_triton.py's torch cross scan / merge (CrossScanF / CrossMergeF, which cross_scan_fn selects for CPU tensors; called
directly because cross_scan_fn's torch.cuda.device context rejects a CPU device in current torch) and
csms6s.py's selective_scan_torch (taken when no CUDA extension imports). Its triton, mamba2 and fvcore imports are stubs,
and torch.float / Tensor.float are pointed at float64 so the scan's float32 casts keep the run in double precision.
The heads are mmsegmentation's own UPerHead, PPM and FCNHead source files (open-mmlab/mmsegmentation at the commit
pinned below) as upernet_swin builds them; mmseg/mmcv/mmengine are not installed, so their base class and ConvModule
are re-implemented faithfully below (BaseDecodeHead's input selection, Dropout2d and 1x1 conv_seg; mmcv ConvModule's
bias-free conv, BatchNorm and ReLU). Two small cases: "vmamba_t" (dims 8, depths 1, 1, 2, 1, ssm_ratio 1 as T) and
"vmamba_s" (ssm_ratio 2 as S and B, state 2), a 16-channel UPerHead with pool scales 1, 2, 3, 6 and an 8-channel
FCN auxiliary head on stage 2, 3 classes, on two 64x64 images. The fixture records the four stage outputs, the decode
logits (1/4), the auxiliary logits (1/16) and the decode logits resized to the image (EncoderDecoder's inference).

Every floating-point parameter and buffer is filled from _segmentation_reference.value(name) (gain 1); the C# test
regenerates the same values by name. Default: verify the fixture; --write: regenerate
tests/AiDotNet.Tests/ComputerVision/ReferenceData/pidnet_vmamba_reference.json.
"""
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
import _segmentation_reference as ref  # noqa: E402

RELATIVE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/pidnet_vmamba_reference.json"
PIDNET_REPO, PIDNET_COMMIT = "XuJiacong/PIDNet", "4c158cf24ce432f0a8cb43364fae38d93cee0dc3"
VMAMBA_REPO, VMAMBA_COMMIT = "MzeroMiko/VMamba", "2ed52ead062a51a64521ed3871d52914bf532876"
MMSEG_REPO, MMSEG_COMMIT = "open-mmlab/mmsegmentation", "b040e147adfa027bbc071b624bedf0ae84dfc922"
SAMPLE_STRIDE = 13


def _package(name, **attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def pidnet_cases():
    utils = ref.fetch(PIDNET_REPO, PIDNET_COMMIT, "models/model_utils.py", "pidnet")
    main = ref.fetch(PIDNET_REPO, PIDNET_COMMIT, "models/pidnet.py", "pidnet")
    _package("pidnet_models")
    ref.import_file("pidnet_models.model_utils", utils)
    pidnet = ref.import_file("pidnet_models.pidnet", main)
    image = ref.sample_input([2, 3, 64, 96])
    cases = {}
    for name, m, n, head, augments in (("pidnet_s", 2, 3, 8, (True, False)), ("pidnet_l", 3, 4, 16, (True,))):
        for augment in augments:
            model = pidnet.PIDNet(m=m, n=n, num_classes=3, planes=8, ppm_planes=8, head_planes=head, augment=augment).double()
            ref.fill(model)
            model.eval()
            with torch.no_grad():
                out = model(image)
            count = sum(p.numel() for p in model.parameters())
            if augment:
                cases[name] = {"m": m, "n": n, "planes": 8, "ppm_planes": 8, "head_planes": head, "classes": 3,
                               "image": [2, 3, 64, 96], "parameter_count": count, "p": ref.record(out[0], SAMPLE_STRIDE),
                               "main": ref.record(out[1], SAMPLE_STRIDE), "d": ref.record(out[2], SAMPLE_STRIDE)}
            else:
                cases[name]["inference_parameter_count"] = count
                cases[name]["inference"] = ref.record(out, SAMPLE_STRIDE)
    # PIDNet-S itself (get_pred_model("pidnet_s"), 3 classes) on one 64x64 image, its logits resized to the image as the
    # official evaluation does (utils/function.py: bilinear, ALIGN_CORNERS False): the public PIDNet<T>.Predict.
    model = pidnet.PIDNet(m=2, n=3, num_classes=3, planes=32, ppm_planes=96, head_planes=128, augment=False).double()
    ref.fill(model)
    model.eval()
    image = ref.sample_input([1, 3, 64, 64])
    with torch.no_grad():
        predicted = F.interpolate(model(image), size=[64, 64], mode="bilinear", align_corners=False)
    cases["pidnet_s_full"] = {"image": [1, 3, 64, 64], "classes": 3, "predicted": ref.record(predicted, SAMPLE_STRIDE)}
    return cases


# ---------------------------------------------------------------- mmseg heads

class ConvModule(nn.Module):
    """mmcv.cnn.ConvModule with norm_cfg BN and the default ReLU: conv (bias 'auto' = off with a norm), norm, act."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, conv_cfg=None,
                 norm_cfg=None, act_cfg=dict(type="ReLU"), inplace=True, **kwargs):
        super().__init__()
        assert norm_cfg is not None and act_cfg == dict(type="ReLU")
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activate = nn.ReLU(inplace=inplace)

    def forward(self, x):
        return self.activate(self.bn(self.conv(x)))


class BaseDecodeHead(nn.Module):
    """mmseg BaseDecodeHead's inference parts: input selection, Dropout2d and the 1x1 conv_seg (with bias)."""

    def __init__(self, in_channels, channels, *, num_classes, dropout_ratio=0.1, conv_cfg=None, norm_cfg=None,
                 act_cfg=dict(type="ReLU"), in_index=-1, input_transform=None, align_corners=False, **kwargs):
        super().__init__()
        self.input_transform = input_transform
        self.in_index = in_index
        self.in_channels = in_channels
        self.channels = channels
        self.conv_cfg, self.norm_cfg, self.act_cfg = conv_cfg, norm_cfg, act_cfg
        self.align_corners = align_corners
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None

    def _transform_inputs(self, inputs):
        if self.input_transform == "multiple_select":
            return [inputs[i] for i in self.in_index]
        return inputs[self.in_index]

    def cls_seg(self, feat):
        if self.dropout is not None:
            feat = self.dropout(feat)
        return self.conv_seg(feat)


def mmseg_heads():
    def resize(input, size=None, scale_factor=None, mode="nearest", align_corners=None, warning=True):
        return F.interpolate(input, size, scale_factor, mode, align_corners)

    registry = types.SimpleNamespace(register_module=lambda *a, **k: (lambda cls: cls))
    _package("mmcv")
    _package("mmcv.cnn", ConvModule=ConvModule)
    _package("mmseg")
    _package("mmseg.registry", MODELS=registry)
    _package("mmseg.models")
    _package("mmseg.models.utils", resize=resize)
    _package("mmseg.models.decode_heads")
    _package("mmseg.models.decode_heads.decode_head", BaseDecodeHead=BaseDecodeHead)
    path = "mmseg/models/decode_heads/"
    ref.import_file("mmseg.models.decode_heads.psp_head", ref.fetch(MMSEG_REPO, MMSEG_COMMIT, path + "psp_head.py", "mmseg"))
    uper = ref.import_file("mmseg.models.decode_heads.uper_head", ref.fetch(MMSEG_REPO, MMSEG_COMMIT, path + "uper_head.py", "mmseg"))
    fcn = ref.import_file("mmseg.models.decode_heads.fcn_head", ref.fetch(MMSEG_REPO, MMSEG_COMMIT, path + "fcn_head.py", "mmseg"))
    return uper.UPerHead, fcn.FCNHead


def vmamba_cases():
    models = "classification/models/"
    folder = os.path.dirname(ref.fetch(VMAMBA_REPO, VMAMBA_COMMIT, models + "vmamba.py", "vmamba"))
    for f in ("csms6s.py", "csm_triton.py"):
        ref.fetch(VMAMBA_REPO, VMAMBA_COMMIT, models + f, "vmamba")
    import timm.models.layers  # noqa: F401  (imports torch._dynamo, which must see the real triton state, before the stub)
    # csm_triton decorates its kernels with @triton.jit at import; a stub lets it import, and CPU tensors take its torch
    # cross scan and merge (cross_scan_fn / cross_merge_fn use the kernels only for CUDA tensors).
    language = _package("triton.language", tensor=None, constexpr=None)
    _package("triton", jit=lambda fn: fn, language=language)
    _package("mamba2")
    _package("mamba2.ssd_minimal", selective_scan_chunk_fn=None)
    _package("fvcore")
    _package("fvcore.nn", FlopCountAnalysis=None, flop_count_str=None, flop_count=None, parameter_count=None)
    for cuda in ("selective_scan_cuda_oflex", "selective_scan_cuda_core", "selective_scan_cuda"):
        sys.modules[cuda] = None
    sys.path.insert(0, folder)
    try:
        vmamba = ref.import_file("vmamba_reference_module", os.path.join(folder, "vmamba.py"))
    finally:
        sys.path.remove(folder)
        del sys.modules["triton"], sys.modules["triton.language"]
    # cross_scan_fn / cross_merge_fn enter torch.cuda.device(x.device), which current torch rejects for a CPU device;
    # call the torch autograd functions they select for CPU tensors (CrossScanF / CrossMergeF) without that context.
    csm = sys.modules["csm_triton"]
    vmamba.cross_scan_fn = lambda x, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=0, force_torch=False: \
        csm.CrossScanF.apply(x, in_channel_first, out_channel_first, one_by_one, scans)
    vmamba.cross_merge_fn = lambda y, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=0, force_torch=False: \
        csm.CrossMergeF.apply(y, in_channel_first, out_channel_first, one_by_one, scans)
    UPerHead, FCNHead = mmseg_heads()

    # The v05 scan casts A, D and the delta bias with .to(torch.float) and selective_scan_torch calls .float(): keep
    # them in float64.
    torch.float = torch.float64
    to_float = torch.Tensor.float
    torch.Tensor.float = lambda self, *a, **k: self if self.dtype == torch.float64 else to_float(self, *a, **k)

    image = ref.sample_input([2, 3, 64, 64])
    cases = {}
    for name, ratio, state in (("vmamba_t", 1.0, 1), ("vmamba_s", 2.0, 2)):
        dims, depths = 8, (1, 1, 2, 1)
        backbone = vmamba.Backbone_VSSM(
            out_indices=(0, 1, 2, 3), pretrained=None, dims=dims, depths=depths, ssm_d_state=state, ssm_dt_rank="auto",
            ssm_ratio=ratio, ssm_conv=3, ssm_conv_bias=False, forward_type="v05_noz", mlp_ratio=4.0,
            downsample_version="v3", patchembed_version="v2", drop_path_rate=0.2, norm_layer="ln2d")
        widths = [dims * 2 ** i for i in range(4)]
        norm = dict(type="BN", requires_grad=True)
        decode = UPerHead(in_channels=widths, in_index=[0, 1, 2, 3], pool_scales=(1, 2, 3, 6), channels=16,
                          dropout_ratio=0.1, num_classes=3, norm_cfg=norm, align_corners=False)
        auxiliary = FCNHead(in_channels=widths[2], in_index=2, channels=8, num_convs=1, concat_input=False,
                            dropout_ratio=0.1, num_classes=3, norm_cfg=norm, align_corners=False)
        model = nn.ModuleDict({"backbone": backbone, "decode_head": decode, "auxiliary_head": auxiliary}).double()
        ref.fill(model)
        model.eval()
        with torch.no_grad():
            features = backbone(image)
            logits, aux = decode(features), auxiliary(features)
        cases[name] = {"dims": dims, "depths": list(depths), "ssm_ratio": ratio, "ssm_d_state": state, "head_channels": 16,
                       "auxiliary_channels": 8, "classes": 3, "image": [2, 3, 64, 64],
                       "parameter_count": sum(p.numel() for p in model.parameters()),
                       "features": [ref.record(f, SAMPLE_STRIDE) for f in features],
                       "logits": ref.record(logits, SAMPLE_STRIDE), "auxiliary": ref.record(aux, SAMPLE_STRIDE),
                       # EncoderDecoder's inference: the decode logits resized to the image (bilinear, align_corners False).
                       "predicted": ref.record(F.interpolate(logits, size=[64, 64], mode="bilinear", align_corners=False),
                                               SAMPLE_STRIDE)}
    return cases


def main():
    args = _fixture.parse_args(__doc__.splitlines()[0])
    torch.set_default_dtype(torch.float64)
    cases = pidnet_cases()
    cases.update(vmamba_cases())
    data = {"generator": "tools/reference-data/pidnet_vmamba_reference.py", "sample_stride": SAMPLE_STRIDE,
            "commits": {PIDNET_REPO: PIDNET_COMMIT, VMAMBA_REPO: VMAMBA_COMMIT, MMSEG_REPO: MMSEG_COMMIT}, "cases": cases}
    ref.finish(args, RELATIVE, data)


if __name__ == "__main__":
    main()
