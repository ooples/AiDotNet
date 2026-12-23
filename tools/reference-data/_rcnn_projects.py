"""Runs MMDetection and Detectron2 from their source trees, for rcnn_preset_reference.py.

Neither project installs beside a current PyTorch without a C++ compiler, so both run from source: their Python code
unchanged, and torchvision's nms and roi_align (the same algorithms) in place of the compiled operators. The directory that the
environment variable RCNN_PROJECTS names must hold

  mmdet-src  https://github.com/open-mmlab/mmdetection at cfd5d3a985b0249de009b67d04f37263e11cdf3d
  d2-src     https://github.com/facebookresearch/detectron2 at 8b61e102e7708427e039ecd9691bf159f4d34e5d
  site       pip install --no-deps --target site mmengine==0.10.7 mmcv-lite==2.2.0 pycocotools yacs omegaconf cloudpickle
             termcolor tabulate portalocker addict yapf platformdirs shapely terminaltables six fvcore iopath
             antlr4-python3-runtime==4.9.3

Both projects cast boxes, anchors and masks to single precision in many places. Here torch.float32 and Tensor.float mean double
precision, so the references carry no rounding of theirs.
"""
import collections
import importlib.machinery
import io
import os
import pickle
import sys
import types
import typing

import numpy as np
import torch
import torchvision
from torch import nn

ROOT = os.environ.get("RCNN_PROJECTS", "")
MMDETECTION = os.path.join(ROOT, "mmdet-src")
DETECTRON2 = os.path.join(ROOT, "d2-src")
STUBS = ("scipy", "matplotlib", "seaborn", "mmpretrain", "cityscapesscripts", "pkg_resources")


class _Absent(types.ModuleType):
    """A module that is not there: its classes are empty and its functions raise when called."""

    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name[0].isupper():
            return type(name, (nn.Module,), {})

        def missing(*args, **kwargs):
            raise NotImplementedError(f"{self.__name__}.{name}")
        return missing


class _Finder:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in STUBS or name.startswith("mmcv.ops.") or name == "detectron2._C":
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        return _Absent(spec.name)

    def exec_module(self, module):
        pass


class RoIAlign(nn.Module):
    """mmcv.ops.RoIAlign over torchvision's operator."""

    def __init__(self, output_size, spatial_scale=1.0, sampling_ratio=0, pool_mode="avg", aligned=True):
        super().__init__()
        assert pool_mode == "avg"
        self.output_size = (output_size, output_size) if isinstance(output_size, int) else tuple(output_size)
        self.spatial_scale, self.sampling_ratio, self.aligned = spatial_scale, sampling_ratio, aligned

    def forward(self, features, rois):
        return torchvision.ops.roi_align(features, rois, self.output_size, self.spatial_scale, self.sampling_ratio, self.aligned)


def roi_align(features, rois, output_size, spatial_scale=1.0, sampling_ratio=0, pool_mode="avg", aligned=True):
    return RoIAlign(output_size, spatial_scale, sampling_ratio, pool_mode, aligned)(features, rois)


def nms(boxes, scores, iou_threshold, offset=0, score_threshold=0, max_num=-1):
    assert offset == 0 and score_threshold == 0
    kept = torchvision.ops.nms(boxes, scores, iou_threshold)
    kept = kept[:max_num] if max_num > 0 else kept
    return torch.cat([boxes[kept], scores[kept, None]], 1), kept


def _mmcv_ops():
    """mmcv.ops with mmcv's own batched_nms over the operators above."""
    import mmcv
    mmcv.__version__ = "2.1.0"  # MMDetection 3.3 refuses 2.2, which changed nothing it uses here
    ops = _Absent("mmcv.ops")
    ops.RoIAlign, ops.roi_align, ops.nms = RoIAlign, roi_align, nms
    with open(os.path.join(ROOT, "site", "mmcv", "ops", "nms.py"), encoding="utf-8") as handle:
        source = handle.read()
    start = source.index("def batched_nms")
    ends = [end for end in (source.find("\ndef ", start), source.find("\n@", start)) if end > 0]
    names = {**vars(typing), "torch": torch, "Tensor": torch.Tensor, "nms": nms}
    exec(compile(source[start:min(ends + [len(source)])], "mmcv/ops/nms.py", "exec"), names)
    ops.batched_nms = names["batched_nms"]
    sys.modules["mmcv.ops"] = mmcv.ops = ops
    for name in ("nms", "roi_align"):
        module = sys.modules[f"mmcv.ops.{name}"] = _Absent(f"mmcv.ops.{name}")
        module.batched_nms, module.nms, module.RoIAlign, module.roi_align = ops.batched_nms, nms, RoIAlign, roi_align


def activate():
    """Makes both projects importable; call it before importing either."""
    assert os.path.isdir(MMDETECTION) and os.path.isdir(DETECTRON2), "RCNN_PROJECTS must name the directory described above"
    sys.path[:0] = [os.path.join(ROOT, "site"), MMDETECTION, DETECTRON2]
    sys.meta_path.insert(0, _Finder())
    # Recent PyTorch versions have no TorchScript; the projects only decorate functions with it.
    for name in ("script", "script_if_tracing", "unused", "ignore", "export", "script_method"):
        if not hasattr(torch.jit, name):
            setattr(torch.jit, name, lambda f=None, *_, **__: f if f is not None else (lambda g: g))
    for name in ("is_scripting", "is_tracing"):
        if not hasattr(torch.jit, name):
            setattr(torch.jit, name, lambda: False)
    torch.set_default_dtype(torch.float64)
    torch.float32 = torch.float64
    torch.Tensor.float = torch.Tensor.double
    _mmcv_ops()


class _NumpyUnpickler(pickle.Unpickler):
    """Creates NumPy arrays and Python's basic types, nothing else."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"): np.zeros(0).__reduce__()[0], ("numpy", "ndarray"): np.ndarray,
               ("numpy", "dtype"): np.dtype, ("collections", "OrderedDict"): collections.OrderedDict}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return self.ALLOWED[module, name]


def numpy_state(content):
    """The model of a Detectron2 .pkl file as tensors."""
    return {name: torch.from_numpy(np.array(value)) for name, value in _NumpyUnpickler(io.BytesIO(content)).load()["model"].items()}
