"""MedicalSAM2, Small, one image per set. Numerical tensors only, no downloads.

The first image sees an empty self-sorting bank, so the encoder's raw feature map
is decoded (no video no-memory embedding). The memory encoder still runs. This
workload measures neither volume propagation nor multi-frame memory attention.
"""

import torch
from torch import nn
from torch.nn import functional as F

from pilot_weights import values

SIDE = 256
CLICKS = ((120, 136, 1), (32, 32, 0), (88, 104, 1), (205, 142, 0),
          (156, 164, 1), (48, 228, 0), (125, 204, 1), (117, 46, 0))


def weights(seed, name, shape):
    """Match MedicalSam2Bench.Weights in HF checkpoint order, before any transpose."""
    if name == "shared_image_embedding.positional_embedding":
        name = "prompt_encoder.shared_embedding.positional_embedding"
    fourier = name.endswith("positional_embedding")
    if name == "mask_decoder.pred_obj_score_head.proj_out.bias":
        return torch.full(shape, 2.0)
    if "layer_norm" in name and name.endswith(".weight"):
        return torch.ones(shape)
    if name.endswith(".scale"):
        return torch.full(shape, 1e-6)
    if not (fourier or name.endswith(".weight")):
        return torch.zeros(shape)
    return values(seed, name, shape, 1.0 / 16384 if fourier else 1.0 / 1048576)


def build(seed):
    # These private entry points are pinned to the revision of transformers in requirements.txt.
    from transformers import Sam2HieraDetConfig, Sam2VisionConfig
    from transformers.models.sam2_video import modeling_sam2_video as sv

    backbone = Sam2HieraDetConfig(
        hidden_size=96, embed_dim_per_stage=[96, 192, 384, 768],
        num_attention_heads_per_stage=[1, 2, 4, 8], blocks_per_stage=[1, 2, 11, 2],
        window_size_per_stage=[8, 4, 14, 7], global_attention_blocks=[7, 10, 13],
        image_size=[SIDE, SIDE], window_positional_embedding_background_size=[7, 7],
    )
    vision = Sam2VisionConfig(
        backbone_config=backbone, backbone_channel_list=[768, 384, 192, 96],
        backbone_feature_sizes=[[64, 64], [32, 32], [16, 16]], fpn_hidden_size=256,
    )
    config = sv.Sam2VideoConfig(
        vision_config=vision, prompt_encoder_config=sv.Sam2VideoPromptEncoderConfig(image_size=SIDE),
        mask_decoder_config=sv.Sam2VideoMaskDecoderConfig(), image_size=SIDE,
        memory_attention_rope_feat_sizes=[16, 16],
        enable_temporal_pos_encoding_for_object_pointers=False, enable_occlusion_spatial_embedding=False,
    )
    model = sv.Sam2VideoModel(config)
    with torch.no_grad():
        for name, p in model.state_dict().items():
            p.copy_(weights(seed, name, p.shape))
    return model


def prediction_loss(prediction, target):
    """The one-mask, one-present-object specialization of MultiStepMultiMasksAndIous."""
    logits = prediction.high_res_masks.reshape_as(target)
    probability = logits.sigmoid()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    miss = probability + target - 2 * probability * target
    focal = (cross_entropy * miss.square() * (0.75 - 0.5 * target)).mean()
    dice = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    foreground = logits > 0
    present = target > 0
    iou = (foreground & present).sum() / (foreground | present).sum().clamp_min(1)
    iou_loss = (prediction.iou_scores.reshape(()) - iou).abs()
    visibility = F.softplus(-prediction.object_score_logits.reshape(()))
    return 20 * focal + dice + iou_loss + visibility


class MedicalSam2Bench(nn.Module):
    gradient_clip_norm = None  # Plain SGD, matching PilotWeights.Sgd.

    def __init__(self, seed):
        super().__init__()
        self.network = build(seed)
        # Transformers registers this unused video-only placeholder. Medical SAM 2
        # has no such positional vector and the upstream forward never reads it.
        self.network.no_memory_positional_encoding.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    @staticmethod
    def make_batch(batch_size, device):
        if batch_size != 1:
            raise ValueError("Medical SAM 2 requires a single image per set")
        y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
        inside = ((x - 120).square() + (y - 136).square() < 72 * 72).float()
        channels = torch.arange(3).view(3, 1, 1)
        image = (((13 * x + 7 * y + 29 * channels) & 127) + 128 * inside) / 256
        return image.unsqueeze(0).to(device), inside.unsqueeze(0).to(device)

    def make_optimizer(self, *, fused=None):
        return torch.optim.SGD(self.parameters(), lr=1e-4, fused=fused)

    def _features(self, image):
        vision = self.network.get_image_features((image - self.mean) / self.std, return_dict=True)
        maps = vision.fpn_hidden_states
        embeddings = [feat.permute(1, 2, 0).reshape(1, -1, *size)
                      for feat, size in zip(maps, self.network.backbone_feature_sizes, strict=True)]
        return maps[-1], embeddings

    def _decode(self, embeddings, prompts, previous=None):
        points = labels = None
        if prompts:
            device = embeddings[-1].device
            points = torch.tensor([[[(x, y) for x, y, _ in prompts]]], device=device, dtype=torch.float32)
            labels = torch.tensor([[[label for _, _, label in prompts]]], device=device, dtype=torch.int32)
        return self.network._single_frame_forward(
            image_embeddings=embeddings, input_points=points, input_labels=labels,
            input_masks=previous, multimask_output=False,
        )

    def _store_memory(self, features, result):
        # Each image starts a new set. Keep the final frame's encoded memory observable
        # to compiled callers without carrying a graph or conditioning the next image.
        memory, position = self.network._encode_new_memory(
            features, result.high_res_masks, result.object_score_logits, is_mask_from_pts=self.training,
        )
        self.last_memory = (memory.detach(), position.detach())

    def forward(self, image):
        features, embeddings = self._features(image)
        result = self._decode(embeddings, [])
        self._store_memory(features, result)
        return F.interpolate(result.pred_masks, size=(SIDE, SIDE), mode="bilinear", align_corners=False)

    def training_loss(self, image, target):
        # Use the same eight annotations on every launch. Sampling corrections from
        # thresholded predictions would let a one-pixel difference alter all later prompts.
        features, embeddings = self._features(image)
        result = self._decode(embeddings, CLICKS[:1])
        total = prediction_loss(result, target)
        for count in range(2, len(CLICKS) + 1):
            result = self._decode(embeddings, CLICKS[:count], result.pred_masks)
            total = total + prediction_loss(result, target)
        self._store_memory(features, result)
        return total
