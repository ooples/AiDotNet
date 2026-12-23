"""kMaX-DeepLab transformer-decoder forward reference (SegmentationForwardReferenceTests.KMaX_*): the k-means mask
transformer decoder of kMaX-DeepLab (Yu et al., "k-means Mask Transformer", ECCV 2022). The official PyTorch port
(bytedance/kmax-deeplab, kmax_deeplab/modeling/transformer_decoder/kmax_transformer_decoder.py at main) needs detectron2,
so this is a faithful re-implementation of its modules: ConvBN, get_norm('syncbn') (BatchNorm eps 1e-3), AttentionOperation,
kMaXPredictor, kMaXTransformerLayer and kMaXTransformerDecoder.forward are the port's code line for line, with the widths
it hard-codes (query 256, base_filters 128, 8 heads, FFN 2048, pixel head 256, pixel space 128) made parameters, and
without detectron2's registry, DropPath (drop_path_prob 0) and the auxiliary semantic head (training only). The
aux_outputs' resize of the earlier predictions is the loss's business and is not part of the forward compared here.

Tiny configuration: query width 16 (base_filters 8: key 8, value 16), 2 heads, FFN 24, pixel head 12, pixel space 8,
6 cluster centers, 3 classes + void, one block per scale (dec_layers [1, 1, 1]); pixel features of 10, 12, 14 channels at
2x3, 4x6, 8x12 (strides 32, 16, 8) and the 9-channel 16x24 panoptic features, 0.5 sin(0.07 i + 0.11 c) +
0.25 cos(0.13 i), batch 2. BatchNorm runs in eval mode with filled statistics (mean 0.2 u, variance 1 + 0.5 u), every
other tensor from dinat_reference.py's value() formula by name, in float64.

Run: python tools/reference-data/kmax_forward_reference.py
"""
import math
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from decode_heads_forward_reference import fill  # noqa: E402
from mask2former_forward_reference import features, record  # noqa: E402

SAMPLE_STRIDE = 5
CHANNELS = [10, 12, 14, 9]
SIZES = [(2, 3), (4, 6), (8, 12), (16, 24)]
BATCH = 2


class SyncBatchNorm(nn.modules.batchnorm._BatchNorm):
    """nn.SyncBatchNorm in eval mode (any input rank, normalized over dim 1)."""

    def _check_input_dim(self, input):
        pass


def get_activation(name):
    if name is None or name.lower() == 'none':
        return nn.Identity()
    if name == 'relu':
        return nn.ReLU()
    elif name == 'gelu':
        return nn.GELU()


def get_norm(name, channels):
    if name is None or name.lower() == 'none':
        return nn.Identity()

    if name.lower() == 'syncbn':
        return SyncBatchNorm(channels, eps=1e-3, momentum=0.01)


class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, norm=None, act=None,
                 conv_type='2d'):
        super().__init__()

        if conv_type == '2d':
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        elif conv_type == '1d':
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

        self.norm = get_norm(norm, out_channels)
        self.act = get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


def add_bias_towards_void(query_class_logits, void_prior_prob=0.9):
    class_logits_shape = query_class_logits.shape
    init_bias = [0.0] * class_logits_shape[-1]
    init_bias[-1] = math.log(
      (class_logits_shape[-1] - 1) * void_prior_prob / (1 - void_prior_prob))
    return query_class_logits + torch.tensor(init_bias, dtype=query_class_logits.dtype).to(query_class_logits)


class AttentionOperation(nn.Module):
    def __init__(self, channels_v, num_heads):
        super().__init__()
        self._batch_norm_similarity = get_norm('syncbn', num_heads)
        self._batch_norm_retrieved_value = get_norm('syncbn', channels_v)

    def forward(self, query, key, value):
        N, _, _, L = query.shape
        _, num_heads, C, _ = value.shape
        similarity_logits = torch.einsum('bhdl,bhdm->bhlm', query, key)
        similarity_logits = self._batch_norm_similarity(similarity_logits)
        attention_weights = F.softmax(similarity_logits, dim=-1)
        retrieved_value = torch.einsum(
            'bhlm,bhdm->bhdl', attention_weights, value)
        retrieved_value = retrieved_value.reshape(N, num_heads * C, L)
        retrieved_value = self._batch_norm_retrieved_value(
            retrieved_value)
        retrieved_value = F.gelu(retrieved_value)
        return retrieved_value


class kMaXPredictor(nn.Module):
    def __init__(self, in_channel_pixel, in_channel_query, num_classes, pixel_head, pixel_space):
        super().__init__()
        self._pixel_space_head_conv0bnact = ConvBN(in_channel_pixel, in_channel_pixel, kernel_size=5, groups=in_channel_pixel, padding=2, bias=False,
                                                   norm='syncbn', act='gelu')
        self._pixel_space_head_conv1bnact = ConvBN(in_channel_pixel, pixel_head, kernel_size=1, bias=False, norm='syncbn', act='gelu')
        self._pixel_space_head_last_convbn = ConvBN(pixel_head, pixel_space, kernel_size=1, bias=True, norm='syncbn', act=None)

        self._transformer_mask_head = ConvBN(in_channel_query, pixel_space, kernel_size=1, bias=False, norm='syncbn', act=None, conv_type='1d')
        self._transformer_class_head = ConvBN(in_channel_query, num_classes, kernel_size=1, norm=None, act=None, conv_type='1d')

        self._pixel_space_mask_batch_norm = get_norm('syncbn', channels=1)

    def forward(self, mask_embeddings, class_embeddings, pixel_feature):
        pixel_space_feature = self._pixel_space_head_conv0bnact(pixel_feature)
        pixel_space_feature = self._pixel_space_head_conv1bnact(pixel_space_feature)
        pixel_space_feature = self._pixel_space_head_last_convbn(pixel_space_feature)
        pixel_space_normalized_feature = F.normalize(pixel_space_feature, p=2, dim=1)

        cluster_class_logits = self._transformer_class_head(class_embeddings).permute(0, 2, 1).contiguous()
        cluster_class_logits = add_bias_towards_void(cluster_class_logits)
        cluster_mask_kernel = self._transformer_mask_head(mask_embeddings)
        mask_logits = torch.einsum('bchw,bcn->bnhw',
          pixel_space_normalized_feature, cluster_mask_kernel)

        mask_logits = self._pixel_space_mask_batch_norm(mask_logits.unsqueeze(dim=1)).squeeze(dim=1)

        return {
            'class_logits': cluster_class_logits,
            'mask_logits': mask_logits,
            'pixel_feature': pixel_space_normalized_feature}


class kMaXTransformerLayer(nn.Module):
    def __init__(self, num_classes, in_channel_pixel, in_channel_query, base_filters, num_heads, ffn, pixel_head,
                 pixel_space, bottleneck_expansion=2, key_expansion=1, value_expansion=2):
        super().__init__()

        self._num_classes = num_classes
        self._num_heads = num_heads
        self._bottleneck_channels = int(round(base_filters * bottleneck_expansion))
        self._total_key_depth = int(round(base_filters * key_expansion))
        self._total_value_depth = int(round(base_filters * value_expansion))

        self._query_conv1_bn_act = ConvBN(in_channel_query, self._bottleneck_channels, kernel_size=1, bias=False,
                                          norm='syncbn', act='gelu', conv_type='1d')

        self._pixel_conv1_bn_act = ConvBN(in_channel_pixel, self._bottleneck_channels, kernel_size=1, bias=False,
                                          norm='syncbn', act='gelu')

        self._query_qkv_conv_bn = ConvBN(self._bottleneck_channels, self._total_key_depth * 2 + self._total_value_depth, kernel_size=1, bias=False,
                                          norm='syncbn', act=None, conv_type='1d')

        self._pixel_v_conv_bn = ConvBN(self._bottleneck_channels, self._total_value_depth, kernel_size=1, bias=False,
                                          norm='syncbn', act=None)

        self._query_self_attention = AttentionOperation(channels_v=self._total_value_depth, num_heads=num_heads)

        self._query_conv3_bn = ConvBN(self._total_value_depth, in_channel_query, kernel_size=1, bias=False,
                                          norm='syncbn', act=None, conv_type='1d')

        self._query_ffn_conv1_bn_act = ConvBN(in_channel_query, ffn, kernel_size=1, bias=False,
                                          norm='syncbn', act='gelu', conv_type='1d')
        self._query_ffn_conv2_bn = ConvBN(ffn, in_channel_query, kernel_size=1, bias=False,
                                          norm='syncbn', act=None, conv_type='1d')

        self._predcitor = kMaXPredictor(in_channel_pixel=self._bottleneck_channels,
            in_channel_query=self._bottleneck_channels, num_classes=num_classes, pixel_head=pixel_head, pixel_space=pixel_space)
        self._kmeans_query_batch_norm_retrieved_value = get_norm('syncbn', self._total_value_depth)
        self._kmeans_query_conv3_bn = ConvBN(self._total_value_depth, in_channel_query, kernel_size=1, bias=False,
                                          norm='syncbn', act=None, conv_type='1d')

    def forward(self, pixel_feature, query_feature):
        N, C, H, W = pixel_feature.shape
        _, D, L = query_feature.shape
        pixel_space = self._pixel_conv1_bn_act(F.gelu(pixel_feature))
        query_space = self._query_conv1_bn_act(query_feature)

        pixel_value = self._pixel_v_conv_bn(pixel_space)
        pixel_value = pixel_value.reshape(N, self._total_value_depth, H*W)
        prediction_result = self._predcitor(
            mask_embeddings=query_space, class_embeddings=query_space, pixel_feature=pixel_space)

        with torch.no_grad():
            clustering_result = prediction_result['mask_logits'].flatten(2).detach()
            index = clustering_result.max(1, keepdim=True)[1]
            clustering_result = torch.zeros_like(clustering_result, memory_format=torch.legacy_contiguous_format).scatter_(1, index, 1.0)

        kmeans_update = torch.einsum('blm,bdm->bdl', clustering_result, pixel_value)

        kmeans_update = self._kmeans_query_batch_norm_retrieved_value(kmeans_update)
        kmeans_update = self._kmeans_query_conv3_bn(kmeans_update)
        query_feature = query_feature + kmeans_update

        query_qkv = self._query_qkv_conv_bn(query_space)
        query_q, query_k, query_v = torch.split(query_qkv,
         [self._total_key_depth, self._total_key_depth, self._total_value_depth], dim=1)
        query_q = query_q.reshape(N, self._num_heads, self._total_key_depth//self._num_heads, L)
        query_k = query_k.reshape(N, self._num_heads, self._total_key_depth//self._num_heads, L)
        query_v = query_v.reshape(N, self._num_heads, self._total_value_depth//self._num_heads, L)
        self_attn_update = self._query_self_attention(query_q, query_k, query_v)
        self_attn_update = self._query_conv3_bn(self_attn_update)
        query_feature = query_feature + self_attn_update
        query_feature = F.gelu(query_feature)

        ffn_update = self._query_ffn_conv1_bn_act(query_feature)
        ffn_update = self._query_ffn_conv2_bn(ffn_update)
        query_feature = query_feature + ffn_update
        query_feature = F.gelu(query_feature)

        return query_feature, prediction_result


class kMaXTransformerDecoder(nn.Module):
    def __init__(self, dec_layers, in_channels, num_classes, num_queries, query, base_filters, heads, ffn, pixel_head,
                 pixel_space):
        super().__init__()
        self._kmax_transformer_layers = nn.ModuleList()
        self._num_blocks = dec_layers
        os2channels = {32: in_channels[0], 16: in_channels[1], 8: in_channels[2]}
        for index, output_stride in enumerate([32, 16, 8]):
            for _ in range(self._num_blocks[index]):
                self._kmax_transformer_layers.append(
                    kMaXTransformerLayer(num_classes=num_classes+1, in_channel_pixel=os2channels[output_stride],
                                         in_channel_query=query, base_filters=base_filters, num_heads=heads, ffn=ffn,
                                         pixel_head=pixel_head, pixel_space=pixel_space))
        self._num_queries = num_queries
        self._cluster_centers = nn.Embedding(query, num_queries)
        self._class_embedding_projection = ConvBN(query, query, kernel_size=1, bias=False, norm='syncbn', act='gelu',
                                                  conv_type='1d')
        self._mask_embedding_projection = ConvBN(query, query, kernel_size=1, bias=False, norm='syncbn', act='gelu',
                                                 conv_type='1d')
        self._predcitor = kMaXPredictor(in_channel_pixel=in_channels[-1], in_channel_query=query,
                                        num_classes=num_classes+1, pixel_head=pixel_head, pixel_space=pixel_space)

    def forward(self, x, panoptic_features):
        B = x[0].shape[0]
        cluster_centers = self._cluster_centers.weight.unsqueeze(0).repeat(B, 1, 1)
        current_transformer_idx = 0
        predictions = []
        for i, feat in enumerate(x):
            for _ in range(self._num_blocks[i]):
                cluster_centers, prediction_result = self._kmax_transformer_layers[current_transformer_idx](
                    pixel_feature=feat, query_feature=cluster_centers
                )
                predictions.append(prediction_result)
                current_transformer_idx += 1
        class_embeddings = self._class_embedding_projection(cluster_centers)
        mask_embeddings = self._mask_embedding_projection(cluster_centers)
        predictions.append(self._predcitor(
            class_embeddings=class_embeddings,
            mask_embeddings=mask_embeddings,
            pixel_feature=panoptic_features,
        ))
        return predictions


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    maps = features(CHANNELS, SIZES, BATCH)
    decoder = kMaXTransformerDecoder(dec_layers=[1, 1, 1], in_channels=CHANNELS, num_classes=3, num_queries=6, query=16,
                                     base_filters=8, heads=2, ffn=24, pixel_head=12, pixel_space=8).double().eval()
    fill(decoder, lambda n: n)
    with torch.no_grad():
        predictions = decoder(maps[:3], maps[3])
    count = sum(t.numel() for t in decoder.parameters())
    data = {"sample_stride": SAMPLE_STRIDE, "channels": CHANNELS, "sizes": [list(s) for s in SIZES], "batch": BATCH,
            "parameter_count": count,
            "predictions": [{"class_logits": record(p["class_logits"], SAMPLE_STRIDE),
                             "mask_logits": record(p["mask_logits"], SAMPLE_STRIDE),
                             "pixel_feature": record(p["pixel_feature"], SAMPLE_STRIDE)} for p in predictions]}
    print("parameters", count, [round(float(p["mask_logits"].abs().sum()), 6) for p in predictions])
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/kmax_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
