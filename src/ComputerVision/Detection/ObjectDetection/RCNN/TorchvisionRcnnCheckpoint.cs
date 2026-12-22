using System.IO;
using System.Security.Cryptography;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>The parts torchvision's Faster and Mask R-CNN checkpoints share.</summary>
internal static class TorchvisionRcnnCheckpoint
{
    /// <summary>The epsilon of the backbone's batch norms.</summary>
    internal const double LayerEpsilon = 1e-5;

    // torchvision names its files by the start of their SHA-256. It runs these two, trained before its FrozenBatchNorm2d
    // had an epsilon, with an epsilon of zero (overwrite_eps): fasterrcnn_resnet50_fpn and maskrcnn_resnet50_fpn, COCO_V1.
    private static readonly string[] WithoutEpsilon = { "258FB6C6", "BF2D0C1E" };

    /// <summary>The stem and the four residual stages, the layers torchvision counts in <c>trainable_backbone_layers</c>.</summary>
    internal const int BackboneLayers = 5;

    /// <summary>The convolutions and norms of the first <paramref name="count"/> of <see cref="BackboneLayers"/>.</summary>
    internal static IEnumerable<LayerBase<T>> FirstLayers<T>(ResNetTrunk<T> trunk, int count)
    {
        if (count < 1) return Array.Empty<LayerBase<T>>();
        return new LayerBase<T>[] { trunk.StemConv, trunk.StemNorm }.Concat(trunk.Stages.Take(count - 1).SelectMany(stage => stage)
            .SelectMany(block => new LayerBase<T>?[]
            {
                block.Conv1, block.Norm1, block.Conv2, block.Norm2, block.Conv3, block.Norm3, block.DownsampleConv, block.DownsampleNorm,
            }).OfType<LayerBase<T>>());
    }

    /// <summary>The epsilon torchvision runs a published checkpoint's batch norms with.</summary>
    internal static double BatchNormEpsilon(string path)
    {
        using var stream = File.OpenRead(path);
        using var sha = SHA256.Create();
        string digest = BitConverter.ToString(sha.ComputeHash(stream), 0, 4).Replace("-", string.Empty);
        return WithoutEpsilon.Contains(digest) ? 0.0 : LayerEpsilon;
    }

    /// <summary>
    /// Loads <c>backbone.body</c> and <c>backbone.fpn</c>. An epsilon other than the layers' own moves into the stored
    /// variances, which the layers add their epsilon to.
    /// </summary>
    internal static void LoadBackbone<T>(TorchTensorSource source, ResNet<T> backbone, FPN<T> pyramid, double batchNormEpsilon)
    {
        backbone.LoadTorchWeights(source.WithPrefix("backbone.body."));
        pyramid.LoadTorchWeights(source.WithPrefix("backbone.fpn."));
        if (batchNormEpsilon == LayerEpsilon) return;
        foreach (var norm in backbone.Trunk.OwnedLayers.OfType<BatchNormalizationLayer<T>>())
            TorchParameters.BatchNorm(norm, Values(norm.GetGamma()), Values(norm.GetBeta()), Values(norm.GetRunningMean()),
                Values(norm.GetRunningVariance()).Select(v => v + batchNormEpsilon - LayerEpsilon).ToArray());
    }

    private static double[] Values<T>(Tensor<T> tensor) => tensor.Contiguous().Cast<double>().ToArray();
}
