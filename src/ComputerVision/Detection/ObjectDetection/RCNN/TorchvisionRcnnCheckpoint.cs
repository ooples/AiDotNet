using System.IO;
using System.Security.Cryptography;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>The parts the Faster and Mask R-CNN checkpoints share, under torchvision's names.</summary>
internal static class TorchvisionRcnnCheckpoint
{
    /// <summary>The epsilon of the backbone's batch norms.</summary>
    internal const double LayerEpsilon = 1e-5;

    // torchvision names its files by the start of their SHA-256. It runs these two, trained before its FrozenBatchNorm2d
    // had an epsilon, with an epsilon of zero (overwrite_eps): fasterrcnn_resnet50_fpn and maskrcnn_resnet50_fpn, COCO_V1.
    private static readonly string[] WithoutEpsilon = { "258FB6C6", "BF2D0C1E" };

    /// <summary>The stem and the four residual stages, the layers torchvision counts in <c>trainable_backbone_layers</c>.</summary>
    internal const int BackboneLayers = 5;

    /// <summary>The backbone layers torchvision trains once it starts from published weights.</summary>
    internal const int PublishedTrainableLayers = 3;

    /// <summary>
    /// The backbone tensors that stay as they are when the last <paramref name="trainable"/> layers train: the earlier layers
    /// and, with <paramref name="normsFixed"/>, every batch norm's scale and shift (<c>FrozenBatchNorm2d</c>).
    /// </summary>
    internal static IEnumerable<Tensor<T>> FrozenTensors<T>(ResNetTrunk<T> trunk, int trainable, bool normsFixed)
    {
        var frozen = FirstLayers(trunk, BackboneLayers - trainable);
        if (normsFixed) frozen = frozen.Concat(trunk.OwnedLayers.OfType<BatchNormalizationLayer<T>>());
        return frozen.SelectMany(layer => TensorModelTrainer<T>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<T>)layer));
    }

    /// <summary>Refuses a checkpoint whose class count differs from the model's.</summary>
    internal static void RequireClasses(TorchTensorSource source, int numClasses)
    {
        if (source.ShapeOf("roi_heads.box_predictor.cls_score.weight") is { Length: 2 } shape && shape[0] != numClasses + 1)
            throw new InvalidDataException($"The checkpoint predicts {shape[0] - 1} classes and this model {numClasses}; "
                + $"build the model with NumClasses = {shape[0] - 1}.");
    }

    /// <summary>
    /// The initial weights a preset gives the layers outside the backbone, by torchvision's checkpoint names. torchvision:
    /// the proposal network from N(0, 0.01) with zero biases, the mask branch from Kaiming's normal distribution over the fan-out
    /// with zero biases in its first four convolutions, and everything else as PyTorch starts a layer, uniform within
    /// 1 / sqrt(fan-in). MMDetection and Detectron2: zero biases everywhere, class logits from N(0, 0.01), box deltas from
    /// N(0, 0.001) and uniform fully connected layers, over both fans (MMDetection) or the fan-in (Detectron2).
    /// </summary>
    internal static TorchTensorSource InitialWeights(Random random, RcnnPreset preset)
    {
        bool torchvision = preset == RcnnPreset.Torchvision;
        int fanIn = 1;
        return TorchTensorSource.Generated((name, shape, _, values) =>
        {
            bool Is(string prefix) => name.StartsWith(prefix, StringComparison.Ordinal);
            bool bias = name.EndsWith(".bias", StringComparison.Ordinal);
            if (!bias) fanIn = shape.Skip(1).Aggregate(1, (a, b) => a * b); // a layer's bias is asked for after its weight
            bool proposal = Is("rpn."), mask = Is("roi_heads.mask_");
            if (bias && (!torchvision || proposal || Is("roi_heads.mask_head.")))
            {
                values.Clear();
                return;
            }

            double fanOut = bias ? 1 : shape[0] * shape.Skip(2).Aggregate(1, (a, b) => a * b);
            // The standard deviation of a normal distribution, or 0 for a uniform one within the bound.
            double deviation = bias ? 0 : proposal ? 0.01 : mask ? Math.Sqrt(2.0 / fanOut) : 0, bound = 1.0 / Math.Sqrt(fanIn);
            if (!torchvision)
            {
                if (Is("roi_heads.box_predictor.cls_score")) deviation = 0.01;
                if (Is("roi_heads.box_predictor.bbox_pred")) deviation = 0.001;
                if (preset == RcnnPreset.Detectron2 && Is("roi_heads.mask_predictor.mask_fcn_logits")) deviation = 0.001;
                bound = Math.Sqrt(preset == RcnnPreset.MMDetection ? 6.0 / (fanIn + fanOut) : 3.0 / fanIn);
            }
            for (int i = 0; i < values.Length; i++)
                values[i] = deviation == 0
                    ? ((2 * random.NextDouble()) - 1) * bound
                    : deviation * Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        });
    }

    /// <summary>The convolutions and norms of the first <paramref name="count"/> of <see cref="BackboneLayers"/>.</summary>
    internal static IEnumerable<LayerBase<T>> FirstLayers<T>(ResNetTrunk<T> trunk, int count)
    {
        if (count < 1) return Array.Empty<LayerBase<T>>();
        return new LayerBase<T>[] { trunk.StemConv, trunk.StemNorm }
            .Concat(trunk.LaterStem.SelectMany(layer => new LayerBase<T>[] { layer.Conv, layer.Norm })).Concat(trunk.Stages.Take(count - 1).SelectMany(stage => stage)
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
