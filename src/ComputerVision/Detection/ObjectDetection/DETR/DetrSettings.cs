using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>The checked settings of one DETR model: the options where they are set, the authors' values elsewhere.</summary>
internal sealed record DetrSettings(ResNetVariant Backbone, int HiddenDimension, int AttentionHeads, int EncoderLayers,
    int DecoderLayers, int FeedForwardDimension, int Queries, double Dropout, bool PreNorm, bool LearnedPositionEmbedding,
    bool AuxiliaryLosses, double BackboneLearningRate, double MaxGradientNorm)
{
    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">The size has no published model and the options do not define one.</exception>
    public static DetrSettings Create<T>(ObjectDetectionOptions<T> options)
    {
        var detr = options.Detr ?? new DetrOptions();
        detr.Validate();
        if (options.Size is not (ModelSize.Medium or ModelSize.Large))
        {
            var missing = new (string Name, int? Value)[]
            {
                (nameof(DetrOptions.HiddenDimension), detr.HiddenDimension),
                (nameof(DetrOptions.AttentionHeads), detr.AttentionHeads),
                (nameof(DetrOptions.EncoderLayers), detr.EncoderLayers),
                (nameof(DetrOptions.DecoderLayers), detr.DecoderLayers),
                (nameof(DetrOptions.FeedForwardDimension), detr.FeedForwardDimension),
                (nameof(DetrOptions.Queries), detr.Queries),
            }.Where(setting => setting.Value is null).Select(setting => setting.Name).ToArray();
            if (missing.Length > 0)
                throw new ArgumentException($"DETR was published as Medium (ResNet-50) and Large (ResNet-101) only. For size {options.Size}, " +
                    $"also set in ObjectDetectionOptions.Detr: {string.Join(", ", missing)}.", nameof(options));
        }

        return new DetrSettings(
            ResNetBackboneSelection.ResolveOptional(options.Backbone, "DETR",
                options.Size == ModelSize.Large ? ResNetVariant.ResNet101 : ResNetVariant.ResNet50),
            detr.HiddenDimension ?? 256, detr.AttentionHeads ?? 8, detr.EncoderLayers ?? 6, detr.DecoderLayers ?? 6,
            detr.FeedForwardDimension ?? 2048, detr.Queries ?? 100, detr.Dropout ?? 0.1, detr.PreNorm ?? false,
            detr.LearnedPositionEmbedding ?? false, detr.AuxiliaryLosses ?? true, detr.BackboneLearningRate ?? 1e-5,
            detr.MaxGradientNorm ?? 0.1);
    }
}
