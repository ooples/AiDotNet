using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// The checked settings of one DINO model: the options where they are set, elsewhere the values of the authors' configuration
/// files (config/DINO/DINO_4scale.py, DINO_4scale_swin.py and DINO_5scale.py).
/// </summary>
/// <param name="ResNet">The ResNet the features come from, or null for <paramref name="Swin"/>.</param>
/// <param name="Swin">The Swin transformer the features come from, or null for <paramref name="ResNet"/>.</param>
internal sealed record DinoSettings(ResNetVariant? ResNet, SwinVariant? Swin, int WindowSize, double StochasticDepth, int BackboneLevels,
    int Levels, int Hidden, int Heads, int EncoderLayers, int DecoderLayers, int FeedForward, int Queries, int EncoderPoints, int DecoderPoints,
    double PositionalTemperature, double Dropout, bool SharedHeads, int DenoisingQueries, double LabelNoiseRatio, double BoxNoiseScale,
    bool AuxiliaryLosses, double EncoderLossWeight, bool? FreezeBackboneNorms, double LearningRate, double BackboneLearningRate,
    double WeightDecay, double MaxGradientNorm)
{
    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">A setting is invalid, or two do not fit together.</exception>
    public static DinoSettings Create<T>(ObjectDetectionOptions<T> options)
    {
        var o = options as DINOOptions<T> ?? new DINOOptions<T>();
        options.ValidateForSetPrediction("DINO", pads: false);
        o.Validate();
        SwinVariant? swin = options.Backbone switch
        {
            BackboneType.SwinT => SwinVariant.SwinTiny,
            BackboneType.SwinS => SwinVariant.SwinSmall,
            BackboneType.SwinB => SwinVariant.SwinBase,
            null when options.Size is ModelSize.Large or ModelSize.XLarge => SwinVariant.SwinLarge,
            _ => null,
        };
        if (swin is null && (o.BackboneWindowSize is not null || o.BackboneStochasticDepth is not null))
            throw new ArgumentException($"{nameof(o.BackboneWindowSize)} and {nameof(o.BackboneStochasticDepth)} belong to a Swin backbone.", nameof(options));
        if (swin is not null && o.FreezeBackboneNormalization == true)
            throw new ArgumentException($"{nameof(o.FreezeBackboneNormalization)} fixes batch norms, and a Swin backbone has none.", nameof(options));
        int backboneLevels = o.BackboneFeatureLevels ?? (options.Size == ModelSize.XLarge ? 4 : 3), levels = o.FeatureLevels ?? backboneLevels + 1;
        if (levels < backboneLevels)
            throw new ArgumentException($"{nameof(o.FeatureLevels)} ({levels}) cannot be below {nameof(o.BackboneFeatureLevels)} ({backboneLevels}).", nameof(options));

        return new DinoSettings(swin is null ? ResNetBackboneSelection.ResolveOptional(options.Backbone, "DINO") : null, swin,
            o.BackboneWindowSize ?? (swin is SwinVariant.SwinBase or SwinVariant.SwinLarge ? 12 : 7), swin is null ? 0.0 : o.BackboneStochasticDepth ?? 0.2,
            backboneLevels, levels, o.HiddenDimension, o.NumHeads, o.NumEncoderLayers, o.NumDecoderLayers, o.FeedForwardDimension, o.NumQueries,
            o.EncoderSamplingPoints ?? o.NumSamplingPoints, o.NumSamplingPoints, o.PositionalTemperature, o.Dropout ?? 0.0, o.SharedDecoderHeads ?? true,
            o.DenoisingQueries, o.LabelNoiseRatio, o.BoxNoiseScale, o.AuxiliaryLosses ?? true, o.EncoderLossWeight ?? 1.0,
            o.FreezeBackboneNormalization, o.LearningRate ?? 1e-4, o.BackboneLearningRate ?? 1e-5, o.WeightDecay ?? 1e-4, o.MaxGradientNorm ?? 0.1);
    }
}
