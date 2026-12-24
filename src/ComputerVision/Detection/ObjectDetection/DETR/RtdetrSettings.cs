using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// The checked settings of one RT-DETR model: the options where they are set, elsewhere the values of the size in the authors'
/// configuration files (rtdetr_pytorch/configs/rtdetr).
/// </summary>
internal sealed record RtdetrSettings(ResNetVariant Backbone, int EncoderHidden, int EncoderFeedForward, int EncoderLayers,
    double EncoderExpansion, int EncoderBlocks, double EncoderDropout, double PositionalTemperature, int Heads,
    int DecoderHidden, int DecoderFeedForward, int DecoderLayers, int EvaluationLayer, double DecoderDropout, int Levels,
    int Queries, int SamplingPoints, bool LearnedQueries, int DenoisingQueries, double LabelNoiseRatio, double BoxNoiseScale,
    int[] TrainingSizes, bool AuxiliaryLosses, bool? FreezeBackboneNorms, double LearningRate, double BackboneLearningRate,
    double WeightDecay, double MaxGradientNorm, bool DecaysEverything, bool DecaysBackboneNorms)
{
    private static readonly int[] PublishedTrainingSizes = { 480, 512, 544, 576, 608, 640, 640, 640, 672, 704, 736, 768, 800 };

    /// <summary>Whether the authors freeze the stem and the batch norms of this backbone, which they load pretrained.</summary>
    public bool PublishedFreezesStem => Backbone >= ResNetVariant.ResNet50;

    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">The size has no published model, or two settings do not fit together.</exception>
    public static RtdetrSettings Create<T>(ObjectDetectionOptions<T> options)
    {
        var o = options as RTDETROptions<T> ?? new RTDETROptions<T>();
        options.ValidateForSetPrediction("RT-DETR", pads: options.ResizeMode == ImageResizeMode.ShortestEdge);
        o.Validate();
        var (backbone, layers) = options.Size switch
        {
            ModelSize.Nano => (ResNetVariant.ResNet18, 3),
            ModelSize.Small => (ResNetVariant.ResNet34, 4),
            ModelSize.Medium => (ResNetVariant.ResNet50, 6),
            ModelSize.Large => (ResNetVariant.ResNet101, 6),
            _ => throw new ArgumentException($"RT-DETR was published with ResNets as Nano (18), Small (34), Medium (50) and Large (101), not as {options.Size}.", nameof(options)),
        };
        bool shallow = options.Size is ModelSize.Nano or ModelSize.Small, large = options.Size == ModelSize.Large;
        int hidden = o.EncoderHiddenDimension ?? (large ? 384 : 256), decoderLayers = o.DecoderLayers ?? layers;
        if (hidden % o.NumHeads != 0)
            throw new ArgumentException($"The encoder's width ({hidden}) must be divisible by NumHeads ({o.NumHeads}).", nameof(options));
        double expansion = o.EncoderExpansion ?? (shallow ? 0.5 : 1.0);
        if ((int)(hidden * expansion) < 1)
            throw new ArgumentException($"EncoderExpansion {expansion} leaves no channels of the encoder's {hidden}.", nameof(options));
        int evaluation = o.EvaluationDecoderLayer ?? decoderLayers - 1;
        if (evaluation >= decoderLayers)
            throw new ArgumentException($"EvaluationDecoderLayer {evaluation} is counted from 0 and the decoder has {decoderLayers} layers.", nameof(options));

        return new RtdetrSettings(ResNetBackboneSelection.ResolveOptional(options.Backbone, "RT-DETR", backbone),
            hidden, o.EncoderFeedForwardDimension ?? (large ? 2048 : 1024), o.EncoderLayers ?? 1, expansion,
            // Math.Round rounds halves to even, as Python's round does.
            (int)Math.Round(3 * (o.EncoderDepthMultiplier ?? 1.0)), o.EncoderDropout ?? 0.0, o.PositionalTemperature, o.NumHeads,
            o.DecoderHiddenDimension, o.DecoderFeedForwardDimension, decoderLayers, evaluation, o.DecoderDropout ?? 0.0,
            o.FeatureLevels ?? 3, o.NumQueries, o.NumSamplingPoints, o.LearnedInitialQueries ?? false, o.DenoisingQueries,
            o.LabelNoiseRatio, o.BoxNoiseScale, (int[])(o.TrainingSizes ?? PublishedTrainingSizes).Clone(), o.AuxiliaryLosses ?? true,
            o.FreezeBackboneNormalization, o.LearningRate ?? 1e-4, o.BackboneLearningRate ?? (large ? 1e-6 : 1e-5),
            // rtdetr_r101vd_6x_coco.yml replaces the list that exempts biases and norms from the decay by one that does not.
            o.WeightDecay ?? 1e-4, o.MaxGradientNorm ?? 0.1, DecaysEverything: large,
            DecaysBackboneNorms: !shallow);
    }
}
