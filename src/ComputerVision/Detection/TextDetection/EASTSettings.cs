using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>The checked settings of one EAST: the options where they are set, elsewhere the published values.</summary>
internal sealed record EASTSettings(bool RotatedBoxes, ResNetVariant? ResNet, bool BatchNormalization, double MaximumDistance, double[] Mean,
    double[] Deviation, double NmsThreshold, double ShrinkRatio, EASTScoreLoss ScoreLoss, double GeometryWeight, double AngleWeight,
    double LearningRate, int DecaySteps, double DecayFactor, double MinimumLearningRate)
{
    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public static EASTSettings Create<T>(TextDetectionOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        var o = options as EASTOptions<T> ?? new EASTOptions<T> { ConfidenceThreshold = options.ConfidenceThreshold };
        o.Validate();
        ResNetVariant? resNet = options.Backbone is null ? null : ResNetBackboneSelection.ResolveOptional(options.Backbone, "EAST");
        if (resNet is not null && o.BackboneBatchNormalization is not null)
            throw new ArgumentException("BackboneBatchNormalization chooses between VGG16 and VGG16-BN; a ResNet always normalizes.", nameof(options));
        double rate = o.LearningRate ?? 1e-3;
        return new EASTSettings(o.UseRotatedBoxes ?? true, resNet, o.BackboneBatchNormalization ?? true, o.MaximumDistance ?? 512.0,
            (double[])(o.Mean ?? new[] { 0.5, 0.5, 0.5 }).Clone(), (double[])(o.StandardDeviation ?? new[] { 0.5, 0.5, 0.5 }).Clone(),
            o.NmsThreshold ?? 0.2, o.ShrinkRatio ?? 0.3, o.ScoreLoss ?? EASTScoreLoss.BalancedCrossEntropy, o.GeometryLossWeight ?? 1.0,
            o.AngleLossWeight ?? 10.0, rate, o.LearningRateDecaySteps ?? 27300, o.LearningRateDecayFactor ?? 0.1,
            o.MinimumLearningRate ?? Math.Min(1e-5, rate));
    }
}
