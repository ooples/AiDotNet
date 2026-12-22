using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>The checked values of <see cref="RcnnOptions"/>, with a model's published ones where the user left them unset.</summary>
internal sealed class RcnnSettings
{
    /// <summary>P2 to P5 and the subsampled P6.</summary>
    internal const int Levels = 5;

    /// <summary>torchvision 0.29's Faster and Mask R-CNN (<c>FasterRCNN.__init__</c>, <c>_default_anchorgen</c> and
    /// <c>det_utils.BoxCoder</c>'s smooth L1).</summary>
    internal static readonly RcnnSettings Torchvision = new(2000, 1000, 0.7, new double[] { 32, 64, 128, 256, 512 }, new[] { 0.5, 1.0, 2.0 }, 1.0 / 9);

    private RcnnSettings(int trainingProposals, int inferenceProposals, double nmsThreshold, double[] sizes, double[] ratios, double beta)
    {
        TrainingProposals = trainingProposals;
        InferenceProposals = inferenceProposals;
        NmsThreshold = nmsThreshold;
        AnchorSizes = sizes;
        AspectRatios = ratios;
        SmoothL1Beta = beta;
    }

    internal int TrainingProposals { get; }
    internal int InferenceProposals { get; }
    internal double NmsThreshold { get; }
    internal double[] AnchorSizes { get; }
    internal double[] AspectRatios { get; }
    internal double SmoothL1Beta { get; }

    /// <summary>Copies and checks the options over the published values.</summary>
    internal static RcnnSettings Create(RcnnOptions? options, RcnnSettings published)
    {
        if (options is null) return published;
        var settings = new RcnnSettings(options.TrainingProposals ?? published.TrainingProposals,
            options.InferenceProposals ?? published.InferenceProposals, options.ProposalNmsThreshold ?? published.NmsThreshold,
            (options.AnchorSizes ?? published.AnchorSizes).ToArray(), (options.AnchorAspectRatios ?? published.AspectRatios).ToArray(),
            options.SmoothL1Beta ?? published.SmoothL1Beta);
        if (settings.TrainingProposals < 1)
            throw new ArgumentOutOfRangeException(nameof(options), settings.TrainingProposals, "TrainingProposals must be at least 1.");
        if (settings.InferenceProposals < 1)
            throw new ArgumentOutOfRangeException(nameof(options), settings.InferenceProposals, "InferenceProposals must be at least 1.");
        if (!(settings.NmsThreshold >= 0 && settings.NmsThreshold <= 1))
            throw new ArgumentOutOfRangeException(nameof(options), settings.NmsThreshold, "ProposalNmsThreshold must be between 0 and 1.");
        if (settings.AnchorSizes.Length != Levels || !settings.AnchorSizes.All(IsPositive))
            throw new ArgumentException($"AnchorSizes needs {Levels} positive values, one per pyramid level.", nameof(options));
        if (settings.AspectRatios.Length == 0 || !settings.AspectRatios.All(IsPositive))
            throw new ArgumentException("AnchorAspectRatios needs at least one value, and only positive ones.", nameof(options));
        if (!(settings.SmoothL1Beta >= 0) || double.IsInfinity(settings.SmoothL1Beta))
            throw new ArgumentOutOfRangeException(nameof(options), settings.SmoothL1Beta, "SmoothL1Beta must be a finite number of at least 0.");
        return settings;
    }

    private static bool IsPositive(double value) => value > 0 && !double.IsInfinity(value);
}
