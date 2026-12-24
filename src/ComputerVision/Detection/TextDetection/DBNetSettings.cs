using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>The checked settings of one DBNet: the options where they are set, elsewhere the published values.</summary>
internal sealed record DBNetSettings
{
    public ResNetVariant ResNet { get; private init; }
    public int Channels { get; private init; }
    public double Factor { get; private init; }
    public double[] Mean { get; private init; } = Array.Empty<double>();
    public double[] Deviation { get; private init; } = Array.Empty<double>();
    public int ShortestSide { get; private init; }
    public int LongestSide { get; private init; }
    public double MapThreshold { get; private init; }
    public double UnclipRatio { get; private init; }
    public double Tolerance { get; private init; }
    public bool Polygons { get; private init; }
    public double MinimumTextWidth { get; private init; }
    public double ShrinkRatio { get; private init; }
    public double MinimumThreshold { get; private init; }
    public double MaximumThreshold { get; private init; }
    public double MinimumTextSize { get; private init; }
    public double NegativeRatio { get; private init; }
    public double ProbabilityWeight { get; private init; }
    public double ThresholdWeight { get; private init; }
    public double BinaryWeight { get; private init; }
    public double LearningRate { get; private init; }
    public double Momentum { get; private init; }
    public double WeightDecay { get; private init; }
    public int DecaySteps { get; private init; }
    public double DecayPower { get; private init; }
    public double MinimumLearningRate { get; private init; }

    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public static DBNetSettings Create<T>(TextDetectionOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        var o = options as DBNetOptions<T> ?? new DBNetOptions<T> { ConfidenceThreshold = options.ConfidenceThreshold };
        o.Validate();
        double rate = o.LearningRate ?? 0.007;
        return new DBNetSettings
        {
            ResNet = ResNetBackboneSelection.ResolveOptional(options.Backbone, "DBNet"),
            Channels = o.PyramidChannels ?? 256,
            Factor = o.BinarizationFactor ?? 50.0,
            Mean = (double[])(o.Mean ?? new[] { 123.675, 116.28, 103.53 }).Clone(),
            Deviation = (double[])(o.StandardDeviation ?? new[] { 58.395, 57.12, 57.375 }).Clone(),
            ShortestSide = o.ShortestSide ?? 736,
            LongestSide = o.LongestSide ?? 1333,
            MapThreshold = o.MapThreshold ?? 0.3,
            UnclipRatio = o.UnclipRatio ?? 1.5,
            Tolerance = o.SimplificationTolerance ?? 0.01,
            Polygons = o.ReturnPolygons ?? false,
            MinimumTextWidth = o.MinimumTextWidth ?? 5.0,
            ShrinkRatio = o.ShrinkRatio ?? 0.4,
            MinimumThreshold = o.MinimumThreshold ?? 0.3,
            MaximumThreshold = o.MaximumThreshold ?? 0.7,
            MinimumTextSize = o.MinimumTextSize ?? 8.0,
            NegativeRatio = o.NegativeRatio ?? 3.0,
            ProbabilityWeight = o.ProbabilityLossWeight ?? 5.0,
            ThresholdWeight = o.ThresholdLossWeight ?? 10.0,
            BinaryWeight = o.BinaryLossWeight ?? 1.0,
            LearningRate = rate,
            Momentum = o.Momentum ?? 0.9,
            WeightDecay = o.WeightDecay ?? 0.0001,
            DecaySteps = o.LearningRateDecaySteps ?? 100000,
            DecayPower = o.LearningRateDecayPower ?? 0.9,
            MinimumLearningRate = o.MinimumLearningRate ?? Math.Min(1e-7, rate),
        };
    }
}
