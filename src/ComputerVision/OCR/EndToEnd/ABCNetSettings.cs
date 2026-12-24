using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>The checked settings of one ABCNet: the options where they are set, elsewhere the published values.</summary>
internal sealed record ABCNetSettings
{
    public ResNetVariant ResNet { get; private init; }
    public string Characters { get; private init; } = string.Empty;
    public int Channels { get; private init; }
    public int Hidden { get; private init; }
    public int SampleHeight { get; private init; }
    public int SampleWidth { get; private init; }
    public int PointsPerCurve { get; private init; }
    public double[] Mean { get; private init; } = Array.Empty<double>();
    public double[] Deviation { get; private init; } = Array.Empty<double>();
    public int ShortestSide { get; private init; }
    public int LongestSide { get; private init; }
    public double NmsThreshold { get; private init; }
    public int Candidates { get; private init; }
    public double Radius { get; private init; }
    public double Alpha { get; private init; }
    public double Gamma { get; private init; }
    public double BezierWeight { get; private init; }
    public double BezierBeta { get; private init; }
    public double RecognitionWeight { get; private init; }
    public double LearningRate { get; private init; }
    public int[] Milestones { get; private init; } = Array.Empty<int>();
    public double DecayFactor { get; private init; }
    public double Momentum { get; private init; }
    public double WeightDecay { get; private init; }

    /// <summary>The class of every character outside the alphabet.</summary>
    public int Other => Characters.Length;

    /// <summary>CTC's blank, the last class.</summary>
    public int Blank => Characters.Length + 1;

    /// <summary>The characters, the class of all others and the blank.</summary>
    public int Classes => Characters.Length + 2;

    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public static ABCNetSettings Create<T>(TextDetectionOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        var o = options as ABCNetOptions<T> ?? new ABCNetOptions<T> { ConfidenceThreshold = options.ConfidenceThreshold };
        o.Validate();
        return new ABCNetSettings
        {
            ResNet = ResNetBackboneSelection.ResolveOptional(options.Backbone, "ABCNet"),
            Characters = o.Characters ?? new string(Enumerable.Range(' ', '~' - ' ' + 1).Select(c => (char)c).ToArray()),
            Channels = o.FeatureChannels ?? 256,
            Hidden = o.RecognitionHiddenSize ?? 256,
            SampleHeight = o.BezierSampleHeight ?? 8,
            SampleWidth = o.BezierSampleWidth ?? 32,
            PointsPerCurve = o.PointsPerCurve ?? 10,
            Mean = (double[])(o.Mean ?? new[] { 123.675, 116.28, 103.53 }).Clone(),
            Deviation = (double[])(o.StandardDeviation ?? new[] { 58.395, 57.12, 57.375 }).Clone(),
            ShortestSide = o.ShortestSide ?? 800,
            LongestSide = o.LongestSide ?? 1333,
            NmsThreshold = o.NmsThreshold ?? 0.6,
            Candidates = o.CandidatesPerLevel ?? 1000,
            Radius = o.CenterSamplingRadius ?? 1.5,
            Alpha = o.FocalAlpha ?? 0.25,
            Gamma = o.FocalGamma ?? 2.0,
            BezierWeight = o.BezierLossWeight ?? 1.0,
            BezierBeta = o.BezierLossBeta ?? 1.0,
            RecognitionWeight = o.RecognitionLossWeight ?? 1.0,
            LearningRate = o.LearningRate ?? 0.01,
            Milestones = (int[])(o.LearningRateMilestones ?? new[] { 70000, 120000 }).Clone(),
            DecayFactor = o.LearningRateDecayFactor ?? 0.1,
            Momentum = o.Momentum ?? 0.9,
            WeightDecay = o.WeightDecay ?? 1e-4,
        };
    }
}
