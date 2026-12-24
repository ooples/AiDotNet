using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>The checked settings of one CRAFT: the options where they are set, elsewhere the published values.</summary>
internal sealed record CRAFTSettings
{
    public int Width { get; private init; }
    public double[] Mean { get; private init; } = Array.Empty<double>();
    public double[] Deviation { get; private init; } = Array.Empty<double>();
    public double Magnification { get; private init; }
    public int LongestSide { get; private init; }
    public double CharacterThreshold { get; private init; }
    public double LinkThreshold { get; private init; }
    public int MinimumPixels { get; private init; }
    public bool Polygons { get; private init; }
    public bool LinkRefiner { get; private init; }
    public bool WeakSupervision { get; private init; }
    public double Foreground { get; private init; }
    public double Background { get; private init; }
    public double MinimumWordConfidence { get; private init; }
    public double GaussianDeviation { get; private init; }
    public double CharacterEnlargement { get; private init; }
    public double LinkEnlargement { get; private init; }
    public double PositiveThreshold { get; private init; }
    public double NegativeRatio { get; private init; }
    public int MinimumNegatives { get; private init; }
    public double LearningRate { get; private init; }
    public int DecaySteps { get; private init; }
    public double DecayFactor { get; private init; }
    public double WeightDecay { get; private init; }

    /// <summary>Reads and checks the options.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public static CRAFTSettings Create<T>(TextDetectionOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        if (options.Backbone is { } backbone)
            throw new ArgumentException($"CRAFT is built on VGG16 with batch normalization and cannot use {backbone}; leave Backbone null.", nameof(options));
        var o = options as CRAFTOptions<T> ?? new CRAFTOptions<T> { ConfidenceThreshold = options.ConfidenceThreshold };
        o.Validate();
        bool refiner = o.UseLinkRefiner ?? false;
        return new CRAFTSettings
        {
            Width = o.DecoderWidth ?? 512,
            Mean = (double[])(o.Mean ?? new[] { 123.675, 116.28, 103.53 }).Clone(),
            Deviation = (double[])(o.StandardDeviation ?? new[] { 58.395, 57.12, 57.375 }).Clone(),
            Magnification = o.Magnification ?? 1.5,
            LongestSide = o.LongestSide ?? 1280,
            CharacterThreshold = o.CharacterThreshold ?? 0.4,
            LinkThreshold = o.LinkThreshold ?? 0.4,
            MinimumPixels = o.MinimumPixels ?? 10,
            LinkRefiner = refiner,
            Polygons = o.ReturnPolygons ?? refiner,
            WeakSupervision = o.UseWeakSupervision ?? true,
            Foreground = o.CharacterForeground ?? 0.75,
            Background = o.CharacterBackground ?? 0.05,
            MinimumWordConfidence = o.MinimumWordConfidence ?? 0.5,
            GaussianDeviation = o.GaussianDeviation ?? 0.2,
            CharacterEnlargement = o.CharacterEnlargement ?? 0.5,
            LinkEnlargement = o.LinkEnlargement ?? 0.5,
            PositiveThreshold = o.PositiveThreshold ?? 0.1,
            NegativeRatio = o.NegativeRatio ?? 1.0,
            MinimumNegatives = o.MinimumNegatives ?? 1000,
            LearningRate = o.LearningRate ?? 1e-4,
            DecaySteps = o.LearningRateDecaySteps ?? 15000,
            DecayFactor = o.LearningRateDecayFactor ?? 0.2,
            WeightDecay = o.WeightDecay ?? 1e-5,
        };
    }
}
