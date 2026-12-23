using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// The <see cref="CausalDiscoveryOptions"/> that only some methods have. A method that does not have one of them
/// refuses options in which it is set, instead of ignoring it.
/// </summary>
[Flags]
internal enum MethodSpecificOptions
{
    None = 0,
    ConditionSelectionAlpha = 1,
    MinLag = 2,
    FalseDiscoveryRateMethod = 4,
    MaxPathLength = 8,
    WeightDecay = 16,
    ColliderPriority = 32,
    RequiredEdges = 64,
    ForbiddenEdges = 128,
    IndependenceTest = 256,
    OrderIndependentOrientation = 512,
    ForbiddenEdgesAllowHiddenCauses = 1024,
    /// <summary><see cref="CausalDiscoveryOptions.LingamMeasure"/>.</summary>
    LingamMeasure = 2048,
    /// <summary><see cref="CausalDiscoveryOptions.RequiredPaths"/>.</summary>
    RequiredPaths = 4096,
    /// <summary><see cref="CausalDiscoveryOptions.ForbiddenPaths"/>.</summary>
    ForbiddenPaths = 8192,
    /// <summary><see cref="CausalDiscoveryOptions.ApplyPathsSoftly"/>.</summary>
    ApplyPathsSoftly = 16384,
    /// <summary><see cref="CausalDiscoveryOptions.LagSelection"/>.</summary>
    LagSelection = 32768,
    /// <summary><see cref="CausalDiscoveryOptions.PruneLaggedEffects"/>.</summary>
    PruneLaggedEffects = 65536,
    /// <summary><see cref="CausalDiscoveryOptions.CentreSeries"/>.</summary>
    CentreSeries = 131072,
    /// <summary><see cref="CausalDiscoveryOptions.MaxExplanatoryVariables"/>.</summary>
    MaxExplanatoryVariables = 262144,
    /// <summary><see cref="CausalDiscoveryOptions.CorrelationLevel"/>.</summary>
    CorrelationLevel = 524288,
    /// <summary><see cref="CausalDiscoveryOptions.NonGaussianityLevel"/>.</summary>
    NonGaussianityLevel = 1048576,
    /// <summary><see cref="CausalDiscoveryOptions.ResidualIndependence"/>.</summary>
    ResidualIndependence = 2097152,
    /// <summary><see cref="CausalDiscoveryOptions.FCorrelationLimit"/>.</summary>
    FCorrelationLimit = 4194304,
    /// <summary><see cref="CausalDiscoveryOptions.KernelWidth"/>.</summary>
    KernelWidth = 8388608,
    /// <summary><see cref="CausalDiscoveryOptions.MaximizeResidualIndependence"/>.</summary>
    MaximizeResidualIndependence = 16777216,
    /// <summary><see cref="CausalDiscoveryOptions.SeriesLengths"/>.</summary>
    SeriesLengths = 33554432,
    /// <summary><see cref="CausalDiscoveryOptions.LaggedSparsityPenalty"/>.</summary>
    LaggedSparsityPenalty = 67108864,

    /// <summary><see cref="CausalDiscoveryOptions.RisingConceptStart"/>.</summary>
    RisingConceptStart = 134217728,

    /// <summary><see cref="CausalDiscoveryOptions.ConditionOnOtherSeries"/>.</summary>
    ConditionOnOtherSeries = 268435456,

    /// <summary><see cref="CausalDiscoveryOptions.EmbeddingDimension"/>.</summary>
    EmbeddingDimension = 536870912,

    /// <summary><see cref="CausalDiscoveryOptions.CrossMapSamples"/>.</summary>
    CrossMapSamples = 1073741824
}

internal static class MethodSpecificOptionsExtensions
{
    /// <summary>Throws when an option is set that is not among <paramref name="honoured"/>.</summary>
    public static void RejectOthers(this MethodSpecificOptions honoured, CausalDiscoveryOptions? options, string method)
    {
        if (options is null) return;
        Check(MethodSpecificOptions.ConditionSelectionAlpha, options.ConditionSelectionAlpha.HasValue);
        Check(MethodSpecificOptions.MinLag, options.MinLag.HasValue);
        Check(MethodSpecificOptions.FalseDiscoveryRateMethod, options.FalseDiscoveryRateMethod.HasValue);
        Check(MethodSpecificOptions.MaxPathLength, options.MaxPathLength.HasValue);
        Check(MethodSpecificOptions.WeightDecay, options.WeightDecay.HasValue);
        Check(MethodSpecificOptions.ColliderPriority, options.ColliderPriority.HasValue);
        Check(MethodSpecificOptions.RequiredEdges, options.RequiredEdges is not null);
        Check(MethodSpecificOptions.ForbiddenEdges, options.ForbiddenEdges is not null);
        Check(MethodSpecificOptions.IndependenceTest, options.IndependenceTest.HasValue);
        Check(MethodSpecificOptions.OrderIndependentOrientation, options.OrderIndependentOrientation.HasValue);
        Check(MethodSpecificOptions.ForbiddenEdgesAllowHiddenCauses, options.ForbiddenEdgesAllowHiddenCauses.HasValue);
        Check(MethodSpecificOptions.LingamMeasure, options.LingamMeasure.HasValue);
        Check(MethodSpecificOptions.RequiredPaths, options.RequiredPaths is not null);
        Check(MethodSpecificOptions.ForbiddenPaths, options.ForbiddenPaths is not null);
        Check(MethodSpecificOptions.ApplyPathsSoftly, options.ApplyPathsSoftly.HasValue);
        Check(MethodSpecificOptions.LagSelection, options.LagSelection.HasValue);
        Check(MethodSpecificOptions.PruneLaggedEffects, options.PruneLaggedEffects.HasValue);
        Check(MethodSpecificOptions.CentreSeries, options.CentreSeries.HasValue);
        Check(MethodSpecificOptions.MaxExplanatoryVariables, options.MaxExplanatoryVariables.HasValue);
        Check(MethodSpecificOptions.CorrelationLevel, options.CorrelationLevel.HasValue);
        Check(MethodSpecificOptions.NonGaussianityLevel, options.NonGaussianityLevel.HasValue);
        Check(MethodSpecificOptions.ResidualIndependence, options.ResidualIndependence.HasValue);
        Check(MethodSpecificOptions.FCorrelationLimit, options.FCorrelationLimit.HasValue);
        Check(MethodSpecificOptions.KernelWidth, options.KernelWidth.HasValue);
        Check(MethodSpecificOptions.MaximizeResidualIndependence, options.MaximizeResidualIndependence.HasValue);
        Check(MethodSpecificOptions.SeriesLengths, options.SeriesLengths is not null);
        Check(MethodSpecificOptions.LaggedSparsityPenalty, options.LaggedSparsityPenalty.HasValue);
        Check(MethodSpecificOptions.RisingConceptStart, options.RisingConceptStart.HasValue);
        Check(MethodSpecificOptions.ConditionOnOtherSeries, options.ConditionOnOtherSeries.HasValue);
        Check(MethodSpecificOptions.EmbeddingDimension, options.EmbeddingDimension.HasValue);
        Check(MethodSpecificOptions.CrossMapSamples, options.CrossMapSamples.HasValue);

        void Check(MethodSpecificOptions option, bool isSet)
        {
            if (isSet && (honoured & option) == 0)
                throw new ArgumentException($"{method} has no {option} option. Leave it unset (null).", nameof(options));
        }
    }
}
