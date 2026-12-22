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
    CentreSeries = 131072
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

        void Check(MethodSpecificOptions option, bool isSet)
        {
            if (isSet && (honoured & option) == 0)
                throw new ArgumentException($"{method} has no {option} option. Leave it unset (null).", nameof(options));
        }
    }
}
