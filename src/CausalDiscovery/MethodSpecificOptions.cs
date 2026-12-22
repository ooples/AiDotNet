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
    ForbiddenEdgesAllowHiddenCauses = 1024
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

        void Check(MethodSpecificOptions option, bool isSet)
        {
            if (isSet && (honoured & option) == 0)
                throw new ArgumentException($"{method} has no {option} option. Leave it unset (null).", nameof(options));
        }
    }
}
