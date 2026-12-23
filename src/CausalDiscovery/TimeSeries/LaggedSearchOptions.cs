using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>Reads and checks the options of PCMCI, PCMCI+ and LPCMCI, and refuses those a method can't use.</summary>
internal static class LaggedSearchOptions
{
    /// <summary>Throws when an option of PCMCI, PCMCI+ or LPCMCI is set for another method.</summary>
    public static void RejectForOtherMethods(CausalDiscoveryOptions? options, CausalDiscoveryAlgorithmType type)
    {
        if (options is null || type is CausalDiscoveryAlgorithmType.PCMCI or CausalDiscoveryAlgorithmType.PCMCIPlus
            or CausalDiscoveryAlgorithmType.LPCMCI) return;
        Reject(Own(options), type.ToString());
    }

    /// <summary>Throws when an option is set that is not among <paramref name="used"/>, instead of ignoring it.</summary>
    public static void RejectUnused(CausalDiscoveryOptions options, string method, params string[] used)
        => Reject(Own(options).Concat(General(options)).Where(option => !used.Contains(option.Name)), method);

    public static double Level(double? value, double standard, string name)
        => value is not { } level ? standard : level > 0 && level < 1 ? level
            : throw new ArgumentOutOfRangeException(name, level, $"{name} must be between 0 and 1.");

    public static int? Count(int? value, string name)
        => value is null or >= 0 ? value : throw new ArgumentOutOfRangeException(name, value, $"{name} must not be negative.");

    public static int FirstLag(int? value, int maxLag)
        => (value ?? 0) >= 0 && (value ?? 0) <= maxLag ? value ?? 0
            : throw new ArgumentOutOfRangeException(nameof(CausalDiscoveryOptions.MinLag), value, $"MinLag must be from 0 to MaxLag ({maxLag}).");

    public static TEnum Defined<TEnum>(TEnum? value, TEnum standard, string name) where TEnum : struct, Enum
        => value is not { } chosen ? standard : Enum.IsDefined(typeof(TEnum), chosen) ? chosen
            : throw new ArgumentOutOfRangeException(name, chosen, $"Unknown {name}.");

    private static void Reject(IEnumerable<(string Name, bool IsSet)> options, string method)
    {
        foreach (var (name, isSet) in options)
            if (isSet) throw new ArgumentException($"{method} has no {name} option. Leave it unset (null).", nameof(options));
    }

    private static (string Name, bool IsSet)[] Own(CausalDiscoveryOptions options) => new[]
    {
        (nameof(options.ConditionSelectionAlpha), options.ConditionSelectionAlpha is not null),
        (nameof(options.MinLag), options.MinLag is not null),
        (nameof(options.SeriesLengths), options.SeriesLengths is not null),
        (nameof(options.CorrectionMethod), options.CorrectionMethod is not null),
        (nameof(options.CountOnlyTestedLinks), options.CountOnlyTestedLinks is not null),
        (nameof(options.ColliderRule), options.ColliderRule is not null),
        (nameof(options.MarkConflictingOrientations), options.MarkConflictingOrientations is not null),
        (nameof(options.RetestLaggedLinks), options.RetestLaggedLinks is not null),
        (nameof(options.RepeatConditionSelection), options.RepeatConditionSelection is not null),
        (nameof(options.MaxTargetConditions), options.MaxTargetConditions is not null),
        (nameof(options.MaxSourceConditions), options.MaxSourceConditions is not null),
        (nameof(options.MaxLaggedSourceConditions), options.MaxLaggedSourceConditions is not null),
        (nameof(options.PreliminaryPhases), options.PreliminaryPhases is not null),
        (nameof(options.MaxVoteConditions), options.MaxVoteConditions is not null)
    };

    private static (string Name, bool IsSet)[] General(CausalDiscoveryOptions options) => new[]
    {
        (nameof(options.ConfoundingEvidenceCutoff), options.ConfoundingEvidenceCutoff is not null),
        (nameof(options.SparsityPenalty), options.SparsityPenalty is not null),
        (nameof(options.EdgeThreshold), options.EdgeThreshold is not null),
        (nameof(options.MaxConditioningSetSize), options.MaxConditioningSetSize is not null),
        (nameof(options.MaxIterations), options.MaxIterations is not null),
        (nameof(options.AcyclicityTolerance), options.AcyclicityTolerance is not null),
        (nameof(options.MaxPenalty), options.MaxPenalty is not null),
        (nameof(options.MaxParents), options.MaxParents is not null),
        (nameof(options.LossType), options.LossType is not null),
        (nameof(options.LearningRate), options.LearningRate is not null),
        (nameof(options.TCdfAttentionLearningRateMultiplier), options.TCdfAttentionLearningRateMultiplier is not null),
        (nameof(options.HiddenUnits), options.HiddenUnits is not null),
        (nameof(options.InnerIterations), options.InnerIterations is not null),
        (nameof(options.MaxRank), options.MaxRank is not null),
        (nameof(options.CorrelationThreshold), options.CorrelationThreshold is not null),
        (nameof(options.DirectionalityAsymmetryThreshold), options.DirectionalityAsymmetryThreshold is not null),
        (nameof(options.ConcavityParameter), options.ConcavityParameter is not null),
        (nameof(options.SobolevWeight), options.SobolevWeight is not null),
        (nameof(options.MaxSegments), options.MaxSegments is not null),
        (nameof(options.InitScale), options.InitScale is not null),
        (nameof(options.MaxEpochs), options.MaxEpochs is not null),
        (nameof(options.InitialLogVariance), options.InitialLogVariance is not null),
        (nameof(options.DefaultKlWeight), options.DefaultKlWeight is not null),
        (nameof(options.MaxKlWeight), options.MaxKlWeight is not null),
        (nameof(options.UseKlWarmUp), options.UseKlWarmUp is not null)
    };
}
