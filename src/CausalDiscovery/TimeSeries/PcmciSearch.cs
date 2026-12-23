using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>The settings of a PCMCI search.</summary>
internal sealed class PcmciSettings
{
    public double Level { get; set; } = 0.05;
    public double SelectionLevel { get; set; } = 0.2;
    public int MinLag { get; set; }
    public int MaxLag { get; set; } = 1;
    public int MaxTargetConditions { get; set; } = int.MaxValue;
    public int MaxSourceConditions { get; set; } = int.MaxValue;
    public MultipleTestingCorrectionMethod Correction { get; set; } = MultipleTestingCorrectionMethod.None;
}

/// <summary>
/// The search of PCMCI, written from Runge et al. (2019), arXiv:1702.07007: the condition selection PC1 (algorithm S1 with one
/// condition set per size) and the momentary conditional independence test (algorithm S2).
/// </summary>
internal static class PcmciSearch
{
    /// <summary>
    /// The significant links. Those at lag 0 have no direction. When the number of source conditions is limited, their test depends on
    /// which end counts as the source; both are made and the larger p-value counts.
    /// </summary>
    public static List<LaggedLink> Run(ILaggedIndependenceTest test, PcmciSettings settings)
    {
        var tests = new LaggedTests(test);
        int variables = tests.Variables;
        var candidates = tests.SelectConditions(settings.SelectionLevel, Math.Max(1, settings.MinLag), settings.MaxLag, untilStable: false);

        var links = new List<LaggedLink>();
        for (int source = settings.MinLag * variables; source < (settings.MaxLag + 1) * variables; source++)
        {
            for (int target = 0; target < variables; target++)
            {
                if (source < variables && source >= target) continue;
                var (statistic, pValue) = Momentary(source, target);
                if (source < variables && Momentary(target, source) is var other && other.PValue > pValue)
                    (statistic, pValue) = other;
                var mark = source < variables ? EdgeEndpoint.Tail : EdgeEndpoint.Arrow;
                links.Add(new LaggedLink(source % variables, target, source / variables, statistic, pValue, EdgeEndpoint.Tail, mark));
            }
        }

        var adjusted = PValueCorrection.Adjust(links.Select(link => link.PValue).ToArray(), settings.Correction);
        return links.Select((link, k) => link with { PValue = adjusted[k] }).Where(link => link.PValue <= settings.Level).ToList();

        (double Statistic, double PValue) Momentary(int source, int target) => tests.Test(source, target,
            tests.MomentaryConditions(candidates, source, target, settings.MaxTargetConditions, settings.MaxSourceConditions));
    }
}
