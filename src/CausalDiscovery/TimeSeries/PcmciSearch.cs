using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>The settings of a PCMCI search.</summary>
internal sealed class PcmciSettings
{
    public double Level { get; set; } = 0.05;
    /// <summary>The level of the condition selection; null for the best of <see cref="PcmciSearch.Levels"/>.</summary>
    public double? SelectionLevel { get; set; }

    /// <summary>The number of samples, for Akaike's criterion.</summary>
    public int Samples { get; set; }

    public bool RepeatSelection { get; set; }
    public int MaxConditions { get; set; } = int.MaxValue;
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
/// <remarks>
/// Algorithm S1 stops when there are too few candidates left for the next size, also right after a round that removed some. The 2026
/// correction of Runge (2020) repeats the last round then, but names only PCMCI+. The published pseudocode is therefore the default
/// here, and <see cref="PcmciSettings.RepeatSelection"/> turns the repetition on.
/// </remarks>
internal static class PcmciSearch
{
    /// <summary>The levels Runge et al. (2019) choose from with partial correlation (equation S6).</summary>
    public static readonly double[] Levels = { 0.1, 0.2, 0.3, 0.4 };

    /// <summary>
    /// The significant links. Those at lag 0 have no direction. When the number of source conditions is limited, their test depends on
    /// which end counts as the source; both are made and the larger p-value counts.
    /// </summary>
    public static List<LaggedLink> Run(ILaggedIndependenceTest test, PcmciSettings settings)
    {
        var tests = new LaggedTests(test);
        int variables = tests.Variables;
        var candidates = Select(tests, settings);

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

    private static int[][] Select(LaggedTests tests, PcmciSettings settings)
    {
        int[][] At(double level) => tests.SelectConditions(level, Math.Max(1, settings.MinLag), settings.MaxLag, settings.RepeatSelection,
            settings.MaxConditions);
        if (settings.SelectionLevel is { } chosen) return At(chosen);

        var options = Array.ConvertAll(Levels, At);
        return Enumerable.Range(0, tests.Variables)
            .Select(target => options.Select(option => option[target]).OrderBy(parents => Criterion(tests, target, parents, settings.Samples))
                .First()).ToArray();
    }

    /// <summary>
    /// Akaike's criterion n log(RSS) + 2 |P| up to a constant. The share of the variance that is left is the product of 1 - r^2 over the
    /// parents, with r the partial correlation given the parents before.
    /// </summary>
    private static double Criterion(LaggedTests tests, int target, int[] parents, int samples)
    {
        double value = 2.0 * parents.Length;
        for (int k = 0; k < parents.Length; k++)
        {
            double r = tests.Test(parents[k], target, parents.Take(k).ToArray()).Statistic;
            value += samples * Math.Log(Math.Max(1 - (r * r), double.Epsilon));
        }

        return value;
    }
}
