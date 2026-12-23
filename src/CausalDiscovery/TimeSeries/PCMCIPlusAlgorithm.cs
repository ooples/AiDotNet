using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// PCMCI+: finds lagged links and links within one time step, with directions where the data determine them.
/// </summary>
/// <remarks>
/// <para>
/// A first phase selects lagged candidates for every variable. A second one tests these and all links within a time step, given both
/// ends' candidates and subsets of the neighbours at the same time. Colliders and three rules then give directions. A link whose direction
/// the data leave open is undirected, and one that gets both directions has <see cref="EdgeEndpoint.Conflict"/> at both ends. Its
/// weight and p-value are those of the test with the largest p-value. The first phase follows version 3 of the paper (October 2026), which
/// corrects its stopping rule.
/// </para>
/// <para>
/// With the majority or the conservative rule and conflict marks, the result does not depend on the order of the variables. The test is
/// linear: partial correlation with Student's t. All tests use the same samples, those with 2 * MaxLag complete earlier steps.
/// </para>
/// <para>
/// <b>For Beginners:</b> PCMCI finds "yesterday's X affects today's Y". PCMCI+ also finds "today's X affects today's Y", which matters when effects are
/// faster than your measurements. It assumes that every common cause is among your variables; use LPCMCI if some may be missing.
/// </para>
/// <para>
/// Reference: Runge (2020), UAI, arXiv:2003.03685.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Discovering Contemporaneous and Lagged Causal Relations in Autocorrelated Nonlinear Time Series Datasets", "https://proceedings.mlr.press/v124/runge20a.html", Year = 2020, Authors = "Jakob Runge")]
public class PCMCIPlusAlgorithm<T> : TimeSeriesCausalBase<T>
{
    private readonly PcmciPlusSettings _settings;
    private readonly int[]? _seriesLengths;

    /// <inheritdoc/>
    public override string Name => "PCMCI+";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>Creates the method. Options it can't use throw instead of being ignored.</summary>
    public PCMCIPlusAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxLag = 5;
        if (options is not null)
        {
            LaggedSearchOptions.RejectUnused(options, Name,
                nameof(options.MaxConditioningSetSize), nameof(options.MinLag), nameof(options.SeriesLengths),
                nameof(options.CorrectionMethod), nameof(options.CountOnlyTestedLinks), nameof(options.ColliderRule),
                nameof(options.MarkConflictingOrientations), nameof(options.RetestLaggedLinks), nameof(options.RepeatConditionSelection),
                nameof(options.MaxTargetConditions), nameof(options.MaxSourceConditions), nameof(options.MaxLaggedSourceConditions));
        }

        ApplyTimeSeriesOptions(options);
        _seriesLengths = options?.SeriesLengths?.ToArray();
        if (options?.CountOnlyTestedLinks is not null && options.CorrectionMethod is null)
            throw new ArgumentException("CountOnlyTestedLinks needs CorrectionMethod.", nameof(options));

        int maxSource = LaggedSearchOptions.Count(options?.MaxSourceConditions, nameof(options.MaxSourceConditions)) ?? int.MaxValue;
        _settings = new PcmciPlusSettings
        {
            Level = LaggedSearchOptions.Level(options?.SignificanceLevel, 0.01, nameof(options.SignificanceLevel)),
            MinLag = LaggedSearchOptions.FirstLag(options?.MinLag, MaxLag),
            MaxLag = MaxLag,
            ColliderRule = LaggedSearchOptions.Defined(options?.ColliderRule, ColliderRule.Majority, nameof(options.ColliderRule)),
            MarkConflicts = options?.MarkConflictingOrientations ?? true,
            RetestLaggedLinks = options?.RetestLaggedLinks ?? false,
            RepeatSelection = options?.RepeatConditionSelection ?? true,
            CountOnlyTestedLinks = options?.CountOnlyTestedLinks ?? false,
            MaxConditions = LaggedSearchOptions.Count(options?.MaxConditioningSetSize, nameof(options.MaxConditioningSetSize)) ?? int.MaxValue,
            MaxTargetConditions = LaggedSearchOptions.Count(options?.MaxTargetConditions, nameof(options.MaxTargetConditions)) ?? int.MaxValue,
            MaxSourceConditions = maxSource,
            MaxLaggedSourceConditions = LaggedSearchOptions.Count(options?.MaxLaggedSourceConditions,
                nameof(options.MaxLaggedSourceConditions)) ?? maxSource,
            Correction = LaggedSearchOptions.Defined(options?.CorrectionMethod,
                Evaluation.Options.MultipleTestingCorrectionMethod.None, nameof(options.CorrectionMethod)),
        };
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        var samples = SamplesOf(data, _seriesLengths);
        return ReportLinks(data.Columns, new PcmciPlusSearch(new LaggedPartialCorrelation(samples), _settings).Run());
    }
}
