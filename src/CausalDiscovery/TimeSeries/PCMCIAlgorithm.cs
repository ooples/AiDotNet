using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// PCMCI: finds which variables affect which others later on, also when the series are strongly autocorrelated.
/// </summary>
/// <remarks>
/// <para>
/// First it selects for every variable the past values it may depend on. Then it tests each link X_i(t - lag) → X_j(t) given the selected
/// conditions of both ends (the momentary conditional independence test). Links within one time step have no direction. The test is
/// linear: partial correlation with Student's t. All tests use the same samples, those with 2 * MaxLag complete earlier steps.
/// </para>
/// <para>
/// <b>For Beginners:</b> two series can look related only because each follows its own past, or both follow a third. PCMCI takes that into account
/// before it reports a link. It assumes that every common cause is among your variables; use LPCMCI if some may be missing.
/// </para>
/// <para>
/// Reference: Runge, Nowack, Kretschmer, Flaxman and Sejdinovic (2019), Science Advances 5(11), arXiv:1702.07007.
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
[ResearchPaper("Detecting and quantifying causal associations in large nonlinear time series datasets", "https://doi.org/10.1126/sciadv.aau4996", Year = 2019, Authors = "Jakob Runge, Peer Nowack, Marlene Kretschmer, Seth Flaxman, Dino Sejdinovic")]
public class PCMCIAlgorithm<T> : TimeSeriesCausalBase<T>
{
    private readonly PcmciSettings _settings;
    private readonly int[]? _seriesLengths;

    /// <inheritdoc/>
    public override string Name => "PCMCI";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>Creates the method. Options it can't use throw instead of being ignored.</summary>
    public PCMCIAlgorithm(CausalDiscoveryOptions? options = null)
    {
        if (options is not null)
        {
            LaggedSearchOptions.RejectUnused(options, Name,
                nameof(options.MaxConditioningSetSize), nameof(options.ConditionSelectionAlpha), nameof(options.MinLag), nameof(options.SeriesLengths),
                nameof(options.CorrectionMethod), nameof(options.RepeatConditionSelection), nameof(options.MaxTargetConditions),
                nameof(options.MaxSourceConditions));
        }

        ApplyTimeSeriesOptions(options);
        _seriesLengths = options?.SeriesLengths?.ToArray();
        _settings = new PcmciSettings
        {
            Level = LaggedSearchOptions.Level(options?.SignificanceLevel, 0.05, nameof(options.SignificanceLevel)),
            SelectionLevel = options?.ConditionSelectionAlpha is { } level
                ? LaggedSearchOptions.Level(level, level, nameof(options.ConditionSelectionAlpha)) : null,
            RepeatSelection = options?.RepeatConditionSelection ?? false,
            MinLag = LaggedSearchOptions.FirstLag(options?.MinLag, MaxLag),
            MaxLag = MaxLag,
            MaxConditions = LaggedSearchOptions.Count(options?.MaxConditioningSetSize, nameof(options.MaxConditioningSetSize)) ?? int.MaxValue,
            MaxTargetConditions = LaggedSearchOptions.Count(options?.MaxTargetConditions, nameof(options.MaxTargetConditions)) ?? int.MaxValue,
            MaxSourceConditions = LaggedSearchOptions.Count(options?.MaxSourceConditions, nameof(options.MaxSourceConditions)) ?? int.MaxValue,
            Correction = LaggedSearchOptions.Defined(options?.CorrectionMethod,
                Evaluation.Options.MultipleTestingCorrectionMethod.None, nameof(options.CorrectionMethod)),
        };
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        var samples = SamplesOf(data, _seriesLengths);
        _settings.Samples = samples.Count;
        return ReportLinks(data.Columns, PcmciSearch.Run(new LaggedPartialCorrelation(samples), _settings));
    }
}
