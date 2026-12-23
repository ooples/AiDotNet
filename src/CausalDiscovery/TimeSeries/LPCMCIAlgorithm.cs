using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// LPCMCI: finds lagged links and links within one time step when some common causes may not have been measured.
/// </summary>
/// <remarks>
/// <para>
/// The result is a partial ancestral graph. X → Y: X is a cause of Y, perhaps through others. X ↔ Y: neither causes the other, so a hidden
/// variable drives both. A circle leaves that end open, and <see cref="EdgeEndpoint.Conflict"/> marks an end with contradicting evidence.
/// The method removes links and finds directions in turn, and uses the causes it already knows as conditions, which makes the tests stronger.
/// The weight of a link is the weakest partial correlation of the tests that decided on it, and the p-value the largest.
/// </para>
/// <para>
/// The result does not depend on the order of the variables. The test is linear: partial correlation with Student's t. All tests use the same
/// samples, those with 2 * MaxLag complete earlier steps. <see cref="TimeSeriesCausalBase{T}.MaxLag"/> is part of the question here: a
/// longer window can remove links within the shorter one.
/// </para>
/// <para>
/// <b>For Beginners:</b> use this when something you did not measure could affect several of your variables, such as the weather behind both ice cream
/// sales and sunburn. It then says "hidden common cause" instead of claiming that one causes the other.
/// </para>
/// <para>
/// Reference: Gerhardus and Runge (2020), NeurIPS, arXiv:2007.01884.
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
[ResearchPaper("High-recall causal discovery for autocorrelated time series with latent confounders", "https://proceedings.neurips.cc/paper_files/paper/2020/hash/94e70705efae45a1de1bcc6ca669aca3-Abstract.html", Year = 2020, Authors = "Andreas Gerhardus, Jakob Runge")]
public class LPCMCIAlgorithm<T> : TimeSeriesCausalBase<T>
{
    private readonly double _level;
    private readonly int _preliminaryPhases;
    private readonly int? _maxConditions;
    private readonly int? _maxVoteConditions;
    private readonly int[]? _seriesLengths;

    /// <inheritdoc/>
    public override string Name => "LPCMCI";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => true;

    /// <summary>Creates the method. Options it can't use throw instead of being ignored.</summary>
    public LPCMCIAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxLag = 5;
        if (options is not null)
        {
            LaggedSearchOptions.RejectUnused(options, Name,
                nameof(options.MaxConditioningSetSize), nameof(options.SeriesLengths), nameof(options.PreliminaryPhases),
                nameof(options.MaxVoteConditions));
        }

        ApplyTimeSeriesOptions(options);
        _seriesLengths = options?.SeriesLengths?.ToArray();
        _level = LaggedSearchOptions.Level(options?.SignificanceLevel, 0.01, nameof(options.SignificanceLevel));
        _preliminaryPhases = LaggedSearchOptions.Count(options?.PreliminaryPhases, nameof(options.PreliminaryPhases)) ?? 4;
        _maxConditions = LaggedSearchOptions.Count(options?.MaxConditioningSetSize, nameof(options.MaxConditioningSetSize));
        _maxVoteConditions = LaggedSearchOptions.Count(options?.MaxVoteConditions, nameof(options.MaxVoteConditions));
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        var samples = SamplesOf(data, _seriesLengths);
        return ReportLinks(data.Columns, new LpcmciSearch(new LaggedPartialCorrelation(samples), _level, MaxLag, _preliminaryPhases,
            _maxConditions, _maxVoteConditions).Run());
    }
}
