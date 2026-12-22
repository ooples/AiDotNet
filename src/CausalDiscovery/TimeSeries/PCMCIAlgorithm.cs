using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// PCMCI — PC algorithm for Momentary Conditional Independence in time series.
/// </summary>
/// <remarks>
/// <para>
/// PCMCI combines a condition-selection step (based on PC's skeleton discovery) with
/// momentary conditional independence (MCI) tests. It first identifies the relevant
/// lagged parents of each variable, then tests for direct causal links conditioned
/// on those parents.
/// </para>
/// <para>
/// <b>Algorithm:</b>
/// <list type="number">
/// <item>PC₁: For each variable, drop lagged candidates that are independent of it given the strongest other ones</item>
/// <item>MCI: Test X(t-τ) → Y(t) for every τ from 0 to the maximum lag, conditioned on the parents of both X(t-τ) and
/// Y(t)</item>
/// </list>
/// The tests, defaults and results are those of tigramite's <c>PCMCI.run_pcmci</c> with its <c>ParCorr</c> test. A
/// lagged link points forward in time. The direction of a link at lag 0 is not identified: it is reported with
/// circles at both ends (PCMCI+ orients such links). A link's weight is its signed MCI partial correlation.
/// </para>
/// <para>
/// <b>For Beginners:</b> PCMCI is designed for time series where you want to know which
/// variables' past values help predict other variables' current values. It's more reliable
/// than simple Granger causality because it conditions on the right set of variables.
/// </para>
/// <para>
/// Reference: Runge et al. (2019), "Detecting and Quantifying Causal Associations in
/// Large Nonlinear Time Series Datasets", Science Advances.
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
[ResearchPaper("Detecting and Quantifying Causal Associations in Large Nonlinear Time Series Datasets", "https://doi.org/10.1126/sciadv.aau4996", Year = 2019, Authors = "Jakob Runge, Peer Nowack, Marlene Kretschmer, Seth Flaxman, Dino Sejdinovic")]
public class PCMCIAlgorithm<T> : TimeSeriesCausalBase<T>
{
    /// <summary>Significance level of the condition selection (tigramite's <c>pc_alpha</c>).</summary>
    private const double SelectionAlpha = 0.2;

    private readonly double _alpha = 0.05;
    private readonly int _maxConditioningSetSize = int.MaxValue;

    /// <inheritdoc/>
    public override string Name => "PCMCI";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>Initializes PCMCI with optional configuration.</summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05) is the level of the MCI tests,
    /// <see cref="CausalDiscoveryOptions.MaxLag"/> (default 1) the longest lag, and
    /// <see cref="CausalDiscoveryOptions.MaxConditioningSetSize"/> (default: no limit) bounds the condition selection.
    /// </param>
    public PCMCIAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxLag = 1;
        ApplyTimeSeriesOptions(options);
        if (options?.SignificanceLevel is double alpha)
        {
            if (!(alpha > 0 && alpha < 1))
                throw new ArgumentOutOfRangeException(nameof(options), "SignificanceLevel must be between 0 and 1.");
            _alpha = alpha;
        }

        if (options?.MaxConditioningSetSize is int size)
        {
            if (size < 0)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxConditioningSetSize must not be negative.");
            _maxConditioningSetSize = size;
        }
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var lagged = NewLaggedGraph(d);

        // Every test uses the same samples t = 2 MaxLag .. n - 1, so that each conditioning variable exists.
        int samples = data.Rows - 2 * MaxLag;
        if (samples < 3) return ReportLagged(lagged);

        // Column lag * d + variable of the statistics is that variable, lag steps back.
        int columns = d * (2 * MaxLag + 1);
        var series = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var windows = new double[samples * columns];
        for (int t = 0; t < samples; t++)
            for (int lag = 0; lag <= 2 * MaxLag; lag++)
                Array.Copy(series, (t + 2 * MaxLag - lag) * d, windows, t * columns + lag * d, d);
        var statistics = new GaussianStatistics(windows, samples, columns);

        var parents = new List<int>[d];
        for (int target = 0; target < d; target++) parents[target] = SelectParents(statistics, target, d);

        for (int target = 0; target < d; target++)
        {
            for (int source = 0; source < d; source++)
            {
                for (int lag = 0; lag <= MaxLag; lag++)
                {
                    // The two directions of a link at lag 0 are the same test.
                    if (lag == 0 && source >= target) continue;

                    int cause = lag * d + source;
                    var given = parents[target].Where(p => p != cause)
                        .Union(parents[source].Select(p => p + lag * d)).ToArray();
                    double value = statistics.PartialCorrelation(cause, target, given, given.Length);

                    // Undefined when the conditions determine one of the two: no link can be shown.
                    if (double.IsNaN(value) || value == 0) continue;
                    double p = GaussianStatistics.StudentPValue(value, samples, given.Length);
                    if (p > _alpha) continue;

                    if (lag == 0)
                        lagged.SetLink(source, target, 0, value, p, EdgeEndpoint.Circle, EdgeEndpoint.Circle);
                    else
                        lagged.SetLink(source, target, lag, value, p);
                }
            }
        }

        return ReportLagged(lagged);
    }

    /// <summary>
    /// The PC₁ condition selection: the lagged columns that stay dependent on <paramref name="target"/> given the
    /// 0, 1, 2, ... strongest other candidates, strongest first. Strength is the smallest |partial correlation| so far.
    /// </summary>
    private List<int> SelectParents(GaussianStatistics statistics, int target, int d)
    {
        var parents = new List<int>();
        for (int source = 0; source < d; source++)
            for (int lag = 1; lag <= MaxLag; lag++)
                parents.Add(lag * d + source);

        var strength = parents.ToDictionary(p => p, _ => double.PositiveInfinity);
        for (int size = 0; size <= _maxConditioningSetSize && size < parents.Count; size++)
        {
            var kept = new List<int>();
            foreach (int parent in parents)
            {
                var given = parents.Where(p => p != parent).Take(size).ToArray();
                double value = statistics.PartialCorrelation(parent, target, given, size);

                // An undefined value is no evidence of independence.
                if (!double.IsNaN(value))
                {
                    strength[parent] = Math.Min(strength[parent], Math.Abs(value));
                    if (GaussianStatistics.StudentPValue(value, statistics.Samples, size) > SelectionAlpha) continue;
                }

                kept.Add(parent);
            }

            parents = kept.OrderByDescending(p => strength[p]).ToList();
        }

        return parents;
    }
}
