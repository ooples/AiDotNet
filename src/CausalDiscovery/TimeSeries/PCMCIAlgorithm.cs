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
    private readonly double _alpha = 0.05;
    private readonly double _selectionAlpha = 0.2;
    private readonly int _minLag;
    private readonly FalseDiscoveryRateMethod _correction = FalseDiscoveryRateMethod.None;
    private readonly int _maxConditioningSetSize = int.MaxValue;

    /// <inheritdoc/>
    public override string Name => "PCMCI";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.ConditionSelectionAlpha
        | MethodSpecificOptions.MinLag | MethodSpecificOptions.FalseDiscoveryRateMethod | MethodSpecificOptions.SeriesLengths;

    /// <summary>Initializes PCMCI with optional configuration.</summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05) is the level of the MCI tests,
    /// <see cref="CausalDiscoveryOptions.MinLag"/> (default 0) and <see cref="CausalDiscoveryOptions.MaxLag"/>
    /// (default 1) the shortest and longest lag, and <see cref="CausalDiscoveryOptions.FalseDiscoveryRateMethod"/>
    /// (default: none) corrects the p-values of the lagged links.
    /// <see cref="CausalDiscoveryOptions.ConditionSelectionAlpha"/> (default 0.2) is the level of the condition
    /// selection and <see cref="CausalDiscoveryOptions.MaxConditioningSetSize"/> (default: no limit) bounds it.
    /// <see cref="CausalDiscoveryOptions.SeriesLengths"/> separates several recordings.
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

        if (options?.ConditionSelectionAlpha is double selectionAlpha)
        {
            if (!(selectionAlpha >= 0 && selectionAlpha <= 1))
                throw new ArgumentOutOfRangeException(nameof(options), "ConditionSelectionAlpha must be from 0 to 1.");
            _selectionAlpha = selectionAlpha;
        }

        if (options?.MinLag is int minLag)
        {
            if (minLag < 0 || minLag > MaxLag)
                throw new ArgumentOutOfRangeException(nameof(options), $"MinLag must be from 0 to MaxLag ({MaxLag}).");
            _minLag = minLag;
        }

        _correction = options?.FalseDiscoveryRateMethod ?? FalseDiscoveryRateMethod.None;
        if (_correction is not (FalseDiscoveryRateMethod.None or FalseDiscoveryRateMethod.BenjaminiHochberg
            or FalseDiscoveryRateMethod.BenjaminiYekutieli))
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"Unknown FalseDiscoveryRateMethod: {_correction}.");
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

        // Every test uses the same samples, those with 2 MaxLag earlier rows, so that each conditioning variable exists.
        var times = RecordingsOf(data.Rows).Times(2 * MaxLag);
        int samples = times.Length;
        if (samples < 3) return ReportLagged(lagged);

        // Column lag * d + variable of the statistics is that variable, lag steps back.
        int columns = d * (2 * MaxLag + 1);
        var series = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var windows = new double[samples * columns];
        for (int t = 0; t < samples; t++)
            for (int lag = 0; lag <= 2 * MaxLag; lag++)
                Array.Copy(series, (times[t] - lag) * d, windows, t * columns + lag * d, d);
        var statistics = new GaussianStatistics(windows, samples, columns);

        var parents = new List<int>[d];
        for (int target = 0; target < d; target++) parents[target] = SelectParents(statistics, target, d);

        var tests = new List<(int Source, int Target, int Lag, double Value, double P)>();
        for (int target = 0; target < d; target++)
        {
            for (int source = 0; source < d; source++)
            {
                for (int lag = _minLag; lag <= MaxLag; lag++)
                {
                    // The two directions of a link at lag 0 are the same test.
                    if (lag == 0 && source >= target) continue;

                    int cause = lag * d + source;
                    var given = parents[target].Where(p => p != cause)
                        .Union(parents[source].Select(p => p + lag * d)).ToArray();

                    // Undefined when the conditions determine one of the two: no link can be shown.
                    double value = statistics.PartialCorrelation(cause, target, given, given.Length);
                    tests.Add(double.IsNaN(value)
                        ? (source, target, lag, 0.0, 1.0)
                        : (source, target, lag, value, GaussianStatistics.StudentPValue(value, samples, given.Length)));
                }
            }
        }

        var lagIndices = Enumerable.Range(0, tests.Count).Where(k => tests[k].Lag > 0).ToArray();
        var corrected = CorrectPValues(lagIndices.Select(k => tests[k].P).ToArray(), _correction);
        for (int k = 0; k < lagIndices.Length; k++) tests[lagIndices[k]] = tests[lagIndices[k]] with { P = corrected[k] };

        foreach (var (source, target, lag, value, p) in tests)
        {
            if (p > _alpha || value == 0) continue;
            if (lag == 0)
                lagged.SetLink(source, target, 0, value, p, EdgeEndpoint.Circle, EdgeEndpoint.Circle);
            else
                lagged.SetLink(source, target, lag, value, p);
        }

        return ReportLagged(lagged);
    }

    /// <summary>
    /// The step-up adjusted p-values of Benjamini and Hochberg, min over q >= p of q m / rank(q), or of Benjamini and
    /// Yekutieli, which multiply them by 1 + 1/2 + ... + 1/m; at most 1.
    /// </summary>
    internal static double[] CorrectPValues(double[] pValues, FalseDiscoveryRateMethod method)
    {
        if (method == FalseDiscoveryRateMethod.None) return pValues;

        int m = pValues.Length;
        double factor = m;
        if (method == FalseDiscoveryRateMethod.BenjaminiYekutieli)
            factor *= Enumerable.Range(1, m).Sum(k => 1.0 / k);

        var order = Enumerable.Range(0, m).OrderBy(k => pValues[k]).ToArray();
        var corrected = new double[m];
        double smallest = 1;
        for (int rank = m; rank >= 1; rank--)
        {
            smallest = Math.Min(smallest, pValues[order[rank - 1]] * factor / rank);
            corrected[order[rank - 1]] = smallest;
        }

        return corrected;
    }

    /// <summary>
    /// The PC₁ condition selection: the lagged columns that stay dependent on <paramref name="target"/> given the
    /// 0, 1, 2, ... strongest other candidates, strongest first. Strength is the smallest |partial correlation| so far.
    /// </summary>
    private List<int> SelectParents(GaussianStatistics statistics, int target, int d)
    {
        var parents = new List<int>();
        for (int source = 0; source < d; source++)
            for (int lag = Math.Max(1, _minLag); lag <= MaxLag; lag++)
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
                    if (GaussianStatistics.StudentPValue(value, statistics.Samples, size) > _selectionAlpha) continue;
                }

                kept.Add(parent);
            }

            parents = kept.OrderByDescending(p => strength[p]).ToList();
        }

        return parents;
    }
}
