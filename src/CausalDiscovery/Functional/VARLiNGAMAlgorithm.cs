using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// VAR-LiNGAM — Vector Autoregressive LiNGAM for time series causal discovery.
/// </summary>
/// <remarks>
/// <para>
/// VAR-LiNGAM combines VAR (Vector Autoregression) with LiNGAM to discover both
/// contemporaneous (same time-step) and lagged (across time-steps) causal relationships.
/// </para>
/// <para>
/// <b>Model:</b> X(t) = B₀ X(t) + B₁ X(t-1) + ... + Bₖ X(t-k) + e(t)
/// where B₀ encodes contemporaneous effects and B₁...Bₖ encode lagged effects.
/// </para>
/// <para>
/// The number of lags, up to <see cref="CausalDiscoveryOptions.MaxLag"/>, is chosen by <see cref="CausalDiscoveryOptions.LagSelection"/>. The residuals of that
/// autoregression give the causal order within a time step, and an adaptive lasso then estimates the effects of the
/// same and of earlier time steps together, as <c>VARLiNGAM</c> in the Python package lingam does. Each
/// series is centred first, which lingam leaves to its caller: a mean of 10 changed its causal order on 57 of 100
/// simulated data sets, while centring changed no order on 100 data sets with means near zero. Set
/// <see cref="CausalDiscoveryOptions.CentreSeries"/> to false for the result of lingam itself.
/// </para>
/// <para>
/// The returned graph keeps for every pair of variables the strongest effect over all lags; <see cref="LaggedGraph"/> has
/// the effects at each lag. Variables that affect each other at different lags have edges in both directions.
/// </para>
/// <para>
/// <b>For Beginners:</b> This algorithm finds causal relationships in time series data
/// that work at different time scales. It can detect both "X causes Y right now"
/// (contemporaneous) and "yesterday's X causes today's Y" (lagged) relationships.
/// </para>
/// <para>
/// Reference: Hyvarinen et al. (2010), "Estimation of a Structural Vector Autoregression
/// Model Using Non-Gaussianity", JMLR.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Estimation of a Structural Vector Autoregression Model Using Non-Gaussianity", "https://jmlr.org/papers/v11/hyvarinen10a.html", Year = 2010, Authors = "Aapo Hyvarinen, Kun Zhang, Shohei Shimizu, Patrik O. Hoyer")]
public class VARLiNGAMAlgorithm<T> : FunctionalBase<T>
{
    private readonly int _maxLag;
    private readonly double _threshold;
    private readonly LagSelectionCriterion _criterion;
    private readonly bool _prune;
    private readonly bool _centre;
    private readonly int[]? _seriesLengths;
    private LaggedCausalGraph<T>? _pendingLaggedGraph;

    /// <summary>
    /// Gets the lag-resolved graph of the most recent <c>DiscoverStructure</c> call: the direct effect of X_i(t - lag) on
    /// X_j(t) for every lag up to the chosen number. The graph <c>DiscoverStructure</c> returns is its
    /// <see cref="LaggedCausalGraph{T}.ToSummaryGraph"/>. Null before the first call and while a call runs.
    /// </summary>
    public LaggedCausalGraph<T>? LaggedGraph { get; private set; }

    /// <inheritdoc/>
    internal override LaggedCausalGraph<T>? LagsOfLastRun => LaggedGraph;

    /// <inheritdoc/>
    public override string Name => "VAR-LiNGAM";

    /// <inheritdoc/>
    public override bool SupportsTimeSeries => true;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes VAR-LiNGAM with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used here: <see cref="CausalDiscoveryOptions.MaxLag"/> (largest number of lags to try, default 1),
    /// <see cref="CausalDiscoveryOptions.LagSelection"/> (default Bic),
    /// <see cref="CausalDiscoveryOptions.PruneLaggedEffects"/> (default true),
    /// <see cref="CausalDiscoveryOptions.CentreSeries"/> (default true),
    /// <see cref="CausalDiscoveryOptions.SeriesLengths"/> and
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/>, compared with effects between standardized variables
    /// (default 0: every edge that the adaptive lasso selects is kept).
    /// </param>
    public VARLiNGAMAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        _threshold = EdgeThresholdOf(options);
        _maxLag = options?.MaxLag ?? 1;
        if (_maxLag < 1) throw new ArgumentOutOfRangeException(nameof(options), "MaxLag must be at least 1.");
        _criterion = options?.LagSelection ?? LagSelectionCriterion.Bic;
        if (!Enum.IsDefined(typeof(LagSelectionCriterion), _criterion))
            throw new ArgumentException($"There is no LagSelection {_criterion}.", nameof(options));
        _prune = options?.PruneLaggedEffects ?? true;
        _centre = options?.CentreSeries ?? true;
        _seriesLengths = options?.SeriesLengths?.ToArray();
    }

    /// <inheritdoc/>
    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.LagSelection | MethodSpecificOptions.PruneLaggedEffects | MethodSpecificOptions.CentreSeries
            | MethodSpecificOptions.SeriesLengths;

    /// <inheritdoc/>
    private protected override void ResetRunResults()
    {
        LaggedGraph = null;
        _pendingLaggedGraph = null;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        double[] values = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var (lags, raw, standardized) = LingamSolver.VarEffects(values, data.Rows, d, _maxLag,
            _criterion, _prune, _centre, new Recordings(data.Rows, _seriesLengths, _maxLag));

        var lagged = new LaggedCausalGraph<T>(d, lags);
        int width = d * (lags + 1);
        for (int target = 0; target < d; target++)
        {
            for (int column = 0; column < width; column++)
            {
                int position = (target * width) + column;
                if (raw[position] != 0 && Math.Abs(standardized[position]) >= _threshold)
                    lagged.SetLink(column % d, target, column / d, raw[position]);
            }
        }

        var (weights, source, targetMarks) = lagged.SummaryParts();
        DiscoveredEntryMarks = (source, targetMarks);
        _pendingLaggedGraph = lagged;
        return weights;
    }

    /// <inheritdoc/>
    private protected override void OnStructureDiscovered(Matrix<T> data, CausalGraph<T> graph)
    {
        graph.IsLaggedSummary = true;
        _pendingLaggedGraph?.SetFeatureNames(graph.FeatureNames);
        LaggedGraph = _pendingLaggedGraph;
        _pendingLaggedGraph = null;
    }
}
