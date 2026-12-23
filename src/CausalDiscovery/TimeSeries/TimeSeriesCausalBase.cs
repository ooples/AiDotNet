using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// Base class for time series causal discovery algorithms (Granger, PCMCI, DYNOTEARS, etc.).
/// </summary>
/// <remarks>
/// <para>
/// Time series causal discovery extends standard methods by considering temporal relationships.
/// Variable X is said to Granger-cause Y if past values of X help predict Y beyond what
/// Y's own past values can predict.
/// </para>
/// <para>
/// <b>For Beginners:</b> In time series, the order of events matters. These algorithms figure
/// out which variables help predict other variables' future values. For example, does yesterday's
/// stock price of company A help predict today's stock price of company B?
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class TimeSeriesCausalBase<T> : CausalDiscoveryBase<T>
{
    /// <inheritdoc/>
    public override CausalDiscoveryCategory Category => CausalDiscoveryCategory.TimeSeries;

    /// <inheritdoc/>
    public override bool SupportsTimeSeries => true;

    /// <summary>
    /// Maximum lag order for temporal relationships.
    /// </summary>
    protected int MaxLag { get; set; } = 3;

    private LaggedCausalGraph<T>? _pendingLaggedGraph;
    private int[]? _seriesLengths;

    /// <summary>
    /// Gets the lag-resolved graph of the most recent <c>DiscoverStructure</c> call: every link
    /// X_i(t - τ) → X_j(t) with its marks, weight and p-value. The graph <c>DiscoverStructure</c> returns is
    /// its <see cref="LaggedCausalGraph{T}.ToSummaryGraph"/>. Null before the first call and while a call runs.
    /// </summary>
    public LaggedCausalGraph<T>? LaggedGraph { get; private set; }

    /// <inheritdoc/>
    private protected override void ResetRunResults()
    {
        LaggedGraph = null;
        _pendingLaggedGraph = null;
    }

    /// <inheritdoc/>
    private protected override void OnStructureDiscovered(Matrix<T> data, CausalGraph<T> graph)
    {
        var lagged = _pendingLaggedGraph;
        _pendingLaggedGraph = null;
        if (lagged is null) return;
        lagged.SetFeatureNames(graph.FeatureNames);
        graph.IsLaggedSummary = true;
        LaggedGraph = lagged;
    }

    /// <inheritdoc/>
    internal override LaggedCausalGraph<T>? LagsOfLastRun => LaggedGraph;

    /// <summary>The rows of each recording; null for one recording.</summary>
    private protected int[]? RecordingLengths => _seriesLengths;

    /// <summary>
    /// The rows of a table, given row by row, that have at least <paramref name="history"/> earlier rows in their own recording.
    /// </summary>
    private protected int[] TimesOf(double[] values, int rows, int variables, int history)
        => new LaggedSamples(values, rows, variables, history, _seriesLengths).Times.ToArray();

    /// <summary>A table, given row by row, without the mean that each column has in each recording.</summary>
    private protected double[] WithoutMeans(double[] values, int rows, int variables)
        => new RecordingTransforms(rows, _seriesLengths).RemoveMeans(values, variables);

    /// <summary>An empty lagged graph over <paramref name="variableCount"/> variables and lags 0..MaxLag.</summary>
    private protected LaggedCausalGraph<T> NewLaggedGraph(int variableCount) => new(variableCount, MaxLag);

    /// <summary>
    /// Reports <paramref name="lagged"/> as this run's <see cref="LaggedGraph"/> and returns its summary
    /// adjacency (with the summary marks set), which <c>DiscoverStructureCore</c> returns.
    /// </summary>
    private protected Matrix<T> ReportLagged(LaggedCausalGraph<T> lagged)
    {
        _pendingLaggedGraph = lagged;
        var (weights, source, target) = lagged.SummaryParts();
        DiscoveredEntryMarks = (source, target);
        return weights;
    }

    /// <summary>
    /// The lagged graph of a method of the NOTEARS family: <paramref name="weights"/> gives the weights [source, target] by
    /// lag, and those below <paramref name="threshold"/> are left out.
    /// </summary>
    private protected LaggedCausalGraph<T> GraphOf(int variables, Func<int, double[]> weights, double threshold)
    {
        var graph = NewLaggedGraph(variables);
        for (int lag = 0; lag <= MaxLag; lag++)
        {
            var kept = weights(lag).Select(weight => Math.Abs(weight) >= threshold ? weight : 0).ToArray();
            if (lag == 0)
            {
                // The search ends with h at a tolerance, not at zero, so weak links can still close a cycle.
                var links = new Tensor<T>(ConversionsHelper.FromDoubles<T>(kept), new[] { variables, variables }).ToMatrix();
                kept = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(ProjectToAcyclic(links)));
            }

            for (int k = 0; k < kept.Length; k++)
                if (kept[k] != 0) graph.SetLink(k / variables, k % variables, lag, kept[k]);
        }

        return graph;
    }

    /// <summary>Returns <paramref name="value"/>, or throws when it is not finite or negative.</summary>
    private protected static double AtLeastZero(double value, string name)
        => value >= 0 && !double.IsInfinity(value)
            ? value
            : throw new ArgumentException($"{name} must be finite and not negative; got {value}.", name);

    /// <summary>
    /// Applies time-series-specific options.
    /// </summary>
    protected void ApplyTimeSeriesOptions(Models.Options.CausalDiscoveryOptions? options)
    {
        RejectForeignOptions(options);
        if (options == null) return;
        _seriesLengths = options.SeriesLengths?.ToArray();
        if (options.MaxLag.HasValue)
        {
            if (options.MaxLag.Value <= 0)
                throw new ArgumentOutOfRangeException(nameof(options), "MaxLag must be > 0.");
            MaxLag = options.MaxLag.Value;
        }
    }

    /// <summary>The significance level of <paramref name="options"/>, which must lie strictly between 0 and 1.</summary>
    private protected static double LevelOf(Models.Options.CausalDiscoveryOptions? options, double fallback)
        => (options?.SignificanceLevel ?? fallback) is var level && level > 0 && level < 1
            ? level
            : throw new ArgumentOutOfRangeException(nameof(options), "SignificanceLevel must be between 0 and 1.");

    /// <summary>The correction for the number of tests; none when unset.</summary>
    private protected static Evaluation.Options.MultipleTestingCorrectionMethod CorrectionOf(Models.Options.CausalDiscoveryOptions? options)
    {
        var correction = options?.CorrectionMethod ?? Evaluation.Options.MultipleTestingCorrectionMethod.None;
        return Enum.IsDefined(typeof(Evaluation.Options.MultipleTestingCorrectionMethod), correction)
            ? correction
            : throw new ArgumentOutOfRangeException(nameof(options), $"Unknown CorrectionMethod: {correction}.");
    }

    /// <summary>
    /// Creates lagged data matrix from time series: for each time step t,
    /// includes values at lags t-1, t-2, ..., t-maxLag.
    /// </summary>
    protected (Matrix<T> LaggedX, Vector<T> Target) CreateLaggedData(
        Matrix<T> data, int targetCol, int maxLag)
    {
        int n = data.Rows;
        int d = data.Columns;

        if (targetCol < 0 || targetCol >= d)
            throw new ArgumentOutOfRangeException(nameof(targetCol), $"targetCol must be in [0, {d - 1}].");
        if (maxLag <= 0 || maxLag >= n)
            throw new ArgumentOutOfRangeException(nameof(maxLag), $"maxLag must be in [1, {n - 1}].");

        // laggedX[t, lag * d + col] = data[t + maxLag - lag - 1, col]; target[t] = data[t + maxLag, targetCol]
        int effectiveN = n - maxLag;
        var x = Tensor<T>.FromMatrix(data);
        var lagBlocks = new Tensor<T>[maxLag];
        for (int lag = 0; lag < maxLag; lag++)
            lagBlocks[lag] = Engine.TensorSlice(x, new[] { maxLag - lag - 1, 0 }, new[] { effectiveN, d });
        var laggedX = Engine.TensorConcatenate(lagBlocks, 1).ToMatrix();
        var target = Engine.TensorSlice(x, new[] { maxLag, targetCol }, new[] { effectiveN, 1 })
            .Reshape(new[] { effectiveN }).ToVector();

        return (laggedX, target);
    }

    /// <summary>
    /// The [effectiveN] series x[offset + t - lag, variable] for t = 0..effectiveN-1, with rows outside
    /// the data read as zero.
    /// </summary>
    private protected Tensor<T> LaggedSeries(Tensor<T> x, int variable, int lag, int offset, int effectiveN)
    {
        int n = x.Shape[0];
        int start = offset - lag;
        int first = Math.Max(0, start);
        int last = Math.Min(n, start + effectiveN);
        var column = Engine.TensorSliceAxis(x, 1, variable);
        if (first == start && last == start + effectiveN)
            return Engine.TensorSlice(column, new[] { start }, new[] { effectiveN });

        var parts = new List<Tensor<T>>();
        if (first > start) parts.Add(new Tensor<T>(new[] { Math.Min(first - start, effectiveN) }));
        if (last > first) parts.Add(Engine.TensorSlice(column, new[] { first }, new[] { last - first }));
        int tail = effectiveN - parts.Sum(p => p.Length);
        if (tail > 0) parts.Add(new Tensor<T>(new[] { tail }));
        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 0);
    }

    /// <summary>
    /// Residuals y - Z beta of the least-squares fit (Z'Z + ridge I) beta = Z'y over Z [n x p] and y [n];
    /// with <paramref name="center"/> both are centered first, which is the residual of a fit with an
    /// intercept. Z'Z is mirrored from its upper triangle so it is exactly symmetric. With the Cholesky
    /// solver, a factorization that fails (a non-positive pivot from collinear columns whose rounding
    /// error exceeds the ridge) falls back to partial-pivoting LU, and a system LU also reports singular
    /// gets beta = 0 (the residual is the response), so callers see residuals instead of an exception.
    /// </summary>
    private protected Tensor<T> OlsResidualSeries(Tensor<T> z, Tensor<T> y, bool center, double ridge,
        MatrixDecompositionType solver)
    {
        int n = z.Shape[0];
        int p = z.Shape[1];
        var design = center ? CenterColumns(z) : z;
        var response = (center ? Engine.TensorSubtractScalar(y, Engine.TensorMean(y)) : y).Reshape(new[] { n, 1 });
        var designT = Engine.TensorTranspose(design);
        var gram = CausalTensorHelpers.Symmetrize(Engine.TensorMatMul(designT, design));
        gram = Engine.TensorAdd(gram, Engine.TensorMultiplyScalar(Engine.TensorEye<T>(p), NumOps.FromDouble(ridge)));
        var ztyColumn = Engine.TensorMatMul(designT, response);

        Tensor<T> beta;
        if (solver == MatrixDecompositionType.Cholesky)
        {
            var (factor, info) = LinalgDispatch<T>.CholeskyEx(gram);
            if (Engine.TensorCountNonzero(info) == 0)
            {
                beta = LinalgDispatch<T>.CholeskySolve(ztyColumn, factor);
            }
            else
            {
                var (solution, luInfo) = LinalgDispatch<T>.SolveEx(gram, ztyColumn);
                beta = Engine.TensorCountNonzero(luInfo) == 0 ? solution : new Tensor<T>(new[] { p, 1 });
            }
        }
        else
        {
            var zty = ztyColumn.Reshape(new[] { p }).ToVector();
            beta = MatrixSolutionHelper.SolveLinearSystem<T>(gram.ToMatrix(), zty, solver).AsTensor();
        }

        return Engine.TensorSubtract(response, Engine.TensorMatMul(design, beta.Reshape(new[] { p, 1 })))
            .Reshape(new[] { n });
    }

    /// <summary>
    /// Pearson correlation of two series (0 unless both centered sums of squares are above 1e-10).
    /// </summary>
    private protected double SeriesCorrelation(Tensor<T> x, Tensor<T> y)
        => NumOps.ToDouble(CausalTensorHelpers.PearsonCorrelation(x, y));
}
