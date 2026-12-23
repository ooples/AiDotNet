using AiDotNet.Distributions;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Abstract base class for causal discovery algorithms with shared statistical utilities.
/// </summary>
/// <remarks>
/// <para>
/// Provides common functionality needed by most causal discovery algorithms:
/// conditional independence testing, BIC scoring, partial correlation computation,
/// covariance estimation, and OLS regression.
/// </para>
/// <para>
/// <b>For Beginners:</b> This base class contains the "toolbox" of statistical tests
/// and helper methods that all causal discovery algorithms share. Each specific algorithm
/// (like NOTEARS or PC) extends this class and adds its own unique logic.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class CausalDiscoveryBase<T> : ICausalDiscoveryAlgorithm<T>
{
    /// <summary>
    /// Numeric operations helper for generic math on type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the global execution engine for accelerated vector/matrix operations.
    /// Subclasses should prefer using specific helper methods (e.g., DotProduct) when available.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <inheritdoc/>
    public abstract string Name { get; }

    /// <inheritdoc/>
    public abstract CausalDiscoveryCategory Category { get; }

    /// <inheritdoc/>
    public virtual bool SupportsLatentConfounders => false;

    /// <inheritdoc/>
    public virtual bool SupportsTimeSeries => false;

    /// <inheritdoc/>
    public virtual bool SupportsNonlinear => false;

    /// <inheritdoc/>
    public virtual bool SupportsMixedData => false;

    private readonly List<string> _notices = new();

    /// <summary>What the user should know about the result of the last run.</summary>
    internal IReadOnlyList<string> Notices => _notices;

    /// <summary>The links by lag that the last run found, for methods with lags.</summary>
    internal virtual LaggedCausalGraph<T>? LagsOfLastRun => null;

    /// <summary>Adds a sentence to <see cref="Notices"/>.</summary>
    private protected void AddNotice(string notice) => _notices.Add(notice);

    /// <summary>The options that only some methods have and this one honours. Read by the constructors.</summary>
    private protected virtual MethodSpecificOptions HonouredOptions => MethodSpecificOptions.None;

    /// <summary>Throws when <paramref name="options"/> sets an option that this method does not have.</summary>
    private protected void RejectForeignOptions(Models.Options.CausalDiscoveryOptions? options)
        => HonouredOptions.RejectOthers(options, Name);

    /// <inheritdoc/>
    public CausalGraph<T> DiscoverStructure(Matrix<T> data, string[]? featureNames = null)
    {
        ValidateInput(data);
        string[] names = featureNames ?? GenerateDefaultNames(data.Columns);

        if (names.Length != data.Columns)
        {
            throw new ArgumentException(
                $"Feature names length ({names.Length}) must match number of columns ({data.Columns}).",
                nameof(featureNames));
        }

        // A structure search is not a training step: its thousands of small temporaries never recur, and the graph
        // it returns outlives the call. Run outside any caller's TensorArena, which would keep every temporary for the
        // whole search -- PartitionMCMC took 196 s under a test's arena against 12 s without -- and could reissue the
        // adjacency's buffer after returning it.
        CausalGraph<T> graph;
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            ResetRunResults();
            _notices.Clear();
            ReleaseStatistics();
            DiscoveredEdgeMarks = null;
            DiscoveredEntryMarks = null;
            var adjacency = DiscoverStructureCore(data);
            var explicitMarks = DiscoveredEdgeMarks;
            var entryMarks = DiscoveredEntryMarks;
            DiscoveredEdgeMarks = null;
            DiscoveredEntryMarks = null;

            var pairMarks = explicitMarks ?? (TwoWayWeightsAreUndirected ? PairMarks(adjacency, EdgeEndpoint.Tail) : null);
            if (entryMarks is { } entries)
            {
                graph = new CausalGraph<T>(adjacency, names, entries.Source, entries.Target);
            }
            else if (pairMarks is null)
            {
                graph = new CausalGraph<T>(adjacency, names);
            }
            else
            {
                var (weights, source, target) = SlotMarks(pairMarks, adjacency);
                graph = new CausalGraph<T>(weights, names, source, target);
            }

            OnStructureDiscovered(data, graph);
            ReleaseStatistics();
        }

        return graph;
    }

    /// <inheritdoc/>
    public virtual CausalGraph<T> DiscoverStructure(Matrix<T> data, Vector<T> target, string[]? featureNames = null)
    {
        // Default: append target as last column and run standard discovery
        int n = data.Rows;
        int d = data.Columns;

        if (target.Length != n)
            throw new ArgumentException($"Target length ({target.Length}) must match data row count ({n}).", nameof(target));
        if (featureNames != null && featureNames.Length != d)
            throw new ArgumentException($"Feature names length ({featureNames.Length}) must match data column count ({d}).", nameof(featureNames));
        var combined = Engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target).Reshape(new[] { n, 1 }) }, 1).ToMatrix();

        string[] names = featureNames ?? GenerateDefaultNames(d);
        string[] allNames = [.. names, "target"];

        return DiscoverStructure(combined, allNames);
    }

    /// <summary>
    /// Gaussian kernel matrix of one series and the quantities the HSIC gamma test needs from it.
    /// </summary>
    internal sealed class GaussianKernel
    {
        public GaussianKernel(int samples, T squaredWidth, Tensor<T>? centered, T offDiagonalMean)
        {
            Samples = samples;
            SquaredWidth = squaredWidth;
            Centered = centered;
            OffDiagonalMean = offDiagonalMean;
        }

        /// <summary>Number of samples m.</summary>
        public int Samples { get; }

        /// <summary>2σ², the median of the positive squared pairwise distances (zero for a constant series).</summary>
        public T SquaredWidth { get; }

        /// <summary>HKH with H = I - 11ᵀ/m, or null for a constant series (no positive distance).</summary>
        public Tensor<T>? Centered { get; }

        /// <summary>Mean of the off-diagonal kernel entries, (1ᵀK1 - m) / (m(m-1)).</summary>
        public T OffDiagonalMean { get; }
    }

    /// <summary>
    /// K[a, b] = exp(-(x_a - x_b)² / (2σ²)) with the median heuristic 2σ² = median of the positive
    /// squared distances (Gretton et al. 2008), returned centered together with its off-diagonal mean.
    /// </summary>
    internal GaussianKernel BuildGaussianKernel(Tensor<T> series)
    {
        int m = series.Length;
        var square = new[] { m, m };
        var difference = Engine.TensorSubtract(
            Engine.TensorBroadcastTo(Engine.Reshape(series, new[] { m, 1 }), square),
            Engine.TensorBroadcastTo(Engine.Reshape(series, new[] { 1, m }), square));
        var squaredDistance = Engine.TensorMultiply(difference, difference);

        // The positive entries come in symmetric pairs, so their median equals the median over the
        // strict lower triangle; after an ascending sort they are the last `positives` entries.
        int positives = (int)Engine.TensorCountNonzero(Engine.TensorGreaterThan(squaredDistance, NumOps.Zero));
        if (positives == 0) return new GaussianKernel(m, NumOps.Zero, null, NumOps.One);

        var (sorted, _) = Engine.TensorSort(Engine.Reshape(squaredDistance, new[] { m * m }), 0, false);
        int lowerMiddle = m * m - positives + positives / 2 - 1;
        T squaredWidth = NumOps.Divide(
            Engine.TensorSum(Engine.TensorSlice(sorted, new[] { lowerMiddle }, new[] { 2 })), NumOps.FromDouble(2));

        var gram = Engine.TensorExp(Engine.TensorMultiplyScalar(squaredDistance,
            NumOps.Negate(NumOps.Divide(NumOps.One, squaredWidth))));
        var rowMean = Engine.TensorBroadcastTo(Engine.ReduceMean(gram, new[] { 1 }, true), square);
        var columnMean = Engine.TensorBroadcastTo(Engine.ReduceMean(gram, new[] { 0 }, true), square);
        var centered = Engine.TensorAddScalar(
            Engine.TensorSubtract(Engine.TensorSubtract(gram, rowMean), columnMean), Engine.TensorMean(gram));

        // The diagonal is exp(0) = 1, so the off-diagonal sum is the total minus m.
        T offDiagonalMean = NumOps.Divide(
            NumOps.Subtract(Engine.TensorSum(gram), NumOps.FromDouble(m)), NumOps.FromDouble((double)m * (m - 1)));
        return new GaussianKernel(m, squaredWidth, centered, offDiagonalMean);
    }

    /// <summary>
    /// HSIC test statistic m·HSIC_b = tr(K̃L̃)/m and its p-value under the gamma approximation of the
    /// null distribution (Gretton et al. 2008): mean (1 + μ_K μ_L - μ_K - μ_L)/m, variance
    /// 72(m-4)(m-5)/(m(m-1)(m-2)(m-3)) · Σ_{a≠b}((K̃∘L̃)_ab/6)² / (m(m-1)), shape mean²/variance and
    /// scale m·variance/mean. A constant series is independent of everything (p-value 1).
    /// </summary>
    internal (T Statistic, double PValue) HsicGammaTest(GaussianKernel x, GaussianKernel y)
    {
        if (x.Centered is not Tensor<T> kx || y.Centered is not Tensor<T> ky) return (NumOps.Zero, 1.0);

        int m = x.Samples;
        var product = Engine.TensorMultiply(kx, ky);
        T statistic = NumOps.Divide(Engine.TensorSum(product), NumOps.FromDouble(m));

        var scaledSquare = Engine.TensorSquare(Engine.TensorMultiplyScalar(product, NumOps.FromDouble(1.0 / 6)));
        T offDiagonal = NumOps.Subtract(Engine.TensorSum(scaledSquare), Engine.TensorTrace(scaledSquare));
        double md = m;
        double varianceFactor = 72.0 * (md - 4) * (md - 5) / (md * (md - 1) * (md - 2) * (md - 3)) / (md * (md - 1));
        T variance = NumOps.Multiply(offDiagonal, NumOps.FromDouble(varianceFactor));

        T muX = x.OffDiagonalMean;
        T muY = y.OffDiagonalMean;
        T mean = NumOps.Divide(
            NumOps.Subtract(NumOps.Add(NumOps.One, NumOps.Multiply(muX, muY)), NumOps.Add(muX, muY)),
            NumOps.FromDouble(m));
        if (!NumOps.GreaterThan(variance, NumOps.Zero) || !NumOps.GreaterThan(mean, NumOps.Zero))
            return (statistic, 1.0);

        T shape = NumOps.Divide(NumOps.Multiply(mean, mean), variance);
        T rate = NumOps.Divide(mean, NumOps.Multiply(variance, NumOps.FromDouble(m)));
        var nullDistribution = new GammaDistribution<T>(shape, rate);
        return (statistic, 1.0 - NumOps.ToDouble(nullDistribution.Cdf(statistic)));
    }

    /// <summary>
    /// Whether this algorithm's two-way weights mean an undirected edge (the direction is not identified), as
    /// in the CPDAGs and skeletons of constraint-based and equivalence-class searches. When true and the
    /// algorithm sets no <see cref="DiscoveredEdgeMarks"/>, a two-way weight becomes an undirected edge (Tail at
    /// both ends). Otherwise each nonzero weight is a directed edge, and weights in both directions are a
    /// directed 2-cycle.
    /// </summary>
    private protected virtual bool TwoWayWeightsAreUndirected => false;

    /// <summary>Clears results kept from the previous <c>DiscoverStructure</c> call.</summary>
    private protected virtual void ResetRunResults()
    {
    }

    /// <summary>
    /// Called with the input data and the finished graph at the end of every successful
    /// <c>DiscoverStructure</c> call, so an algorithm family can attach further results.
    /// </summary>
    private protected virtual void OnStructureDiscovered(Matrix<T> data, CausalGraph<T> graph)
    {
    }

    /// <summary>
    /// Pair-end marks implied by the weights: a one-way weight [i, j] is i -&gt; j (Tail at i, Arrow at j), and
    /// weights in both directions get <paramref name="twoWayMark"/> at both ends.
    /// </summary>
    private EdgeEndpoint[,] PairMarks(Matrix<T> adjacency, EdgeEndpoint twoWayMark)
    {
        int d = adjacency.Rows;
        var weighted = NonZeroFlags(adjacency);
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = i + 1; j < d; j++)
            {
                bool forward = weighted[i * d + j], backward = weighted[j * d + i];
                if (forward && backward)
                {
                    marks[i, j] = twoWayMark;
                    marks[j, i] = twoWayMark;
                }
                else if (forward)
                {
                    marks[i, j] = EdgeEndpoint.Arrow;
                    marks[j, i] = EdgeEndpoint.Tail;
                }
                else if (backward)
                {
                    marks[j, i] = EdgeEndpoint.Arrow;
                    marks[i, j] = EdgeEndpoint.Tail;
                }
            }
        }
        return marks;
    }

    /// <summary>
    /// Converts pair-end marks (<paramref name="pairMarks"/>[i, j] = mark at the j end of the edge between i and
    /// j) to the per-entry marks of <see cref="CausalGraph{T}"/>: Tail at i with Arrow at j is the directed edge
    /// i -&gt; j recorded at [i, j] only (dropped when its weight is zero), and every other edge is mirrored at
    /// [i, j] and [j, i]. A pair whose weights are zero in both directions gets no edge, and a weight without
    /// marks is removed from the returned weights.
    /// </summary>
    private (Matrix<T> Weights, EdgeEndpoint[,] Source, EdgeEndpoint[,] Target) SlotMarks(EdgeEndpoint[,] pairMarks,
        Matrix<T> adjacency)
    {
        int d = adjacency.Rows;
        var weighted = NonZeroFlags(adjacency);
        var source = new EdgeEndpoint[d, d];
        var target = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = i + 1; j < d; j++)
            {
                EdgeEndpoint atJ = pairMarks[i, j], atI = pairMarks[j, i];
                if (atJ == EdgeEndpoint.None || atI == EdgeEndpoint.None) continue;
                bool forward = weighted[i * d + j], backward = weighted[j * d + i];
                if (!forward && !backward) continue;

                if (atI == EdgeEndpoint.Tail && atJ == EdgeEndpoint.Arrow)
                {
                    if (forward) { source[i, j] = EdgeEndpoint.Tail; target[i, j] = EdgeEndpoint.Arrow; }
                }
                else if (atJ == EdgeEndpoint.Tail && atI == EdgeEndpoint.Arrow)
                {
                    if (backward) { source[j, i] = EdgeEndpoint.Tail; target[j, i] = EdgeEndpoint.Arrow; }
                }
                else
                {
                    source[i, j] = atI; target[i, j] = atJ;
                    source[j, i] = atJ; target[j, i] = atI;
                }
            }
        }

        // A weight left without marks (for example against the direction of a directed edge) is not an edge.
        var kept = new List<int>();
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (i == j || source[i, j] != EdgeEndpoint.None) kept.Add(i * d + j);

        return (CausalTensorHelpers.KeepPositions(Tensor<T>.FromMatrix(adjacency), kept), source, target);
    }

    private bool[] NonZeroFlags(Matrix<T> adjacency)
    {
        int d = adjacency.Rows;
        var weighted = new bool[d * d];
        foreach (int position in Engine.TensorNonzero(Tensor<T>.FromMatrix(adjacency).Reshape(new[] { d * d })).ToArray())
            weighted[position] = true;
        return weighted;
    }

    /// <summary>
    /// Endpoint marks of the graph the current <see cref="DiscoverStructureCore"/> call returns, as pair-end
    /// marks ([i, j] = the mark at the j end of the edge between i and j), set by algorithms whose output has
    /// Circle, bidirected or undirected edges. Left null, the marks follow from the weights (see
    /// <see cref="TwoWayWeightsAreUndirected"/>).
    /// </summary>
    private protected EdgeEndpoint[,]? DiscoveredEdgeMarks { get; set; }

    /// <summary>
    /// Per-entry endpoint marks of the graph the current <see cref="DiscoverStructureCore"/> call returns, in the
    /// form <see cref="CausalGraph{T}"/> takes them (so directed 2-cycles can be expressed); takes precedence
    /// over <see cref="DiscoveredEdgeMarks"/>.
    /// </summary>
    private protected (EdgeEndpoint[,] Source, EdgeEndpoint[,] Target)? DiscoveredEntryMarks { get; set; }

    /// <summary>
    /// Core implementation that each algorithm must provide.
    /// </summary>
    /// <param name="data">Validated data matrix [n_samples, n_variables].</param>
    /// <returns>Weighted adjacency matrix [d x d].</returns>
    protected abstract Matrix<T> DiscoverStructureCore(Matrix<T> data);

    /// <summary>
    /// Validates that the input data matrix is suitable for causal discovery.
    /// </summary>
    protected virtual void ValidateInput(Matrix<T> data)
    {
        if (data.Rows < 2)
        {
            throw new ArgumentException("Data must have at least 2 samples.", nameof(data));
        }

        if (data.Columns < 2)
        {
            throw new ArgumentException("Data must have at least 2 variables.", nameof(data));
        }

        double[] values = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsNaN(values[i]) && !double.IsInfinity(values[i])) continue;
            throw new ArgumentException(
                $"Data must be finite, but row {i / data.Columns}, column {i % data.Columns} is {values[i]}. " +
                "Remove or impute missing values first.", nameof(data));
        }
    }

    /// <summary>
    /// The standard deviation below which a column counts as constant and carries no information.
    /// </summary>
    /// <remarks>
    /// Dividing by a standard deviation this small would amplify floating-point noise into a
    /// unit-variance column, and every downstream correlation would then read that noise as signal.
    /// </remarks>
    protected const double ConstantColumnStdDevTolerance = 1e-12;

    /// <summary>
    /// Returns a copy of <paramref name="data"/> with every column standardized to zero mean and
    /// unit variance, so a downstream covariance is the scale-invariant correlation matrix.
    /// </summary>
    /// <param name="data">Data matrix [n x d].</param>
    /// <returns>A new [n x d] matrix; <paramref name="data"/> is not modified.</returns>
    /// <remarks>
    /// <para>
    /// A column whose standard deviation falls below <see cref="ConstantColumnStdDevTolerance"/> is
    /// written as zeros rather than divided through: it holds no information, and rescaling its
    /// residual noise to unit variance would manufacture correlations that are not in the data.
    /// </para>
    /// <para>
    /// Population standard deviation (divide by n, not n-1), because the result feeds covariance
    /// estimates that use the same convention.
    /// </para>
    /// </remarks>
    protected Matrix<T> StandardizeColumns(Matrix<T> data)
    {
        var x = Tensor<T>.FromMatrix(data);
        var centered = CenterColumns(x);
        var standardDeviation = Engine.TensorSqrt(
            Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 0 }, true));

        // Constant columns are written as zeros: their scale factor is 0 instead of 1/std.
        var isConstant = Engine.TensorLessThan(standardDeviation, NumOps.FromDouble(ConstantColumnStdDevTolerance));
        var safeDeviation = Engine.TensorWhere(isConstant, Engine.TensorOnesLike(standardDeviation), standardDeviation);
        var scale = Engine.TensorWhere(isConstant, Engine.TensorZerosLike(standardDeviation),
            Engine.TensorReciprocal(safeDeviation));

        return Engine.TensorMultiply(centered, Engine.TensorBroadcastTo(scale, centered.Shape.ToArray())).ToMatrix();
    }

    /// <summary>
    /// A [d x d] tensor of ones with a zero diagonal.
    /// </summary>
    private protected Tensor<T> OffDiagonalMask(int d)
    {
        var identity = Engine.TensorEye<T>(d);
        return Engine.TensorSubtract(Engine.TensorOnesLike(identity), identity);
    }

    /// <summary>
    /// sigmoid(x / tau), saturated to exactly 1 above 20 and 0 below -20.
    /// </summary>
    private protected Tensor<T> ClampedSigmoid(Tensor<T> logits, double tau)
    {
        var x = Engine.TensorDivideScalar(logits, NumOps.FromDouble(tau));
        var sigmoid = Engine.TensorSigmoid(x);
        sigmoid = Engine.TensorWhere(Engine.TensorGreaterThan(x, NumOps.FromDouble(20)), Engine.TensorOnesLike(x), sigmoid);
        return Engine.TensorWhere(Engine.TensorLessThan(x, NumOps.FromDouble(-20)), Engine.TensorZerosLike(x), sigmoid);
    }

    /// <summary>
    /// Subtracts each column's mean from an [n x d] tensor.
    /// </summary>
    private protected Tensor<T> CenterColumns(Tensor<T> x)
    {
        var mean = Engine.ReduceMean(x, new[] { 0 }, true);
        return Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, x.Shape.ToArray()));
    }

    /// <summary>
    /// Computes the sample covariance matrix from data.
    /// </summary>
    /// <param name="data">Data matrix [n x d].</param>
    /// <returns>Covariance matrix [d x d].</returns>
    protected Matrix<T> ComputeCovarianceMatrix(Matrix<T> data)
    {
        int n = data.Rows;

        // Compute covariance: (1/n) * (X - mean)^T * (X - mean)
        var centered = CenterColumns(Tensor<T>.FromMatrix(data));
        T nInv = NumOps.Divide(NumOps.One, NumOps.FromDouble(n));
        var gram = Engine.TensorMatMul(Engine.TensorTranspose(centered), centered);

        // Mirror the upper triangle so the result is exactly symmetric.
        return Engine.TensorMultiplyScalar(CausalTensorHelpers.Symmetrize(gram), nInv).ToMatrix();
    }

    /// <summary>
    /// Computes the partial correlation between variables i and j given a conditioning set.
    /// </summary>
    /// <param name="correlationMatrix">The correlation matrix [d x d].</param>
    /// <param name="i">First variable index.</param>
    /// <param name="j">Second variable index.</param>
    /// <param name="conditioningSet">Indices of conditioning variables.</param>
    /// <returns>The partial correlation coefficient.</returns>
    protected double ComputePartialCorrelation(
        Matrix<T> correlationMatrix, int i, int j, int[] conditioningSet)
    {
        if (conditioningSet.Length == 0)
        {
            return NumOps.ToDouble(correlationMatrix[i, j]);
        }

        // Build the submatrix for [i, j, condSet] and compute via matrix inversion
        int[] indices = [i, j, .. conditioningSet];
        var subMatrix = SelectSubmatrix(correlationMatrix, indices);

        // Invert the submatrix
        var precision = InvertSmallMatrix(subMatrix);
        if (precision == null)
        {
            return double.NaN; // Singular matrix — caller should handle
        }

        // Partial correlation = -precision[0,1] / sqrt(precision[0,0] * precision[1,1])
        double p00 = NumOps.ToDouble(precision[0, 0]);
        double p11 = NumOps.ToDouble(precision[1, 1]);
        double denom = Math.Sqrt(Math.Abs(p00 * p11));
        if (denom < 1e-15)
        {
            return 0.0;
        }

        return -NumOps.ToDouble(precision[0, 1]) / denom;
    }

    /// <summary>
    /// Tests conditional independence between variables i and j given a conditioning set.
    /// Uses Fisher's z-transform of the partial correlation.
    /// </summary>
    /// <param name="correlationMatrix">The correlation matrix.</param>
    /// <param name="i">First variable.</param>
    /// <param name="j">Second variable.</param>
    /// <param name="conditioningSet">Conditioning set indices.</param>
    /// <param name="nSamples">Number of data samples.</param>
    /// <param name="alpha">Significance level (default 0.05).</param>
    /// <returns>True if i and j are conditionally independent given the conditioning set.</returns>
    protected bool TestConditionalIndependence(
        Matrix<T> correlationMatrix, int i, int j, int[] conditioningSet,
        int nSamples, double alpha = 0.05)
    {
        double partialCorr = ComputePartialCorrelation(correlationMatrix, i, j, conditioningSet);

        // NaN means singular correlation sub-matrix — conservatively assume independence
        if (double.IsNaN(partialCorr))
            return true;

        // Clamp to avoid log(0) or log(negative) in Fisher's z-transform
        partialCorr = Math.Max(-1 + 1e-15, Math.Min(1 - 1e-15, partialCorr));

        // Fisher's z-transform
        double z = 0.5 * Math.Log((1 + partialCorr) / (1 - partialCorr));

        // Guard: degrees of freedom must be positive for the test to be valid
        int dof = nSamples - conditioningSet.Length - 3;
        if (dof <= 0)
            return true; // insufficient data — cannot reject independence

        double testStat = Math.Abs(z) * Math.Sqrt(dof);

        // Compare with standard normal critical value
        double criticalValue = NormalQuantile(1 - alpha / 2);
        return testStat < criticalValue;
    }

    /// <summary>
    /// Computes the BIC (Bayesian Information Criterion) score for a variable given its parents.
    /// </summary>
    /// <param name="data">Data matrix.</param>
    /// <param name="variable">Target variable index.</param>
    /// <param name="parents">Parent variable indices.</param>
    /// <returns>BIC score (lower is better).</returns>
    protected double ComputeBICScore(Matrix<T> data, int variable, int[] parents)
    {
        int n = data.Rows;
        int k = parents.Length;

        // Use consistent BIC formula: BIC = n * log(residual_variance) + k * log(n)
        // where k = number of parameters (parents + intercept for with-parents case).
        // The n*log(2*pi) + n terms cancel when comparing models.
        if (k == 0)
        {
            // No parents: 1 parameter (mean), residual variance = sample variance
            double variance = ComputeVariance(data, variable);
            return n * Math.Log(Math.Max(variance, 1e-15)) + 1.0 * Math.Log(n);
        }

        // With parents: k+1 parameters (k regression coefficients + intercept)
        double residualVariance = ComputeResidualVariance(data, variable, parents);
        return n * Math.Log(Math.Max(residualVariance, 1e-15)) + (k + 1) * Math.Log(n);
    }

    /// <summary>
    /// Fits OLS regression and returns the residual variance.
    /// </summary>
    protected double ComputeResidualVariance(Matrix<T> data, int target, int[] predictors)
    {
        int n = data.Rows;

        // Least squares on [1 | data[:, predictors]] with ridge 1e-4; residual variance rss / n.
        var residual = CausalTensorHelpers.InterceptOlsResidual(Tensor<T>.FromMatrix(data), target, predictors, 1e-4);
        T rss = Engine.TensorSum(Engine.TensorSquare(residual));
        return NumOps.ToDouble(rss) / n;
    }

    /// <summary>
    /// Absolute Pearson correlation of every pair of columns, as
    /// a per-pair Pearson correlation does: an entry is 0 when either
    /// column's centered sum of squares is not above 1e-10.
    /// </summary>
    /// <returns>A symmetric [d x d] matrix of |corr(i, j)|.</returns>
    private protected Matrix<T> ComputeAbsoluteCorrelationMatrix(Matrix<T> data)
    {
        var centered = CenterColumns(Tensor<T>.FromMatrix(data));
        var gram = CausalTensorHelpers.Symmetrize(Engine.TensorMatMul(Engine.TensorTranspose(centered), centered));

        var sumSquares = Engine.TensorDiagonal(gram);
        var valid = Engine.TensorGreaterThan(sumSquares, NumOps.FromDouble(1e-10));
        var validPair = Engine.TensorOuter(valid, valid);
        var rootSumSquares = Engine.TensorSqrt(sumSquares);
        var denom = Engine.TensorOuter(rootSumSquares, rootSumSquares);
        var safeDenom = Engine.TensorWhere(validPair, denom, Engine.TensorOnesLike(denom));
        var correlation = Engine.TensorAbs(Engine.TensorDivide(gram, safeDenom));
        return Engine.TensorWhere(validPair, correlation, Engine.TensorZerosLike(correlation)).ToMatrix();
    }

    private Matrix<T>? _statisticsSource;
    private GaussianStatistics? _statistics;

    private void ReleaseStatistics()
    {
        _statisticsSource = null;
        _statistics = null;
    }

    /// <summary>
    /// <see cref="ComputeStatistics"/> of <paramref name="data"/>, computed once per run and data set.
    /// </summary>
    private protected GaussianStatistics StatisticsOf(Matrix<T> data)
    {
        if (_statistics is { } cached && ReferenceEquals(_statisticsSource, data)) return cached;
        var statistics = ComputeStatistics(data);
        _statisticsSource = data;
        _statistics = statistics;
        return statistics;
    }

    /// <summary>The scales and correlations of the columns of <paramref name="data"/>, in double precision.</summary>
    private protected static GaussianStatistics ComputeStatistics(Matrix<T> data)
        => new(CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data)), data.Rows, data.Columns);

    /// <summary>
    /// Edge weights as signed linear effects in the units of the data, for the edges described by
    /// <paramref name="pairMarks"/> ([i, j] = the mark at the j end of the edge between i and j).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every variable is regressed on its parents, so in a DAG the weights are the coefficients of the linear
    /// structural equations and an intervention computed from them has the right sign and size. The direction of an
    /// undirected, bidirected or circle edge i — j is not known: [i, j] is then the slope of i when j is regressed on
    /// its known parents and i, the effect that i has if the edge is i -&gt; j, and [j, i] the same the other way
    /// round. The two generally differ.
    /// </para>
    /// </remarks>
    private protected static Matrix<T> StructuralWeights(GaussianStatistics statistics, EdgeEndpoint[,] pairMarks)
    {
        int d = statistics.Variables;
        var weights = new double[d * d];
        for (int j = 0; j < d; j++)
        {
            var parents = new List<int>();
            var unresolved = new List<int>();
            for (int i = 0; i < d; i++)
            {
                if (i == j || pairMarks[i, j] == EdgeEndpoint.None) continue;
                if (pairMarks[i, j] == EdgeEndpoint.Arrow && pairMarks[j, i] == EdgeEndpoint.Tail) parents.Add(i);
                else if (pairMarks[i, j] != EdgeEndpoint.Tail || pairMarks[j, i] != EdgeEndpoint.Arrow) unresolved.Add(i);
            }

            var slopes = statistics.RegressionCoefficients(j, parents.ToArray());
            for (int p = 0; p < slopes.Length; p++) weights[parents[p] * d + j] = slopes[p];
            foreach (int i in unresolved)
            {
                var withCandidate = new List<int>(parents) { i };
                weights[i * d + j] = statistics.RegressionCoefficients(j, withCandidate.ToArray())[parents.Count];
            }
        }

        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
    }

    /// <summary>
    /// <see cref="StructuralWeights(GaussianStatistics, EdgeEndpoint[,])"/> for a row-major [d x d] edge mask in
    /// which an entry set in one direction is a directed edge and one set in both directions an undirected edge.
    /// </summary>
    private protected static Matrix<T> StructuralWeights(GaussianStatistics statistics, bool[] edgeMask)
    {
        int d = statistics.Variables;
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                bool forward = edgeMask[i * d + j], backward = edgeMask[j * d + i];
                if (i == j || (!forward && !backward)) continue;
                marks[i, j] = forward && !backward ? EdgeEndpoint.Arrow : EdgeEndpoint.Tail;
            }
        }

        return StructuralWeights(statistics, marks);
    }

    /// <summary>
    /// The CPDAG of a DAG's Markov equivalence class: an edge keeps its direction only when every DAG with the same
    /// independences has it, and is set both ways otherwise. Colliders keep their arrows, and Meek's rules add the rest.
    /// </summary>
    private protected static bool[,] EquivalenceClassOf(bool[,] dag)
    {
        int d = dag.GetLength(0);
        var cpdag = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (dag[i, j]) { cpdag[i, j] = true; cpdag[j, i] = true; }

        // v-structures a -> c <- b with a, b non-adjacent
        for (int c = 0; c < d; c++)
            for (int a = 0; a < d; a++)
            {
                if (!dag[a, c]) continue;
                for (int b = a + 1; b < d; b++)
                {
                    if (!dag[b, c] || dag[a, b] || dag[b, a]) continue;
                    cpdag[c, a] = false;
                    cpdag[c, b] = false;
                }
            }

        // Meek rules R1-R3 until nothing changes.
        bool changed = true;
        while (changed)
        {
            changed = false;
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                {
                    if (i == j || !cpdag[i, j] || !cpdag[j, i]) continue;
                    if (MeekOrients(cpdag, d, i, j))
                    {
                        cpdag[j, i] = false;
                        changed = true;
                    }
                }
        }
        return cpdag;
    }

    /// <summary>Whether one of Meek's rules R1-R3 orients the undirected edge i — j as i -&gt; j.</summary>
    private static bool MeekOrients(bool[,] g, int d, int i, int j)
    {
        for (int k = 0; k < d; k++)
        {
            if (k == i || k == j) continue;
            bool kToI = g[k, i] && !g[i, k];
            // R1: k -> i — j, k and j non-adjacent
            if (kToI && !g[k, j] && !g[j, k]) return true;
            // R2: i -> k -> j
            if (g[i, k] && !g[k, i] && g[k, j] && !g[j, k]) return true;
        }

        // R3: i — k -> j and i — l -> j with k, l non-adjacent
        for (int k = 0; k < d; k++)
        {
            if (k == i || k == j || !(g[i, k] && g[k, i]) || !(g[k, j] && !g[j, k])) continue;
            for (int l = k + 1; l < d; l++)
            {
                if (l == i || l == j || !(g[i, l] && g[l, i]) || !(g[l, j] && !g[j, l])) continue;
                if (!g[k, l] && !g[l, k]) return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Gathers the given columns of an [n x d] tensor into an [n x k] tensor.
    /// </summary>
    private protected Tensor<T> SelectColumns(Tensor<T> source, int[] columns)
        => CausalTensorHelpers.SelectColumns(source, columns);

    /// <summary>
    /// Gathers the rows and columns <paramref name="indices"/> of a matrix into a square submatrix.
    /// </summary>
    private protected Matrix<T> SelectSubmatrix(Matrix<T> matrix, int[] indices)
    {
        var index = new Tensor<int>((int[])indices.Clone(), new[] { indices.Length });
        var rows = Engine.TensorIndexSelect(Tensor<T>.FromMatrix(matrix), index, 0);
        return Engine.TensorIndexSelect(rows, index, 1).ToMatrix();
    }

    /// <summary>
    /// Computes the variance of a single column.
    /// </summary>
    protected double ComputeVariance(Matrix<T> data, int column)
    {
        var centered = CenterColumns(SelectColumns(Tensor<T>.FromMatrix(data), new[] { column }));
        return NumOps.ToDouble(Engine.TensorMean(Engine.TensorSquare(centered)));
    }

    /// <summary>
    /// Converts a covariance matrix to a correlation matrix.
    /// </summary>
    protected Matrix<T> CovarianceToCorrelation(Matrix<T> covariance)
    {
        var cov = Tensor<T>.FromMatrix(covariance);
        var variances = Engine.TensorDiagonal(cov);
        var varianceProducts = Engine.TensorOuter(variances, variances);
        var denom = Engine.TensorSqrt(Engine.TensorMax(varianceProducts, NumOps.FromDouble(1e-30)));
        return Engine.TensorDivide(cov, denom).ToMatrix();
    }

    /// <summary>
    /// Applies a threshold to the adjacency matrix, zeroing out entries below the threshold.
    /// </summary>
    protected Matrix<T> ThresholdMatrix(Matrix<T> matrix, double threshold)
    {
        var values = Tensor<T>.FromMatrix(matrix);
        var keep = Engine.TensorGreaterEqual(Engine.TensorAbs(values),
            Engine.TensorFullLike(values, NumOps.FromDouble(threshold)));
        return Engine.TensorWhere(keep, values, Engine.TensorZerosLike(values)).ToMatrix();
    }

    /// <summary>
    /// Generates default variable names like "X0", "X1", "X2", etc.
    /// </summary>
    protected static string[] GenerateDefaultNames(int count)
    {
        string[] names = new string[count];
        for (int i = 0; i < count; i++)
        {
            names[i] = $"X{i}";
        }

        return names;
    }

    /// <summary>
    /// Standard normal quantile (inverse CDF) approximation using rational approximation.
    /// </summary>
    protected static double NormalQuantile(double p)
    {
        // Abramowitz and Stegun approximation 26.2.23
        if (p <= 0) return double.NegativeInfinity;
        if (p >= 1) return double.PositiveInfinity;
        if (Math.Abs(p - 0.5) < 1e-15) return 0.0;

        double t;
        if (p < 0.5)
        {
            t = Math.Sqrt(-2.0 * Math.Log(p));
        }
        else
        {
            t = Math.Sqrt(-2.0 * Math.Log(1.0 - p));
        }

        // Coefficients for rational approximation
        double c0 = 2.515517;
        double c1 = 0.802853;
        double c2 = 0.010328;
        double d1 = 1.432788;
        double d2 = 0.189269;
        double d3 = 0.001308;

        double result = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t);

        return p < 0.5 ? -result : result;
    }

    /// <summary>
    /// Accelerated matrix-matrix multiplication: C = A * B using Engine when available.
    /// </summary>
    /// <param name="a">Left matrix [m x k].</param>
    /// <param name="b">Right matrix [k x n].</param>
    /// <returns>Result matrix [m x n].</returns>
    protected Matrix<T> MatMul(Matrix<T> a, Matrix<T> b)
    {
        if (a.Columns != b.Rows)
        {
            throw new ArgumentException(
                $"Matrix dimension mismatch in MatMul: A is [{a.Rows}x{a.Columns}] but B is [{b.Rows}x{b.Columns}]. " +
                $"A.Columns ({a.Columns}) must equal B.Rows ({b.Rows}).");
        }

        return Engine.MatrixMultiply(a, b);
    }

    /// <summary>
    /// Accelerated dot product between a row of matrix A and a row of matrix B.
    /// </summary>
    protected T RowDotProduct(Matrix<T> a, int rowA, Matrix<T> b, int rowB, int length)
    {
        var va = Engine.GetRow(a, rowA).GetSubVector(0, length);
        var vb = Engine.GetRow(b, rowB).GetSubVector(0, length);
        return Engine.DotProduct(va, vb);
    }

    /// <summary>
    /// Accelerated element-wise addition of two vectors.
    /// </summary>
    protected Vector<T> VectorAdd(Vector<T> a, Vector<T> b)
    {
        return (Vector<T>)Engine.Add<T>(a, b);
    }

    /// <summary>
    /// Accelerated element-wise subtraction: a - b.
    /// </summary>
    protected Vector<T> VectorSubtract(Vector<T> a, Vector<T> b)
    {
        return (Vector<T>)Engine.Subtract<T>(a, b);
    }

    /// <summary>
    /// Accelerated scalar multiplication: a * scalar.
    /// </summary>
    protected Vector<T> VectorScale(Vector<T> a, T scalar)
    {
        return (Vector<T>)Engine.Multiply(a, scalar);
    }

    /// <summary>
    /// Extract a row from a matrix as a Vector for accelerated operations.
    /// </summary>
    protected Vector<T> GetRow(Matrix<T> matrix, int row)
    {
        return Engine.GetRow(matrix, row);
    }

    /// <summary>
    /// Extract a column from a matrix as a Vector for accelerated operations.
    /// </summary>
    protected Vector<T> GetColumn(Matrix<T> matrix, int col)
    {
        return Engine.GetColumn(matrix, col);
    }

    /// <summary>
    /// Accelerated matrix-vector multiplication: result = M * v.
    /// </summary>
    protected Vector<T> MatVecMul(Matrix<T> m, Vector<T> v)
    {
        if (m.Columns != v.Length)
        {
            throw new ArgumentException(
                $"Dimension mismatch in MatVecMul: matrix is [{m.Rows}x{m.Columns}] but vector length is {v.Length}. " +
                $"Matrix columns ({m.Columns}) must equal vector length ({v.Length}).");
        }

        return Engine.MatrixVectorMultiply(m, v);
    }

    /// <summary>
    /// Computes the matrix exponential via Taylor series: exp(M) = sum_{k=0}^{terms} M^k / k!
    /// </summary>
    /// <param name="M">The input square matrix.</param>
    /// <param name="d">Dimension of the matrix.</param>
    /// <param name="terms">Number of Taylor series terms (default 10).</param>
    /// <returns>The matrix exponential approximation.</returns>
    protected Matrix<T> MatrixExponentialTaylor(Matrix<T> M, int d, int terms = 10)
    {
        var m = Tensor<T>.FromMatrix(M);
        var result = Engine.TensorEye<T>(d);
        var power = Engine.TensorEye<T>(d);

        // runningFactorial holds k! as a [1, 1] tensor, broadcast over the power matrix.
        var one = Engine.TensorOnesLike(Engine.TensorSlice(result, new[] { 0, 0 }, new[] { 1, 1 }));
        var counter = Engine.TensorZerosLike(one);
        var runningFactorial = one;
        for (int k = 1; k <= terms; k++)
        {
            power = Engine.TensorMatMul(power, m);
            counter = Engine.TensorAdd(counter, one);
            runningFactorial = Engine.TensorMultiply(runningFactorial, counter);
            result = Engine.TensorAdd(result,
                Engine.TensorDivide(power, Engine.TensorBroadcastTo(runningFactorial, new[] { d, d })));
        }

        return result.ToMatrix();
    }

    /// <summary>
    /// Solves a small linear system Ax = b using Gaussian elimination with partial pivoting.
    /// This shared utility replaces duplicate implementations across causal discovery algorithms.
    /// </summary>
    /// <param name="A">Coefficient matrix (p x p).</param>
    /// <param name="b">Right-hand side vector (length p).</param>
    /// <param name="p">System dimension.</param>
    /// <returns>Solution vector x, with zero for near-singular pivots.</returns>
    protected static double[] SolveSmallSystem(double[,] A, double[] b, int p)
    {
        if (A.GetLength(0) < p || A.GetLength(1) < p)
            throw new ArgumentException($"Matrix A must be at least {p}x{p}, got {A.GetLength(0)}x{A.GetLength(1)}.");
        if (b.Length < p)
            throw new ArgumentException($"Vector b must have at least {p} elements, got {b.Length}.");

        const double pivotTolerance = 1e-15;
        var aug = new double[p, p + 1];
        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j < p; j++) aug[i, j] = A[i, j];
            aug[i, p] = b[i];
        }
        for (int col = 0; col < p; col++)
        {
            int maxRow = col;
            for (int row = col + 1; row < p; row++)
                if (Math.Abs(aug[row, col]) > Math.Abs(aug[maxRow, col])) maxRow = row;
            if (maxRow != col)
                for (int j = col; j <= p; j++)
                    (aug[col, j], aug[maxRow, j]) = (aug[maxRow, j], aug[col, j]);
            double pivot = aug[col, col];
            if (Math.Abs(pivot) < pivotTolerance) continue;
            for (int row = col + 1; row < p; row++)
            {
                double factor = aug[row, col] / pivot;
                for (int j = col; j <= p; j++) aug[row, j] -= factor * aug[col, j];
            }
        }
        var x = new double[p];
        for (int row = p - 1; row >= 0; row--)
        {
            double sum = aug[row, p];
            for (int j = row + 1; j < p; j++) sum -= aug[row, j] * x[j];
            double diag = aug[row, row];
            if (Math.Abs(diag) <= pivotTolerance)
                return new double[p]; // Singular — return zero coefficients (caller handles)
            x[row] = sum / diag;
        }
        return x;
    }

    /// <summary>
    /// Solves a small linear system Ax = b with partial pivoting, returning the zero vector
    /// when any pivot magnitude is at most 1e-15 (the contract of
    /// <see cref="SolveSmallSystem(double[,], double[], int)"/>), for data held in tensors.
    /// </summary>
    /// <param name="A">Coefficient matrix [p x p].</param>
    /// <param name="b">Right-hand side [p].</param>
    /// <returns>Solution [p].</returns>
    private protected Tensor<T> SolveSmallSystem(Tensor<T> A, Tensor<T> b)
    {
        int p = b.Length;
        var (_, _, u) = LinalgDispatch<T>.LU(A);
        var smallPivots = Engine.TensorLessEqual(Engine.TensorAbs(Engine.TensorDiagonal(u)),
            Engine.TensorFullLike(Engine.TensorDiagonal(u), NumOps.FromDouble(1e-15)));
        if (Engine.TensorCountNonzero(smallPivots) > 0)
            return new Tensor<T>(new[] { p }); // Singular — zero coefficients (caller handles)

        var (solution, _) = LinalgDispatch<T>.SolveEx(A, b.Reshape(new[] { p, 1 }));
        return solution.Reshape(new[] { p });
    }

    /// <summary>
    /// Ordinary least squares of column <paramref name="target"/> on the centered
    /// <paramref name="predictors"/> columns with a 1e-10 ridge, as the causal discovery
    /// regressions use: y ≈ mean(y) + (X - mean(X)) β.
    /// </summary>
    /// <returns>The coefficients β [p] and the residuals y - prediction [n].</returns>
    private protected (Tensor<T> Beta, Tensor<T> Residual) FitCenteredRegression(
        Tensor<T> data, int target, int[] predictors)
    {
        int n = data.Shape[0];
        int p = predictors.Length;
        var y = Engine.TensorSliceAxis(data, 1, target);
        T meanY = Engine.TensorMean(y);
        var centeredX = CenterColumns(SelectColumns(data, predictors));
        var centeredY = Engine.TensorSubtract(y, Engine.TensorFullLike(y, meanY)).Reshape(new[] { n, 1 });

        // Normal equations X'X β = X'y, symmetric with ridge on the diagonal.
        var gram = Engine.TensorMatMul(Engine.TensorTranspose(centeredX), centeredX);
        gram = CausalTensorHelpers.Symmetrize(gram);
        gram = Engine.TensorAdd(gram, Engine.TensorMultiplyScalar(Engine.TensorEye<T>(p), NumOps.FromDouble(1e-10)));
        var xty = Engine.TensorMatMul(Engine.TensorTranspose(centeredX), centeredY).Reshape(new[] { p });

        var beta = SolveSmallSystem(gram, xty);
        var prediction = Engine.TensorAddScalar(
            Engine.TensorMatMul(centeredX, beta.Reshape(new[] { p, 1 })).Reshape(new[] { n }), meanY);
        return (beta, Engine.TensorSubtract(y, prediction));
    }

    /// <summary>
    /// log|det(A)| from a partial-pivoting LU factorization, or negative infinity when any pivot
    /// magnitude is below 1e-15 (the matrix is treated as singular).
    /// </summary>
    private protected double LogAbsDeterminant(Tensor<T> matrix)
    {
        var (_, _, u) = LinalgDispatch<T>.LU(matrix);
        var pivots = Engine.TensorAbs(Engine.TensorDiagonal(u));
        if (Engine.TensorCountNonzero(Engine.TensorLessThan(pivots, NumOps.FromDouble(1e-15))) > 0)
            return double.NegativeInfinity; // Singular

        return NumOps.ToDouble(Engine.TensorSum(Engine.TensorLog(pivots)));
    }

    /// <summary>
    /// Inverts a small matrix through partial-pivoting LU. Returns null when a pivot magnitude is below 1e-12.
    /// </summary>
    private protected Matrix<T>? InvertSmallMatrix(Matrix<T> matrix)
    {
        // Partial-pivoting LU: its U diagonal holds exactly the pivots Gauss-Jordan elimination
        // with partial pivoting would divide by, so the singularity test is unchanged.
        var a = Tensor<T>.FromMatrix(matrix);
        var (_, _, u) = LinalgDispatch<T>.LU(a);
        var smallPivots = Engine.TensorLessThan(Engine.TensorAbs(Engine.TensorDiagonal(u)), NumOps.FromDouble(1e-12));
        if (NumOps.GreaterThan(Engine.TensorSum(smallPivots), NumOps.Zero))
        {
            return null; // Singular
        }

        return LinalgDispatch<T>.Inv(a).ToMatrix();
    }

    /// <summary>
    /// Greedy acyclic projection: keeps off-diagonal non-zero edges strongest |weight| first
    /// (row-major order among ties), skipping any edge that would close a directed cycle.
    /// </summary>
    private protected Matrix<T> ProjectToAcyclic(Matrix<T> weights)
    {
        return ProjectToAcyclic(weights, Engine.TensorAbs(Tensor<T>.FromMatrix(weights)));
    }

    /// <summary>
    /// Greedy acyclic projection ranked by <paramref name="priority"/> [d x d] (descending, row-major
    /// order among ties) instead of |weight|; candidates are still the off-diagonal non-zero weights.
    /// </summary>
    private protected Matrix<T> ProjectToAcyclic(Matrix<T> weights, Tensor<T> priority)
    {
        int d = weights.Rows;
        var flat = Tensor<T>.FromMatrix(weights).Reshape(new[] { d * d });
        var magnitude = Engine.TensorAbs(flat);
        var rank = priority.Reshape(new[] { d * d });

        // Candidate edges: off-diagonal entries with a non-zero magnitude, in row-major (from, to) order.
        var candidate = Engine.TensorMultiply(
            Engine.TensorGreaterThan(magnitude, NumOps.Zero), OffDiagonalMask(d).Reshape(new[] { d * d }));
        int[] positions = Engine.TensorNonzero(candidate).ToArray();
        var dag = new Tensor<T>(new[] { d * d });
        if (positions.Length == 0)
            return dag.Reshape(new[] { d, d }).ToMatrix();

        // Strongest first; the stable sort keeps (from, to) order among equal magnitudes.
        var positionIndex = new Tensor<int>(positions, new[] { positions.Length });
        int[] order = CausalTensorHelpers.StableArgsort(Engine.TensorIndexSelect(rank, positionIndex, 0), descending: true);

        var reachable = new bool[d, d];
        var kept = new List<int>();
        foreach (int sortedIndex in order)
        {
            int position = positions[sortedIndex];
            int from = position / d, to = position % d;

            // Adding from -> to creates a cycle exactly when to already reaches from.
            if (!HasDirectedPath(reachable, to, from))
            {
                reachable[from, to] = true;
                kept.Add(position);
            }
        }

        if (kept.Count == 0)
            return dag.Reshape(new[] { d, d }).ToMatrix();

        var keptIndex = new Tensor<int>(kept.ToArray(), new[] { kept.Count });
        dag = Engine.TensorScatter(dag, keptIndex, Engine.TensorIndexSelect(flat, keptIndex, 0), 0);
        return dag.Reshape(new[] { d, d }).ToMatrix();
    }

    private protected static bool HasDirectedPath(bool[,] graph, int start, int target)
    {
        if (start == target) return true;

        int d = graph.GetLength(0);
        var visited = new bool[d];
        var pending = new Stack<int>();
        pending.Push(start);

        while (pending.Count > 0)
        {
            int node = pending.Pop();
            if (node == target) return true;
            if (visited[node]) continue;
            visited[node] = true;

            for (int next = 0; next < d; next++)
            {
                if (!visited[next] && graph[node, next])
                    pending.Push(next);
            }
        }

        return false;
    }
}
