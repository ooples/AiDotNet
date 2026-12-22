using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// Base class for functional/ICA-based causal discovery algorithms (LiNGAM, ANM, etc.).
/// </summary>
/// <remarks>
/// <para>
/// Functional methods exploit properties of the data-generating process to determine
/// causal direction. Unlike constraint-based methods (which only learn equivalence classes),
/// functional methods can often identify the unique causal DAG.
/// </para>
/// <para>
/// <b>Key assumption families:</b>
/// <list type="bullet">
/// <item><b>LiNGAM:</b> Linear model with non-Gaussian noise → uses ICA to identify structure</item>
/// <item><b>ANM:</b> Additive noise model Y = f(X) + N → exploits asymmetry in residuals</item>
/// <item><b>PNL:</b> Post-nonlinear model Y = g(f(X) + N) → generalizes ANM</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> These methods use clever mathematical properties to figure out
/// which variable causes which. For example, if X causes Y with some noise added, the
/// noise pattern looks different depending on which direction you assume the causation
/// goes. These methods detect that asymmetry.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class FunctionalBase<T> : CausalDiscoveryBase<T>
{
    /// <inheritdoc/>
    public override CausalDiscoveryCategory Category => CausalDiscoveryCategory.Functional;

    /// <summary>
    /// Computes kurtosis (fourth standardized moment) of a data vector.
    /// Non-Gaussian distributions have kurtosis != 3.
    /// </summary>
    protected double ComputeKurtosis(Vector<T> x)
    {
        var d2 = Engine.TensorSquare(CenterVector(Tensor<T>.FromVector(x)));
        T m2 = Engine.TensorMean(d2);
        T m4 = Engine.TensorMean(Engine.TensorSquare(d2));
        T m2Sq = NumOps.Multiply(m2, m2);

        double m2Sq_d = NumOps.ToDouble(m2Sq);
        return m2Sq_d > 1e-15 ? NumOps.ToDouble(m4) / m2Sq_d : 3.0;
    }

    /// <summary>
    /// Standardizes data to zero mean and unit variance using generic Matrix operations.
    /// </summary>
    protected Matrix<T> StandardizeData(Matrix<T> data)
    {
        var centered = CenterColumns(Tensor<T>.FromMatrix(data));
        var variance = Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 0 }, true);
        var std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-15)));
        return Engine.TensorDivide(centered, Engine.TensorBroadcastTo(std, centered.Shape.ToArray())).ToMatrix();
    }

    /// <summary>
    /// Computes residuals of y after regressing on x using generic Vector operations.
    /// </summary>
    protected Vector<T> RegressOut(Vector<T> y, Vector<T> x)
    {
        var centX = CenterVector(Tensor<T>.FromVector(x));
        var centY = CenterVector(Tensor<T>.FromVector(y));
        T sxy = Engine.TensorSum(Engine.TensorMultiply(centX, centY));
        T sxx = Engine.TensorSum(Engine.TensorSquare(centX));

        T beta = NumOps.GreaterThan(sxx, NumOps.FromDouble(1e-10))
            ? NumOps.Divide(sxy, sxx)
            : NumOps.Zero;

        return Engine.TensorSubtract(centY, Engine.TensorMultiplyScalar(centX, beta)).ToVector();
    }

    /// <summary>
    /// Computes mutual information (Gaussian approximation) between two vectors.
    /// Returns a double since MI is a statistical metric used for comparisons.
    /// </summary>
    protected double GaussianMI(Vector<T> x, Vector<T> y)
    {
        var cX = CenterVector(Tensor<T>.FromVector(x));
        var cY = CenterVector(Tensor<T>.FromVector(y));
        T sxx = Engine.TensorMean(Engine.TensorSquare(cX));
        T syy = Engine.TensorMean(Engine.TensorSquare(cY));
        T sxy = Engine.TensorMean(Engine.TensorMultiply(cX, cY));

        double sxx_d = NumOps.ToDouble(sxx), syy_d = NumOps.ToDouble(syy), sxy_d = NumOps.ToDouble(sxy);
        double corr = (sxx_d > 1e-15 && syy_d > 1e-15) ? sxy_d / Math.Sqrt(sxx_d * syy_d) : 0;
        corr = Math.Max(-0.9999, Math.Min(0.9999, corr));
        return -0.5 * Math.Log(1 - corr * corr);
    }

    /// <summary>
    /// Computes Pearson correlation between two vectors.
    /// Returns double since it's a statistical metric.
    /// </summary>
    protected double ComputeCorrelation(Vector<T> x, Vector<T> y)
    {
        var dx = CenterVector(Tensor<T>.FromVector(x));
        var dy = CenterVector(Tensor<T>.FromVector(y));
        T sxy = Engine.TensorSum(Engine.TensorMultiply(dx, dy));
        T sxx = Engine.TensorSum(Engine.TensorSquare(dx));
        T syy = Engine.TensorSum(Engine.TensorSquare(dy));

        double sxx_d = NumOps.ToDouble(sxx), syy_d = NumOps.ToDouble(syy);
        return (sxx_d > 1e-10 && syy_d > 1e-10)
            ? NumOps.ToDouble(sxy) / Math.Sqrt(sxx_d * syy_d) : 0;
    }

    /// <summary>
    /// Computes column variance from a Matrix using generic operations.
    /// </summary>
    protected T ComputeColumnVariance(Matrix<T> data, int col)
    {
        var centered = CenterVector(Tensor<T>.FromVector(Engine.GetColumn(data, col)));
        return Engine.TensorMean(Engine.TensorSquare(centered));
    }

    /// <summary>
    /// Nadaraya–Watson kernel smoother for a single predictor column against a response vector.
    /// Uses Gaussian kernel with Scott's rule bandwidth.
    /// </summary>
    protected Vector<T> KernelSmooth(Matrix<T> data, int predictorCol, Vector<T> response)
    {
        var predictor = Tensor<T>.FromVector(Engine.GetColumn(data, predictorCol));
        return NadarayaWatson(predictor, Tensor<T>.FromVector(response)).ToVector();
    }

    /// <summary>
    /// Kernel regression residuals: fits response = f(predictor) + ε using Nadaraya–Watson,
    /// returns the residual vector ε.
    /// </summary>
    protected Vector<T> KernelRegressOut(Vector<T> predictor, Vector<T> response)
    {
        var y = Tensor<T>.FromVector(response);
        return Engine.TensorSubtract(y, NadarayaWatson(Tensor<T>.FromVector(predictor), y)).ToVector();
    }

    /// <summary>
    /// Hyvärinen's (1998) maximum-entropy approximation of the differential entropy of a
    /// STANDARDIZED (zero-mean, unit-variance) variable, for every column of <paramref name="u"/> [n x m].
    /// Lower entropy ⇒ more non-Gaussian.
    /// This is the entropy term DirectLiNGAM (Shimizu et al. 2011) — which RCD (Maeda &amp;
    /// Shimizu 2020) builds on — uses to score causal direction, because the non-Gaussianity of
    /// a residual is what identifies direction; a histogram MI cannot resolve this on
    /// near-collinear data.
    /// </summary>
    private protected static Tensor<T> DifferentialEntropy(Tensor<T> u)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();

        // Constants from Hyvärinen (1998) "New approximations of differential entropy…":
        // the two non-quadratic contrast functions G1(u)=log cosh(u), G2(u)=u·exp(-u²/2),
        // with gamma = E[G1(standard normal)].
        const double k1 = 79.047;
        const double k2 = 7.4129;
        const double gamma = 0.37457;
        double gaussEntropy = (1.0 + Math.Log(2.0 * Math.PI)) / 2.0;

        var m1 = engine.ReduceMean(engine.TensorLog(engine.TensorCosh(u)), new[] { 0 }, false);
        var m2 = engine.ReduceMean(engine.TensorMultiply(u,
            engine.TensorExp(engine.TensorMultiplyScalar(engine.TensorSquare(u), numOps.FromDouble(-0.5)))),
            new[] { 0 }, false);

        var m1Excess = engine.TensorSquare(engine.TensorSubtractScalar(m1, numOps.FromDouble(gamma)));
        var penalty = engine.TensorAdd(engine.TensorMultiplyScalar(m1Excess, numOps.FromDouble(k1)),
            engine.TensorMultiplyScalar(engine.TensorSquare(m2), numOps.FromDouble(k2)));
        return engine.TensorSubtract(engine.TensorFullLike(penalty, numOps.FromDouble(gaussEntropy)), penalty);
    }

    /// <summary>
    /// Both direction-evidence accumulators for <paramref name="candidate"/> against the other
    /// variables in <paramref name="remaining"/>, in ONE pass.
    /// </summary>
    /// <returns>
    /// <c>EffectEvidence</c> is the sum of squared WRONG-WAY evidence, min(0, DiffMI)^2, which the
    /// discovery loop ranks candidates by. <c>TotalEvidence</c> is the sum of DiffMI^2, the
    /// denominator that makes the RCD confounding ratio scale-free.
    /// </returns>
    /// <remarks>
    /// One definition of the criterion, called from both the candidate ranking and the confounding
    /// stop. The two used to accumulate the same quantity from the same DiffMutualInfo calls, so the
    /// selected candidate's calls ran twice per round and a change to the criterion had to be made
    /// in two places to stay correct.
    /// </remarks>
    private protected static (double EffectEvidence, double TotalEvidence) DirectionEvidence(
        Tensor<T> residualData, int candidate, IReadOnlyList<int> remaining)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var others = remaining.Where(other => other != candidate).ToArray();
        if (others.Length == 0)
            return (0, 0);

        var diffMI = DiffMutualInfo(residualData, candidate, others);
        var wrongWay = engine.TensorMin(diffMI, numOps.Zero);
        double effectEvidence = numOps.ToDouble(engine.TensorSum(engine.TensorSquare(wrongWay)));   // sum of min(0, DiffMI)^2
        double totalEvidence = numOps.ToDouble(engine.TensorSum(engine.TensorSquare(diffMI)));      // sum of DiffMI^2

        return (effectEvidence, totalEvidence);
    }

    /// <summary>
    /// DirectLiNGAM's entropy-based mutual-information difference for the ordered pairs (i, j), one per
    /// column j in <paramref name="others"/>:
    /// a positive value means <c>i → j</c> (variable i is the cause), a negative value means
    /// <c>j → i</c>. Both variables are standardized; the regression residuals in each direction
    /// are r_{i|j} = x_i − ρ·x_j and r_{j|i} = x_j − ρ·x_i (ρ = correlation), and the measure is
    /// [H(x_j) + H(r_{i|j})] − [H(x_i) + H(r_{j|i})] using
    /// <see cref="DifferentialEntropy(Tensor{T})"/>. A pair where either standard deviation is below
    /// 1e-12 scores 0.
    /// </summary>
    private protected static Tensor<T> DiffMutualInfo(Tensor<T> data, int i, int[] others)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = data.Shape[0];
        int m = others.Length;
        var tiny = numOps.FromDouble(1e-12);

        var di = engine.TensorSubtractScalar(engine.TensorSliceAxis(data, 1, i), engine.TensorMean(engine.TensorSliceAxis(data, 1, i)))
            .Reshape(new[] { n, 1 });
        var columns = engine.TensorIndexSelect(data, new Tensor<int>(others, new[] { m }), 1);
        var dj = engine.TensorSubtract(columns,
            engine.TensorBroadcastTo(engine.ReduceMean(columns, new[] { 0 }, true), new[] { n, m }));

        T stdI = numOps.Sqrt(engine.TensorMean(engine.TensorSquare(di)));
        var stdJ = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(dj), new[] { 0 }, true)); // [1, m]
        var cov = engine.ReduceMean(engine.TensorMultiply(engine.TensorBroadcastTo(di, new[] { n, m }), dj), new[] { 0 }, true);

        // A pair is scored only when neither standard deviation is below 1e-12 (NaN is scored).
        var degenerate = engine.TensorLessThan(stdJ, tiny);
        if (numOps.LessThan(stdI, tiny))
            degenerate = engine.TensorOnesLike(stdJ);
        var safeStdJ = engine.TensorWhere(degenerate, engine.TensorOnesLike(stdJ), stdJ);
        T safeStdI = numOps.LessThan(stdI, tiny) ? numOps.One : stdI;

        var rho = engine.TensorDivideScalar(engine.TensorDivide(cov, safeStdJ), safeStdI);
        rho = engine.TensorWhere(engine.TensorGreaterThan(rho, numOps.One), engine.TensorOnesLike(rho), rho);
        rho = engine.TensorWhere(engine.TensorLessThan(rho, numOps.Negate(numOps.One)),
            engine.TensorFullLike(rho, numOps.Negate(numOps.One)), rho);
        var oneMinusRhoSq = engine.TensorSubtract(engine.TensorOnesLike(rho), engine.TensorSquare(rho));
        var residStd = engine.TensorSqrt(engine.TensorWhere(engine.TensorLessThan(oneMinusRhoSq, tiny),
            engine.TensorFullLike(oneMinusRhoSq, tiny), oneMinusRhoSq));

        var shape = new[] { n, m };
        var xis = engine.TensorBroadcastTo(engine.TensorDivideScalar(di, safeStdI), shape);
        var xjs = engine.TensorDivide(dj, engine.TensorBroadcastTo(safeStdJ, shape));
        var rhoB = engine.TensorBroadcastTo(rho, shape);
        var residStdB = engine.TensorBroadcastTo(residStd, shape);
        var rIgivenJ = engine.TensorDivide(engine.TensorSubtract(xis, engine.TensorMultiply(rhoB, xjs)), residStdB);
        var rJgivenI = engine.TensorDivide(engine.TensorSubtract(xjs, engine.TensorMultiply(rhoB, xis)), residStdB);

        var hXi = DifferentialEntropy(engine.TensorDivideScalar(di, safeStdI));
        var diff = engine.TensorSubtract(
            engine.TensorAdd(DifferentialEntropy(xjs), DifferentialEntropy(rIgivenJ)),
            engine.TensorAdd(engine.TensorBroadcastTo(hXi, new[] { m }), DifferentialEntropy(rJgivenI)));
        return engine.TensorWhere(degenerate.Reshape(new[] { m }), engine.TensorZerosLike(diff), diff);
    }

    /// <summary>
    /// The direct effects of each column's possible causes on it, as DirectLiNGAM estimates them
    /// (<see cref="LingamSolver.DirectEffects"/>).
    /// </summary>
    /// <param name="data">The [n x d] data.</param>
    /// <param name="predecessors">For each target column, the columns it may be regressed on (empty for a root).</param>
    /// <returns>
    /// Matrices of the effect of the row variable on the column variable, in the units of <paramref name="data"/> and
    /// between standardized variables. Edge thresholds compare the latter, so the graph does not depend on units.
    /// </returns>
    private protected static (Matrix<T> Raw, Matrix<T> Standardized) EstimateDirectEffects(Matrix<T> data,
        IReadOnlyList<int>[] predecessors)
    {
        int d = data.Columns;
        var (raw, standardized) = LingamSolver.DirectEffects(
            CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data)), data.Rows, d, predecessors);
        return (BySource(raw), BySource(standardized));

        Matrix<T> BySource(double[] byTarget)
        {
            var values = new double[d * d];
            for (int target = 0; target < d; target++)
                for (int source = 0; source < d; source++) values[(source * d) + target] = byTarget[(target * d) + source];
            return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { d, d }).ToMatrix();
        }
    }

    /// <summary>
    /// The graph of a causal order: the direct effects of the variables before each variable, without those whose
    /// standardized size is below <paramref name="threshold"/>.
    /// </summary>
    private protected Matrix<T> GraphOfOrder(Matrix<T> data, IReadOnlyList<int> order, double threshold)
    {
        var predecessors = Enumerable.Range(0, data.Columns).Select(_ => (IReadOnlyList<int>)Array.Empty<int>()).ToArray();
        for (int position = 0; position < order.Count; position++)
            predecessors[order[position]] = order.Take(position).ToArray();
        var (raw, standardized) = EstimateDirectEffects(data, predecessors);
        return KeepStandardizedEffectsAbove(raw, standardized, threshold);
    }

    /// <summary>The edge threshold of the options, or 0 (keep every edge) when it is not set.</summary>
    private protected static double EdgeThresholdOf(CausalDiscoveryOptions? options)
    {
        double threshold = options?.EdgeThreshold ?? 0;
        if (double.IsNaN(threshold) || double.IsInfinity(threshold) || threshold < 0)
            throw new ArgumentException("EdgeThreshold must be a non-negative finite value.", nameof(options));
        return threshold;
    }

    /// <summary>
    /// <paramref name="raw"/> where the standardized effect has |value| &gt;= <paramref name="threshold"/>,
    /// and 0 elsewhere.
    /// </summary>
    private protected Matrix<T> KeepStandardizedEffectsAbove(Matrix<T> raw, Matrix<T> standardized, double threshold)
    {
        var rawTensor = Tensor<T>.FromMatrix(raw);
        var standardizedTensor = Tensor<T>.FromMatrix(standardized);
        var keep = Engine.TensorGreaterEqual(Engine.TensorAbs(standardizedTensor),
            Engine.TensorFullLike(standardizedTensor, NumOps.FromDouble(threshold)));
        return Engine.TensorWhere(keep, rawTensor, Engine.TensorZerosLike(rawTensor)).ToMatrix();
    }

    /// <summary>
    /// Solves A x = b for a symmetric positive semi-definite A (see <see cref="CausalTensorHelpers.SolveRegularized"/>).
    /// </summary>
    private protected static double[] SolveRegularized(double[,] matrix, double[] rhs)
        => CausalTensorHelpers.SolveRegularized(matrix, rhs);

    /// <summary>
    /// Subtracts the mean from a 1-D tensor.
    /// </summary>
    private protected Tensor<T> CenterVector(Tensor<T> x)
        => Engine.TensorSubtractScalar(x, Engine.TensorMean(x));

    /// <summary>
    /// Gaussian-kernel Nadaraya–Watson fit of <paramref name="response"/> on <paramref name="predictor"/>
    /// (both [n]) with Scott's rule bandwidth h = max(sigma, 1e-10) * n^(-1/5); an entry whose kernel
    /// weights sum to at most 1e-15 is 0.
    /// </summary>
    private protected Tensor<T> NadarayaWatson(Tensor<T> predictor, Tensor<T> response)
    {
        int n = predictor.Length;
        if (n == 0)
            return new Tensor<T>(new[] { 0 });

        T sigma = NumOps.Sqrt(Engine.TensorMean(Engine.TensorSquare(CenterVector(predictor))));
        T minSigma = NumOps.FromDouble(1e-10);
        if (NumOps.LessThan(sigma, minSigma))
            sigma = minSigma;
        T h = NumOps.Multiply(sigma, NumOps.FromDouble(Math.Pow(n, -1.0 / 5.0)));
        T minusHalf = NumOps.FromDouble(-0.5);
        T tiny = NumOps.FromDouble(1e-15);

        // Kernel rows are formed in blocks so the [rows x n] weight matrix stays bounded.
        var column = predictor.Reshape(new[] { n, 1 });
        var row = predictor.Reshape(new[] { 1, n });
        var y = response.Reshape(new[] { n, 1 });
        int block = Math.Max(1, Math.Min(n, (1 << 22) / Math.Max(1, n)));
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < n; start += block)
        {
            int len = Math.Min(block, n - start);
            var xi = Engine.TensorSlice(column, new[] { start, 0 }, new[] { len, 1 });
            var diff = Engine.TensorDivideScalar(Engine.TensorSubtract(
                Engine.TensorBroadcastTo(xi, new[] { len, n }), Engine.TensorBroadcastTo(row, new[] { len, n })), h);
            var kernel = Engine.TensorExp(Engine.TensorMultiplyScalar(Engine.TensorSquare(diff), minusHalf));
            var numerator = Engine.TensorMatMul(kernel, y).Reshape(new[] { len });
            var denominator = Engine.ReduceSum(kernel, new[] { 1 }, false);
            var valid = Engine.TensorGreaterThan(denominator, tiny);
            var safe = Engine.TensorWhere(valid, denominator, Engine.TensorOnesLike(denominator));
            parts.Add(Engine.TensorWhere(valid, Engine.TensorDivide(numerator, safe), Engine.TensorZerosLike(numerator)));
        }

        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 0);
    }
}
