using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// CAM-UV — Causal Additive Model with Unobserved Variables.
/// </summary>
/// <remarks>
/// <para>
/// CAM-UV extends CAM to handle latent (unobserved) confounders. It discovers the causal
/// structure among observed variables even when some common causes are hidden. The algorithm:
/// <list type="number">
/// <item>Regresses each variable on the others with an additive model (a cubic regression spline per
/// predictor) and tests whether the residual is independent of every regressor with the HSIC test
/// (Gretton et al. 2008, Bonferroni-corrected). The variable whose residual is most clearly independent
/// is a sink; it is removed and the step repeats, giving a causal order.</item>
/// <item>If no remaining variable has an independent residual at the significance level, the remaining
/// variables cannot be ordered: dependent pairs among them are marked with edges in both directions
/// (suspected latent confounding).</item>
/// <item>Each ordered variable keeps as parents only the predecessors it needs: a predecessor is dropped
/// when the residual of the regression without it is still independent of all predecessors.</item>
/// </list>
/// Edge weights are |corr|; edges with |corr| below the edge threshold are dropped.
/// </para>
/// <para>
/// <b>For Beginners:</b> Sometimes two variables appear related not because one causes the
/// other, but because a hidden third variable causes both. CAM-UV detects these situations
/// by checking: if neither direction X→Y nor Y→X fits cleanly, there might be a hidden
/// common cause. It marks such pairs as "confounded" rather than forcing a causal direction.
/// </para>
/// <para>Reference: Maeda and Shimizu (2021), "Causal Additive Models with Unobserved Variables".</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
// Citation URL corrected. arXiv 2005.09042 is "BLAZE: Blazing Fast Privacy-Preserving Machine
// Learning", unrelated. This paper is UAI 2021 (PMLR v161, pp. 97-106); the title and authors were
// already right, so the canonical proceedings URL replaces the invented preprint id. (A related
// extended treatment exists as arXiv 2106.02234 under a different title, "Discovery of Causal Additive
// Models in the Presence of Unobserved Variables" — deliberately not used here, since the recorded
// title matches the UAI paper exactly.)
[ResearchPaper("Causal Additive Models with Unobserved Variables",
    "https://proceedings.mlr.press/v161/maeda21a.html",
    Year = 2021,
    Authors = "Takashi Nicholas Maeda, Shohei Shimizu")]
public class CAMUVAlgorithm<T> : FunctionalBase<T>
{
    /// <summary>
    /// Default significance level of the HSIC independence tests (causal-learn CAM-UV's alpha = 0.01).
    /// </summary>
    private const double DefaultSignificanceLevel = 0.01;

    /// <summary>
    /// Largest number of rows the HSIC tests use; longer data is subsampled without replacement so each
    /// kernel matrix stays at most 1000 x 1000. The regressions always use every row.
    /// </summary>
    private const int MaxTestSamples = 1000;

    /// <summary>
    /// Fewest rows the HSIC gamma test supports: its variance factor (m-4)(m-5) / (m(m-1)(m-2)(m-3)) is
    /// only positive from m = 6 on (the same prerequisite TiMINo enforces).
    /// </summary>
    private const int MinimumTestSamples = 6;

    /// <summary>Seed of the first row subsample drawn for the HSIC tests.</summary>
    private const int SubsampleSeed = 20210727;

    /// <summary>Subsamples tried before the HSIC tests fall back to every row.</summary>
    private const int SubsampleAttempts = 5;

    /// <summary>
    /// Variance added to each spline feature before it is scaled to unit variance, so a feature that is
    /// constant on the data (for example a hinge beyond the largest value) is divided by a positive
    /// number instead of zero. Separate from the ridge of the least-squares solve.
    /// </summary>
    private const double FeatureVarianceFloor = 1e-12;

    /// <summary>Mean square below which a centered column counts as constant.</summary>
    private const double ConstantMeanSquare = 1e-24;

    /// <summary>Interior knots of each predictor's cubic regression spline, as quantiles.</summary>
    private static readonly double[] KnotQuantiles = [0.1, 0.3, 0.5, 0.7, 0.9];

    private readonly double _threshold = 0.1;
    private readonly double _alpha = DefaultSignificanceLevel;

    /// <inheritdoc/>
    public override string Name => "CAM-UV";

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => true;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    public CAMUVAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        if (options?.EdgeThreshold.HasValue == true)
            _threshold = Math.Max(0, options.EdgeThreshold.Value);
        if (options?.SignificanceLevel is double alpha)
        {
            if (double.IsNaN(alpha) || alpha <= 0 || alpha >= 1)
                throw new ArgumentOutOfRangeException(nameof(options), "SignificanceLevel must be in (0, 1).");
            _alpha = alpha;
        }
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows;
        int d = data.Columns;
        if (n < MinimumTestSamples)
            throw new ArgumentException(
                $"CAM-UV needs at least {MinimumTestSamples} samples for its HSIC tests, got {n}.", nameof(data));
        var standardized = Tensor<T>.FromMatrix(StandardizeData(data));

        // Rows used by the HSIC tests: all of them, or MaxTestSamples drawn without replacement (fixed
        // seeds, so the result is deterministic). A draw in which a column that varies on the full data
        // is constant would make that column look independent of everything, so such a draw is replaced
        // by the next seed, and after SubsampleAttempts failures every row is used.
        var fullyVarying = new bool[d];
        for (int c = 0; c < d; c++)
            fullyVarying[c] = Varies(Engine.TensorSliceAxis(standardized, 1, c));

        Tensor<int>? testIndex = null;
        GaussianKernel[]? kernels = null;
        if (n > MaxTestSamples)
        {
            for (int attempt = 0; attempt < SubsampleAttempts && kernels is null; attempt++)
            {
                var candidateIndex = SampleRows(n, MaxTestSamples, SubsampleSeed + attempt);
                var candidateKernels = BuildColumnKernels(standardized, candidateIndex, d);
                if (Enumerable.Range(0, d).All(c => !fullyVarying[c] || candidateKernels[c].Centered is not null))
                {
                    testIndex = candidateIndex;
                    kernels = candidateKernels;
                }
            }
        }

        if (testIndex is null || kernels is null)
        {
            testIndex = AllRows(n);
            kernels = BuildColumnKernels(standardized, testIndex, d);
        }

        var rowsForTests = testIndex;
        var columnKernels = kernels;

        // The Bonferroni-corrected p-value, not capped at 1: the sink is the candidate with the largest value (the
        // reference's _get_child compares raw p-values), and a cap makes every clearly independent residual tie at 1,
        // so the column order chose the sink.
        double IndependencePValue(int target, IReadOnlyList<int> predictors, IReadOnlyList<int> tested)
        {
            if (tested.Count == 0) return 1.0;
            var residual = AdditiveResidual(standardized, target, predictors);
            var residualKernel = BuildGaussianKernel(Engine.TensorIndexSelect(residual, rowsForTests, 0));
            // A residual that varies on the full data but is constant on the test rows carries no
            // evidence of independence: report dependence rather than a p-value of 1.
            if (residualKernel.Centered is null && Varies(residual)) return 0.0;
            double smallest = 1.0;
            foreach (int c in tested)
                smallest = Math.Min(smallest, HsicGammaTest(residualKernel, columnKernels[c]).PValue);
            return smallest * tested.Count;
        }

        // Phase 1: causal order by repeatedly removing the sink.
        var unresolved = Enumerable.Range(0, d).ToList();
        var sinks = new List<int>();
        while (unresolved.Count > 1)
        {
            int bestSink = -1;
            double bestP = -1;
            foreach (int candidate in unresolved)
            {
                var others = unresolved.Where(v => v != candidate).ToArray();
                double p = IndependencePValue(candidate, others, others);
                if (p > bestP)
                {
                    bestP = p;
                    bestSink = candidate;
                }
            }

            // No variable has independent residuals: the rest cannot be ordered (latent confounding).
            if (bestSink < 0 || bestP < _alpha) break;
            sinks.Add(bestSink);
            unresolved.Remove(bestSink);
        }

        sinks.Reverse();
        var correlations = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(ComputeAbsoluteCorrelationMatrix(data)));
        var edges = new Dictionary<int, double>();

        // Phase 2: parents of each ordered variable, pruned from all its predecessors.
        for (int position = 0; position < sinks.Count; position++)
        {
            int target = sinks[position];
            var predecessors = unresolved.Concat(sinks.Take(position)).ToArray();
            var parents = predecessors.OrderBy(p => correlations[p * d + target]).ToList();
            foreach (int candidate in parents.ToArray())
            {
                var reduced = parents.Where(p => p != candidate).ToArray();
                if (IndependencePValue(target, reduced, predecessors) > _alpha)
                    parents.Remove(candidate);
            }

            foreach (int parent in parents)
                edges[parent * d + target] = correlations[parent * d + target];
        }

        // Unordered variables: dependent pairs are marked in both directions (suspected confounding).
        if (unresolved.Count > 1)
        {
            for (int a = 0; a < unresolved.Count; a++)
            {
                for (int b = a + 1; b < unresolved.Count; b++)
                {
                    int i = unresolved[a], j = unresolved[b];
                    if (HsicGammaTest(columnKernels[i], columnKernels[j]).PValue >= _alpha) continue;
                    edges[i * d + j] = correlations[i * d + j];
                    edges[j * d + i] = correlations[i * d + j];
                }
            }
        }

        // Ordered edges are directed (parent -> target); a confounded pair is bidirected (Arrow at both ends:
        // a latent common cause), which makes the graph an ADMG.
        var weights = new double[d * d];
        var marks = new EdgeEndpoint[d, d];
        foreach (var edge in edges)
        {
            if (edge.Value < _threshold) continue;
            weights[edge.Key] = edge.Value;
            int from = edge.Key / d, to = edge.Key % d;
            marks[from, to] = EdgeEndpoint.Arrow;
            if (marks[to, from] == EdgeEndpoint.None) marks[to, from] = EdgeEndpoint.Tail;
        }
        DiscoveredEdgeMarks = marks;
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
    }

    /// <summary>Whether the 1-D <paramref name="x"/> is not constant.</summary>
    private bool Varies(Tensor<T> x)
    {
        var centered = Engine.TensorSubtractScalar(x, Engine.TensorMean(x));
        return NumOps.ToDouble(Engine.TensorMean(Engine.TensorSquare(centered))) > ConstantMeanSquare;
    }

    private static Tensor<int> AllRows(int n) => new Tensor<int>(Enumerable.Range(0, n).ToArray(), new[] { n });

    /// <summary><paramref name="m"/> distinct rows of <paramref name="n"/>, ascending (partial Fisher-Yates).</summary>
    private static Tensor<int> SampleRows(int n, int m, int seed)
    {
        var random = new Random(seed);
        var rows = Enumerable.Range(0, n).ToArray();
        for (int k = 0; k < m; k++)
        {
            int swap = k + random.Next(n - k);
            (rows[k], rows[swap]) = (rows[swap], rows[k]);
        }
        var chosen = rows.Take(m).OrderBy(r => r).ToArray();
        return new Tensor<int>(chosen, new[] { m });
    }

    private GaussianKernel[] BuildColumnKernels(Tensor<T> data, Tensor<int> rows, int d)
    {
        var kernels = new GaussianKernel[d];
        for (int c = 0; c < d; c++)
            kernels[c] = BuildGaussianKernel(Engine.TensorIndexSelect(Engine.TensorSliceAxis(data, 1, c), rows, 0));
        return kernels;
    }

    /// <summary>
    /// Residual of the additive-model fit of <paramref name="target"/> on <paramref name="predictors"/>:
    /// least squares on, per predictor x, the cubic regression-spline basis x, x², x³ and (x - κ)₊³ at the
    /// <see cref="KnotQuantiles"/> of x (a GAM with fixed knots). [n] tensor, centered.
    /// </summary>
    private Tensor<T> AdditiveResidual(Tensor<T> data, int target, IReadOnlyList<int> predictors)
    {
        int n = data.Shape[0];
        var y = Engine.TensorSliceAxis(data, 1, target);
        var yCentered = Engine.TensorSubtractScalar(y, Engine.TensorMean(y));
        if (predictors.Count == 0) return yCentered;

        var features = new List<Tensor<T>>();
        foreach (int p in predictors)
        {
            var x = Engine.TensorSliceAxis(data, 1, p);
            var x2 = Engine.TensorSquare(x);
            features.Add(x);
            features.Add(x2);
            features.Add(Engine.TensorMultiply(x2, x));

            var (sorted, _) = Engine.TensorSort(x, 0, false);
            var sortedValues = sorted.ToArray();
            foreach (double q in KnotQuantiles)
            {
                T knot = sortedValues[Math.Min(n - 1, (int)Math.Floor(q * (n - 1)))];
                var hinge = Engine.TensorMax(Engine.TensorSubtractScalar(x, knot), NumOps.Zero);
                features.Add(Engine.TensorMultiply(Engine.TensorSquare(hinge), hinge));
            }
        }

        int f = features.Count;
        var design = Engine.TensorConcatenate(features.Select(t => t.Reshape(new[] { n, 1 })).ToArray(), 1);
        var centered = CenterColumns(design);
        var spread = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 0 }, true), NumOps.FromDouble(FeatureVarianceFloor)));
        var scaled = Engine.TensorDivide(centered, Engine.TensorBroadcastTo(spread, new[] { n, f }));

        var gram = CausalTensorHelpers.ToDoubles(Engine.TensorMatMul(Engine.TensorTranspose(scaled), scaled));
        var cross = CausalTensorHelpers.ToDoubles(
            Engine.TensorMatMul(Engine.TensorTranspose(scaled), yCentered.Reshape(new[] { n, 1 })));
        var gramMatrix = new double[f, f];
        for (int a = 0; a < f; a++)
            for (int b = 0; b < f; b++)
                gramMatrix[a, b] = gram[a * f + b];
        var beta = SolveRegularized(gramMatrix, cross);

        var betaTensor = new Tensor<T>(ConversionsHelper.FromDoubles<T>(beta), new[] { f, 1 });
        return Engine.TensorSubtract(yCentered, Engine.TensorMatMul(scaled, betaTensor).Reshape(new[] { n }));
    }
}
