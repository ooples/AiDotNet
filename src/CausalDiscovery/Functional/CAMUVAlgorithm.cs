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
    /// Largest number of rows the HSIC tests use; longer data is subsampled at an even stride so each
    /// kernel matrix stays at most 1000 x 1000. The regressions always use every row.
    /// </summary>
    private const int MaxTestSamples = 1000;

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
        var standardized = Tensor<T>.FromMatrix(StandardizeData(data));

        // Rows used by the HSIC tests: all of them, or an even-stride subsample of MaxTestSamples.
        int m = Math.Min(n, MaxTestSamples);
        var testRows = new int[m];
        for (int k = 0; k < m; k++) testRows[k] = (int)((long)k * n / m);
        var testIndex = new Tensor<int>(testRows, new[] { m });
        var kernels = new GaussianKernel[d];
        for (int c = 0; c < d; c++)
            kernels[c] = BuildGaussianKernel(Engine.TensorIndexSelect(Engine.TensorSliceAxis(standardized, 1, c), testIndex, 0));

        double IndependencePValue(int target, IReadOnlyList<int> predictors, IReadOnlyList<int> tested)
        {
            if (tested.Count == 0) return 1.0;
            var residual = AdditiveResidual(standardized, target, predictors);
            var residualKernel = BuildGaussianKernel(Engine.TensorIndexSelect(residual, testIndex, 0));
            double smallest = 1.0;
            foreach (int c in tested)
                smallest = Math.Min(smallest, HsicGammaTest(residualKernel, kernels[c]).PValue);
            return Math.Min(1.0, smallest * tested.Count);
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
                    if (HsicGammaTest(kernels[i], kernels[j]).PValue >= _alpha) continue;
                    edges[i * d + j] = correlations[i * d + j];
                    edges[j * d + i] = correlations[i * d + j];
                }
            }
        }

        var weights = new double[d * d];
        foreach (var edge in edges)
            if (edge.Value >= _threshold) weights[edge.Key] = edge.Value;
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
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
            Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 0 }, true), NumOps.FromDouble(1e-12)));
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
