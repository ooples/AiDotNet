using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// DirectLiNGAM — direct method for LiNGAM without ICA.
/// </summary>
/// <remarks>
/// <para>
/// DirectLiNGAM avoids the ICA step entirely and instead uses a direct regression-based
/// approach to identify the causal ordering. It iteratively finds the "root" variable
/// (the one with the most independent residuals, scored with the pairwise likelihood-ratio measure of
/// Hyvarinen and Smith 2013) and removes its effect.
/// </para>
/// <para>
/// <b>Algorithm:</b>
/// <list type="number">
/// <item>Find the variable with minimum dependence on others (root cause)</item>
/// <item>Regress out the root's effect from all remaining variables</item>
/// <item>Repeat on the residuals until all variables are ordered</item>
/// <item>Estimate connection strengths by regressing each variable on all its predecessors in the
/// causal order (OLS with adaptive-lasso pruning), in the scale of the input data</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> DirectLiNGAM finds causal structure step by step. First, it finds
/// the variable that seems to cause others but isn't caused by anything (the "root").
/// Then it removes that variable's influence and repeats. This gives a causal ordering
/// from which the full structure follows naturally.
/// </para>
/// <para>
/// Reference: Shimizu et al. (2011), "DirectLiNGAM: A Direct Method for Learning a
/// Linear Non-Gaussian Structural Equation Model", JMLR.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("DirectLiNGAM: A Direct Method for Learning a Linear Non-Gaussian Structural Equation Model", "https://jmlr.org/papers/v12/shimizu11a.html", Year = 2011, Authors = "Shohei Shimizu, Takanori Inazumi, Yasuhiro Sogawa, Aapo Hyvarinen, Yoshinobu Kawahara, Takashi Washio, Patrik O. Hoyer, Kenneth Bollen")]
public class DirectLiNGAMAlgorithm<T> : FunctionalBase<T>
{
    /// <summary>
    /// Centered sum of squares at or below which a regressor has no variation and its coefficient is 0,
    /// in both the root-residualization and the final regression stage.
    /// </summary>
    private const double VarianceFloor = 1e-10;

    private double _threshold = 0.1;

    /// <summary>
    /// The structural coefficients from the most recent run, BEFORE the edge threshold is applied.
    /// Null until <c>DiscoverStructure</c> has run.
    /// </summary>
    /// <remarks>
    /// The returned graph is the thresholded view, which is the right thing to report. But an
    /// algorithm that does ALGEBRA with B_0 -- VARLiNGAM forms (I - B_0) M_tau -- needs the real
    /// signed values: treating every sub-threshold coefficient as an exact zero biases the product.
    /// Internal because it is a detail of that collaboration, not public API.
    /// </remarks>
    internal Matrix<T>? RawCoefficients { get; private set; }


    /// <inheritdoc/>
    public override string Name => "DirectLiNGAM";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes DirectLiNGAM with optional configuration.
    /// </summary>
    public DirectLiNGAMAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        if (options?.EdgeThreshold.HasValue == true) _threshold = options.EdgeThreshold.Value;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows;
        int d = data.Columns;

        var remaining = Enumerable.Range(0, d).ToList();
        T varianceFloor = NumOps.FromDouble(VarianceFloor);
        var causalOrder = new List<int>();
        // The ordering is scale invariant, so each column is divided by its largest absolute value first:
        // large finite inputs then cannot overflow the squared deviations (a zero column stays zero).
        var input = Tensor<T>.FromMatrix(data);
        var columnMax = Engine.TensorBroadcastTo(
            Engine.ReduceMax(Engine.TensorAbs(input), new[] { 0 }, true), new[] { n, d });
        var safeMax = Engine.TensorWhere(Engine.TensorGreaterThan(columnMax, NumOps.Zero), columnMax,
            Engine.TensorOnesLike(columnMax));
        var currentData = Engine.TensorDivide(input, safeMax);

        // Iteratively find the exogenous variable and regress it out (Shimizu et al. 2011, Algorithm 1).
        while (remaining.Count > 0)
        {
            // Root selection with the pairwise likelihood-ratio measure of Hyvarinen and Smith (2013),
            // the default of the lingam / causal-learn DirectLiNGAM: for each candidate i, sum over the
            // other remaining j of min(0, R(i, j))^2, where R(i, j) > 0 is evidence for i -> j. The
            // exogenous variable has no evidence of being an effect, so it minimizes the sum.
            int root = remaining[0];
            if (remaining.Count > 1)
            {
                double minEvidence = double.MaxValue;
                foreach (int candidate in remaining)
                {
                    var (effectEvidence, _) = DirectionEvidence(currentData, candidate, remaining);
                    if (effectEvidence < minEvidence)
                    {
                        minEvidence = effectEvidence;
                        root = candidate;
                    }
                }
            }

            causalOrder.Add(root);
            remaining.Remove(root);

            // Regress out root from remaining variables
            if (remaining.Count > 0)
            {
                // Every remaining column is replaced by its residual after regressing on the root
                // (the centered RegressOut residual, for all columns at once).
                var centered = CenterColumns(currentData);
                var rootCentered = Engine.TensorSliceAxis(centered, 1, root).Reshape(new[] { n, 1 });
                // beta = sxy / sxx, or 0 when the root has no variation (sxx <= 1e-10)
                var sxx = Engine.TensorBroadcastTo(Engine.ReduceSum(Engine.TensorSquare(rootCentered), new[] { 0 }, true), new[] { 1, centered.Shape[1] });
                var sxy = Engine.TensorMatMul(Engine.TensorTranspose(rootCentered), centered);
                var beta = Engine.TensorWhere(Engine.TensorGreaterThan(sxx, varianceFloor),
                    Engine.TensorDivide(sxy, sxx), Engine.TensorZerosLike(sxy));
                var residuals = Engine.TensorSubtract(centered, Engine.TensorMatMul(rootCentered, beta));

                var remainingIndex = new Tensor<int>(remaining.ToArray(), new[] { remaining.Count });
                var replace = Engine.TensorScatter(new Tensor<T>(new[] { d }), remainingIndex,
                    Engine.TensorOnesLike(new Tensor<T>(new[] { remaining.Count })), 0).Reshape(new[] { 1, d });
                currentData = Engine.TensorWhere(Engine.TensorBroadcastTo(replace, new[] { n, d }), residuals, currentData);
            }
        }

        // Connection strengths: each variable regressed on ALL its predecessors in the causal order jointly,
        // with adaptive-lasso pruning, in the scale of the input data (Shimizu et al. 2011, Section 3.3).
        // The UNTHRESHOLDED coefficients are kept alongside the thresholded graph. VARLiNGAM forms
        // (I - B_0) M_tau from B_0, and a matrix operation on a thresholded matrix biases its result:
        // every coefficient below the edge threshold is treated as an exact zero rather than as the
        // small value it is. Thresholding belongs to the reported GRAPH, not to the algebra.
        var predecessors = new IReadOnlyList<int>[d];
        for (int position = 0; position < d; position++)
            predecessors[causalOrder[position]] = causalOrder.Take(position).ToArray();
        // The edge threshold is compared with STANDARDIZED effects, so the graph does not depend on the
        // units of the input; the retained edges and RawCoefficients are in the input's units.
        var (raw, standardizedEffects) = EstimateDirectEffects(data, predecessors);
        RawCoefficients = raw;
        return KeepStandardizedEffectsAbove(raw, standardizedEffects, _threshold);
    }
}
