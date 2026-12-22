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
/// (the one with the most independent residuals, scored with a <see cref="LingamMeasure"/>) and removes its effect.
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
/// The result is that of <c>DirectLiNGAM</c> in the Python package lingam with its defaults.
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
    private readonly double _threshold;
    private readonly LingamMeasure _measure;
    private readonly PathKnowledge? _paths;

    /// <inheritdoc/>
    public override string Name => "DirectLiNGAM";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes DirectLiNGAM with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used here: <see cref="CausalDiscoveryOptions.EdgeThreshold"/>, compared with effects between standardized
    /// variables (default 0: every edge that the adaptive lasso selects is kept),
    /// <see cref="CausalDiscoveryOptions.LingamMeasure"/> (default PairwiseLikelihood),
    /// <see cref="CausalDiscoveryOptions.RequiredPaths"/>, <see cref="CausalDiscoveryOptions.ForbiddenPaths"/> (default
    /// none) and <see cref="CausalDiscoveryOptions.ApplyPathsSoftly"/> (default false).
    /// </param>
    public DirectLiNGAMAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        _threshold = EdgeThresholdOf(options);
        _measure = options?.LingamMeasure ?? LingamMeasure.PairwiseLikelihood;
        if (!Enum.IsDefined(typeof(LingamMeasure), _measure))
            throw new ArgumentException($"There is no LingamMeasure {_measure}.", nameof(options));
        if (options?.RequiredPaths is not null || options?.ForbiddenPaths is not null)
            _paths = new PathKnowledge(options.RequiredPaths, options.ForbiddenPaths, options.ApplyPathsSoftly ?? false);
    }

    /// <inheritdoc/>
    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.LingamMeasure | MethodSpecificOptions.RequiredPaths
            | MethodSpecificOptions.ForbiddenPaths | MethodSpecificOptions.ApplyPathsSoftly;

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        _paths?.CheckVariables(data.Columns);
        double[] values = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        int[] order = LingamSolver.DirectOrder(values, data.Rows, data.Columns, _measure, _paths);
        return GraphOfOrder(data, order, _threshold, _paths);
    }
}
