using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// NOTEARS Sobolev — continuous optimization for DAG structure learning with sums of smooth functions.
/// </summary>
/// <remarks>
/// <para>
/// Every variable is modelled as a sum of one function per other variable, X_j = sum_i f_ij(X_i) + noise. Each f_ij is a
/// combination of the first K functions of a basis of a Sobolev space, m_k sin(x / m_k) with m_k = 2 / ((2k + 1) pi). The
/// weight of the edge from i to j is the norm of the K coefficients of f_ij, and the acyclicity constraint is
/// h(A) = tr(exp(A)) - d on the squares of these norms.
/// </para>
/// <para>
/// The search starts from zero, so it has no random part. The method does not centre or rescale the data, because the authors'
/// code does not: the basis functions vary fastest near zero, so data far from zero should be standardized first.
/// </para>
/// <para>
/// <b>For Beginners:</b> NOTEARS Nonlinear uses a small neural network for each variable. This method instead adds up one
/// smooth curve per cause. It cannot express that two causes act together (as in a product), but it is faster and always
/// gives the same answer for the same data.
/// </para>
/// <para>
/// Reference: Zheng et al. (2020), "Learning Sparse Nonparametric DAGs", AISTATS.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Learning Sparse Nonparametric DAGs", "https://proceedings.mlr.press/v108/zheng20a.html", Year = 2020, Authors = "Xun Zheng, Chen Dan, Bryon Aragam, Pradeep Ravikumar, Eric Xing")]
public class NOTEARSSobolev<T> : ContinuousOptimizationBase<T>
{
    private readonly int _basisFunctions;
    private readonly double _lambda2;
    private readonly double _maxPenalty;

    /// <inheritdoc/>
    public override string Name => "NOTEARS Sobolev";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    /// <summary>
    /// Initializes NOTEARS Sobolev with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (default 0.01),
    /// <see cref="CausalDiscoveryOptions.SobolevWeight"/> (0.01), the weight of the mean square of the fitted functions,
    /// <see cref="CausalDiscoveryOptions.HiddenUnits"/> (10), the number of basis functions per cause,
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3), <see cref="CausalDiscoveryOptions.MaxIterations"/> (100),
    /// <see cref="CausalDiscoveryOptions.AcyclicityTolerance"/> (1e-8) and
    /// <see cref="CausalDiscoveryOptions.MaxPenalty"/> (1e16).
    /// </param>
    public NOTEARSSobolev(CausalDiscoveryOptions? options = null)
    {
        Lambda1 = 0.01;
        ApplyOptions(options);
        if (LossType != "l2") throw new ArgumentException($"{Name} has the loss 'l2' only.", nameof(options));
        _basisFunctions = options?.HiddenUnits ?? 10;
        if (_basisFunctions < 1)
            throw new ArgumentException($"HiddenUnits must be at least 1; got {_basisFunctions}.", nameof(options));
        _lambda2 = NotearsModel.RidgeOf(options?.SobolevWeight, nameof(CausalDiscoveryOptions.SobolevWeight));
        _maxPenalty = NotearsModel.MaxPenaltyOf(options);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var x = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var model = new NotearsAdditiveModel(x, data.Rows, d, _basisFunctions)
        {
            Lambda1 = Lambda1,
            Lambda2 = _lambda2,
            MaxIterations = MaxIterations,
            Tolerance = HTolerance,
            MaxPenalty = _maxPenalty,
        };
        model.Solve();
        var norms = new Tensor<T>(ConversionsHelper.FromDoubles<T>(model.WeightNorms()), new[] { d, d }).ToMatrix();
        return EnforceAcyclic(ThresholdAndClean(norms, WThreshold));
    }
}
