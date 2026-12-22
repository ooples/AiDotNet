using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// NOTEARS Nonlinear — continuous optimization for DAG structure learning with nonlinear (MLP) relationships.
/// </summary>
/// <remarks>
/// <para>
/// Extends the NOTEARS framework to handle nonlinear causal relationships by replacing
/// the linear model X = XW + noise with a nonlinear model X_j = f_j(Pa(X_j)) + noise,
/// where each f_j is parameterized by a small MLP (multi-layer perceptron).
/// </para>
/// <para>
/// <b>Key Differences from Linear NOTEARS:</b>
/// <list type="bullet">
/// <item>Each variable's structural equation is modeled by a 2-layer MLP</item>
/// <item>The adjacency matrix is derived from the input-layer weights: A[i,j] = ||W1_j[:,i]||_2</item>
/// <item>Acyclicity constraint: h(theta) = tr(e^(A∘A)) - d = 0, using the derived adjacency</item>
/// <item>Optimization over MLP parameters theta, not over a weight matrix W directly</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> The linear version assumes each variable is a weighted sum of its parents.
/// The nonlinear version uses small neural networks instead, so it can capture curved or complex
/// relationships between variables. For example, if income depends on age in a U-shaped curve,
/// the nonlinear version can learn that while the linear version cannot.
/// </para>
/// <para>
/// <b>Architecture per variable:</b> Input (d neurons) → Hidden (h neurons, sigmoid) → Output (1 neuron).
/// The "adjacency matrix" is extracted from the input weights: if the weights from variable i to
/// variable j's MLP are small, there's no edge i → j.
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
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Learning Sparse Nonparametric DAGs", "https://proceedings.mlr.press/v108/zheng20a.html", Year = 2020, Authors = "Xun Zheng, Chen Dan, Bryon Aragam, Pradeep Ravikumar, Eric Xing")]
public class NOTEARSNonlinear<T> : ContinuousOptimizationBase<T>
{
    private readonly int _hidden;
    private readonly double _lambda2;
    private readonly double _maxPenalty;
    private readonly int _seed;
    private (int Iterations, double FinalH, double FinalLoss) _lastRun;

    /// <inheritdoc/>
    public override string Name => "NOTEARS Nonlinear";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.WeightDecay;

    /// <summary>
    /// Initializes NOTEARS Nonlinear with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (default 0.01),
    /// <see cref="CausalDiscoveryOptions.WeightDecay"/> (0.01), <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3),
    /// <see cref="CausalDiscoveryOptions.HiddenUnits"/> (10), <see cref="CausalDiscoveryOptions.MaxIterations"/> (100),
    /// <see cref="CausalDiscoveryOptions.AcyclicityTolerance"/> (1e-8), <see cref="CausalDiscoveryOptions.MaxPenalty"/>
    /// (1e16) and <see cref="CausalDiscoveryOptions.Seed"/> for the start values.
    /// </param>
    public NOTEARSNonlinear(CausalDiscoveryOptions? options = null)
    {
        Lambda1 = 0.01;
        ApplyOptions(options);
        if (LossType != "l2") throw new ArgumentException($"{Name} has the loss 'l2' only.", nameof(options));
        _hidden = options?.HiddenUnits ?? 10;
        if (_hidden < 1) throw new ArgumentException($"HiddenUnits must be at least 1; got {_hidden}.", nameof(options));
        _lambda2 = NotearsModel.RidgeOf(options?.WeightDecay, nameof(CausalDiscoveryOptions.WeightDecay));
        _maxPenalty = NotearsModel.MaxPenaltyOf(options);
        _seed = options?.Seed ?? 42;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var x = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var model = new NotearsNetworkModel(x, data.Rows, d, 0, _hidden, RandomHelper.CreateSeededRandom(_seed))
        {
            Lambda1 = Lambda1,
            Lambda2 = _lambda2,
            MaxIterations = MaxIterations,
            Tolerance = HTolerance,
            MaxPenalty = _maxPenalty,
        };
        model.Solve();
        _lastRun = (model.Iterations, model.Acyclicity, model.Loss);
        var norms = new Tensor<T>(ConversionsHelper.FromDoubles<T>(model.WeightNorms(0)), new[] { d, d }).ToMatrix();
        return EnforceAcyclic(ThresholdAndClean(norms, WThreshold));
    }

    /// <summary>
    /// Gets the iteration count and convergence info from the last run.
    /// </summary>
    public (int Iterations, double FinalH, double FinalLoss) GetLastRunInfo() => _lastRun;
}
