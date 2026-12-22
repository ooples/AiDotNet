using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// DAGMA Linear — DAG learning via M-matrices and a log-determinant acyclicity characterization.
/// </summary>
/// <remarks>
/// <para>
/// DAGMA replaces the NOTEARS matrix exponential constraint with a log-determinant constraint:
/// h(W, s) = -log det(sI - W∘W) + d*log(s), which has better gradient behavior and is ~10x faster.
/// </para>
/// <para>
/// <b>Optimization:</b> Uses a central path / barrier method instead of augmented Lagrangian.
/// At each outer iteration, the domain parameter s decreases, tightening the DAG constraint.
/// Inner optimization uses gradient descent with Adam optimizer.
/// </para>
/// <para>
/// <b>For Beginners:</b> DAGMA does the same thing as NOTEARS (finding causal relationships)
/// but uses a different math trick that's faster and more numerically stable. Instead of
/// using the matrix exponential, it uses the log-determinant, which has nicer gradients
/// and converges faster — especially for larger problems.
/// </para>
/// <para>
/// <b>Default hyperparameters (from original paper):</b>
/// lambda1 = 0.03, T = 5, mu_init = 1.0, mu_factor = 0.1,
/// s = [1.0, 0.9, 0.8, 0.7, 0.6], lr = 0.0003, w_threshold = 0.3
/// </para>
/// <para>
/// Reference: Bello et al. (2022), "DAGMA: Learning DAGs via M-matrices and a Log-Determinant
/// Acyclicity Characterization", NeurIPS.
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
[ResearchPaper("DAGMA: Learning DAGs via M-matrices and a Log-Determinant Acyclicity Characterization", "https://proceedings.neurips.cc/paper_files/paper/2022/hash/2e6a3b0e4e43db1cbba0c5e5b7ee8a41-Abstract-Conference.html", Year = 2022, Authors = "Kevin Bello, Bryon Aragam, Pradeep Ravikumar")]
public class DAGMALinear<T> : ContinuousOptimizationBase<T>
{
    private readonly double _learningRate;
    private readonly int? _iterationCap;
    private readonly EdgeKnowledge _knowledge;
    private (int Iterations, double FinalH, double FinalLoss) _lastRun;

    /// <inheritdoc/>
    public override string Name => "DAGMA Linear";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.RequiredEdges | MethodSpecificOptions.ForbiddenEdges;

    /// <summary>
    /// Initializes DAGMA Linear with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (default 0.03),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3), <see cref="CausalDiscoveryOptions.LearningRate"/>
    /// (0.0003), <see cref="CausalDiscoveryOptions.LossType"/> ("l2", or "logistic" for 0/1 data),
    /// <see cref="CausalDiscoveryOptions.RequiredEdges"/> and <see cref="CausalDiscoveryOptions.ForbiddenEdges"/> (none),
    /// and <see cref="CausalDiscoveryOptions.MaxIterations"/>, which caps the steps of each of the five stages (30,000 in
    /// the first four and 60,000 in the last).
    /// </param>
    public DAGMALinear(CausalDiscoveryOptions? options = null)
    {
        Lambda1 = 0.03;
        ApplyOptions(options);
        if (LossType == "poisson")
            throw new ArgumentException($"{Name} has the losses 'l2' and 'logistic' only.", nameof(options));

        _learningRate = options?.LearningRate ?? 0.0003;
        if (double.IsNaN(_learningRate) || double.IsInfinity(_learningRate) || _learningRate <= 0)
            throw new ArgumentException("LearningRate must be a positive finite value.", nameof(options));
        _iterationCap = options?.MaxIterations;
        _knowledge = new EdgeKnowledge(options?.RequiredEdges, options?.ForbiddenEdges);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows, d = data.Columns;
        _knowledge.CheckVariables(d);
        bool logistic = LossType == "logistic";
        var values = new double[n * d];
        for (int j = 0; j < d; j++)
        {
            double mean = 0;
            for (int i = 0; i < n; i++)
            {
                double value = NumOps.ToDouble(data[i, j]);
                if (logistic && value != 0 && value != 1)
                    throw new ArgumentException("The logistic loss needs data of zeros and ones.", nameof(data));
                values[(i * d) + j] = value;
                mean += value / n;
            }

            for (int i = 0; i < n && !logistic; i++) values[(i * d) + j] -= mean;
        }

        var solver = new DagmaLinearSolver(values, n, d, logistic)
        {
            Lambda1 = Lambda1,
            LearningRate = _learningRate,
            MaxIterations = _iterationCap,
            Included = _knowledge.Required,
            Excluded = _knowledge.Forbidden,
        };
        var weights = new Tensor<T>(ConversionsHelper.FromDoubles<T>(solver.Solve()), new[] { d, d }).ToMatrix();
        _lastRun = (solver.Iterations, solver.Acyclicity, solver.Loss);

        // Thresholding makes the graph acyclic when the run converged. EnforceAcyclic guarantees it otherwise.
        return EnforceAcyclic(ThresholdAndClean(weights, WThreshold));
    }

    /// <summary>
    /// Gets the iteration count and convergence info from the last run.
    /// </summary>
    public (int Iterations, double FinalH, double FinalLoss) GetLastRunInfo() => _lastRun;
}
