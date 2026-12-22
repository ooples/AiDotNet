using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// GOLEM — Gradient-based Optimization with Likelihood for structure learning of linear DAGs.
/// </summary>
/// <remarks>
/// <para>
/// GOLEM uses a likelihood-based score function with a soft DAG penalty. Unlike NOTEARS which
/// uses a hard acyclicity constraint via augmented Lagrangian, GOLEM optimizes a penalized
/// likelihood objective directly, avoiding the expensive inner-outer loop structure.
/// </para>
/// <para>
/// <b>Two variants:</b>
/// <list type="bullet">
/// <item><b>GOLEM-EV (Equal Variance):</b> Assumes equal noise variance across all variables.
/// Score = d/2 * log(||X - XW||²_F) - log|det(I - W)| + lambda1*||W||_1 + lambda2*h(W)</item>
/// <item><b>GOLEM-NV (Non-equal Variance):</b> Allows different noise variances.
/// Score = 1/2 * sum_j log(||X_j - XW_j||²) - log|det(I - W)| + lambda1*||W||_1 + lambda2*h(W)</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> GOLEM is an alternative to NOTEARS that's simpler to implement and
/// can be more efficient. Instead of using a special "acyclicity constraint," it bakes the
/// constraint into the objective function itself. It directly measures how likely the data is
/// given a particular causal graph, plus a penalty for cycles.
/// </para>
/// <para>
/// <b>Key advantage:</b> Single-loop optimization (no inner/outer loops), uses standard
/// gradient descent optimizers (Adam), and the log-determinant term naturally penalizes cycles.
/// </para>
/// <para>
/// Reference: Ng et al. (2020), "On the Role of Sparsity and DAG Constraints for Learning
/// Linear DAGs", NeurIPS.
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
[ResearchPaper("On the Role of Sparsity and DAG Constraints for Learning Linear DAGs", "https://proceedings.neurips.cc/paper/2020/hash/d04d42cdf14579cd294e5079e0745411-Abstract.html", Year = 2020, Authors = "Ignavier Ng, AmirEmad Ghassami, Kun Zhang")]
public class GOLEMAlgorithm<T> : ContinuousOptimizationBase<T>
{
    private const double SparsityEqualVariance = 2e-2;
    private const double SparsityUnequalVariance = 2e-3;

    private readonly bool _equalVariance;
    private readonly double _learningRate;
    private (int Iterations, double FinalH, double FinalLoss) _lastRun;

    /// <inheritdoc/>
    public override string Name => "GOLEM";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes GOLEM with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (default 0.02 with equal variances, 0.002 without),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3), <see cref="CausalDiscoveryOptions.LearningRate"/> (0.001)
    /// and <see cref="CausalDiscoveryOptions.MaxIterations"/> (100,000), the number of steps of each search.
    /// </param>
    /// <param name="equalVariance">
    /// Whether all noise terms have the same variance (GOLEM-EV). Without it (GOLEM-NV) the score has many local optima, so
    /// the search starts from the result of GOLEM-EV with its own default penalty, as the authors do.
    /// </param>
    public GOLEMAlgorithm(CausalDiscoveryOptions? options = null, bool equalVariance = true)
    {
        Lambda1 = equalVariance ? SparsityEqualVariance : SparsityUnequalVariance;
        MaxIterations = 100000;
        ApplyOptions(options);
        if (LossType != "l2") throw new ArgumentException($"{Name} has a Gaussian likelihood only.", nameof(options));
        _learningRate = options?.LearningRate ?? 1e-3;
        if (!(_learningRate > 0) || double.IsInfinity(_learningRate))
            throw new ArgumentException("LearningRate must be a positive finite value.", nameof(options));
        _equalVariance = equalVariance;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var centred = CenterColumns(Tensor<T>.FromMatrix(data)).Cast<double>();
        var moments = AiDotNetEngine.Current.TensorMatMul(AiDotNetEngine.Current.TensorTranspose(centred), centred);
        var solver = new GolemSolver(CausalTensorHelpers.ToDoubles(moments), d) { LearningRate = _learningRate };
        var weights = new double[d * d];
        double score = solver.Minimize(weights, true, _equalVariance ? Lambda1 : SparsityEqualVariance, MaxIterations);
        if (!_equalVariance) score = solver.Minimize(weights, false, Lambda1, MaxIterations);
        if (double.IsNaN(score) || double.IsInfinity(score))
            throw new InvalidOperationException("The likelihood of GOLEM has no maximum: a variable is constant or an exact combination of others.");
        _lastRun = (_equalVariance ? MaxIterations : 2 * MaxIterations, solver.Acyclicity, score);

        RemoveWeakEdges(weights, d);
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
    }

    /// <summary>Removes the edges up to the threshold, and then the weakest ones until no cycle is left.</summary>
    private void RemoveWeakEdges(double[] weights, int d)
    {
        foreach (int edge in Enumerable.Range(0, weights.Length).OrderBy(k => Math.Abs(weights[k])).ToArray())
        {
            if (Math.Abs(weights[edge]) > WThreshold && !HasCycle(weights, d)) return;
            weights[edge] = 0;
        }
    }

    private static bool HasCycle(double[] weights, int d)
    {
        // Take away variables without a remaining cause until there are none.
        var remaining = Enumerable.Range(0, d).ToList();
        while (remaining.RemoveAll(j => remaining.All(i => weights[(i * d) + j] == 0)) > 0)
        {
        }

        return remaining.Count > 0;
    }

    /// <summary>
    /// Gets the iteration count and convergence info from the last run.
    /// </summary>
    public (int Iterations, double FinalH, double FinalLoss) GetLastRunInfo() => _lastRun;
}
