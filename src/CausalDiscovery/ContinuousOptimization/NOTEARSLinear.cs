using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// NOTEARS Linear — continuous optimization for DAG structure learning with linear relationships.
/// </summary>
/// <remarks>
/// <para>
/// NOTEARS (Non-combinatorial Optimization via Trace Exponential and Augmented lagRangian for
/// Structure learning) reformulates the combinatorial DAG constraint as a smooth equality constraint:
/// </para>
/// <para>
/// <b>Objective:</b> minimize F(W) = (1/2n)||X - XW||²_F + lambda1 * ||W||_1
/// </para>
/// <para>
/// <b>Subject to:</b> h(W) = tr(e^(W∘W)) - d = 0 (acyclicity constraint)
/// </para>
/// <para>
/// The acyclicity constraint h(W) is zero if and only if W encodes a DAG. The optimization
/// uses an augmented Lagrangian method with L-BFGS inner solver.
/// </para>
/// <para>
/// <b>For Beginners:</b> NOTEARS finds which variables cause which other variables by solving
/// a math optimization problem. It learns a weight matrix W where W[i,j] != 0 means "variable i
/// directly causes variable j." The clever trick is a special math formula (the trace of a matrix
/// exponential) that equals zero if and only if the graph has no cycles — which is required for
/// a valid causal graph. This avoids checking every possible graph structure.
/// </para>
/// <para>
/// <b>Algorithm (matching original paper):</b>
/// <list type="number">
/// <item>Initialize W = 0, alpha = 0, rho = 1</item>
/// <item>Inner loop: minimize augmented Lagrangian using L-BFGS with bounds [0, inf)</item>
/// <item>If h(W_new) > 0.25 * h(W_old): rho *= 10, repeat inner loop</item>
/// <item>Else: update alpha += rho * h, proceed</item>
/// <item>Stop when h &lt; h_tol or rho >= rho_max</item>
/// <item>Threshold small weights: W[|W| &lt; w_threshold] = 0</item>
/// </list>
/// </para>
/// <para>
/// <b>Default hyperparameters (from original paper):</b>
/// lambda1 = 0.1, max_iter = 100, h_tol = 1e-8, rho_max = 1e+16, w_threshold = 0.3
/// </para>
/// <para>
/// Reference: Zheng et al. (2018), "DAGs with NO TEARS: Continuous Optimization for Structure Learning",
/// Advances in Neural Information Processing Systems (NeurIPS).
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
[ResearchPaper("DAGs with NO TEARS: Continuous Optimization for Structure Learning", "https://proceedings.neurips.cc/paper/2018/hash/e347c51419ffb23ca3fd5050202f9c3d-Abstract.html", Year = 2018, Authors = "Xun Zheng, Bryon Aragam, Pradeep Ravikumar, Eric Xing")]
public class NOTEARSLinear<T> : ContinuousOptimizationBase<T>
{
    private readonly double _maxPenalty;
    private (int Iterations, double FinalH, double FinalLoss) _lastRun;

    /// <inheritdoc/>
    public override string Name => "NOTEARS Linear";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes NOTEARS Linear with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (default 0.1),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3), <see cref="CausalDiscoveryOptions.MaxIterations"/> (100),
    /// <see cref="CausalDiscoveryOptions.AcyclicityTolerance"/> (1e-8), <see cref="CausalDiscoveryOptions.MaxPenalty"/>
    /// (1e16), and <see cref="CausalDiscoveryOptions.LossType"/> ("l2", "logistic" for 0/1 data or "poisson" for counts).
    /// </param>
    public NOTEARSLinear(CausalDiscoveryOptions? options = null)
    {
        ApplyOptions(options);
        _maxPenalty = NotearsModel.MaxPenaltyOf(options);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows, d = data.Columns;
        var x = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        for (int j = 0; j < d; j++)
        {
            double mean = 0;
            for (int k = j; k < x.Length; k += d)
            {
                if (LossType == "logistic" && x[k] != 0 && x[k] != 1)
                    throw new ArgumentException("The logistic loss needs data of zeros and ones.", nameof(data));
                if (LossType == "poisson" && x[k] < 0)
                    throw new ArgumentException("The Poisson loss needs data that are not negative.", nameof(data));
                mean += x[k] / n;
            }

            // As in the authors' code, only the least-squares loss centres the data. It never rescales them: the loss
            // depends on the scale, so that would change which graph is best.
            for (int k = j; k < x.Length && LossType == "l2"; k += d) x[k] -= mean;
        }

        var model = new NotearsAdditiveModel(x, n, d, null, LossType)
        {
            Lambda1 = Lambda1,
            MaxIterations = MaxIterations,
            Tolerance = HTolerance,
            MaxPenalty = _maxPenalty,
        };
        model.Solve();
        _lastRun = (model.Iterations, model.Acyclicity, model.Loss);
        var weights = new Tensor<T>(ConversionsHelper.FromDoubles<T>(model.LinearWeights()), new[] { d, d }).ToMatrix();
        return EnforceAcyclic(ThresholdAndClean(weights, WThreshold));
    }

    /// <summary>
    /// Gets the iteration count and convergence info from the last run.
    /// </summary>
    public (int Iterations, double FinalH, double FinalLoss) GetLastRunInfo() => _lastRun;
}
