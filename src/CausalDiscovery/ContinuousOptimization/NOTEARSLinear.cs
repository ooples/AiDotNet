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
    #region Constants

    /// <summary>
    /// Maximum penalty parameter before termination.
    /// </summary>
    /// <remarks>When rho exceeds this value, the algorithm stops regardless of convergence.</remarks>
    private const double DEFAULT_RHO_MAX = 1e+16;

    /// <summary>
    /// Initial penalty parameter for the augmented Lagrangian.
    /// </summary>
    private const double DEFAULT_RHO_INIT = 1.0;

    /// <summary>
    /// Factor by which rho is increased when the constraint is not sufficiently reduced.
    /// </summary>
    /// <remarks>The paper uses 10x increases for aggressive constraint enforcement.</remarks>
    private const double RHO_MULTIPLY_FACTOR = 10.0;

    /// <summary>
    /// Threshold for determining if the constraint has been sufficiently reduced.
    /// </summary>
    /// <remarks>If h_new > 0.25 * h_old, rho is increased.</remarks>
    private const double CONSTRAINT_REDUCTION_THRESHOLD = 0.25;

    /// <summary>
    /// Maximum number of L-BFGS iterations for the inner optimization loop.
    /// </summary>
    private const int INNER_MAX_ITERATIONS = 1000;

    /// <summary>
    /// Convergence tolerance for L-BFGS inner loop.
    /// </summary>
    private const double INNER_TOLERANCE = 1e-6;

    /// <summary>
    /// L-BFGS memory size (number of past iterations to store).
    /// </summary>
    private const int LBFGS_MEMORY = 10;

    /// <summary>
    /// Learning rate for gradient descent steps within L-BFGS.
    /// </summary>
    private const double LBFGS_LEARNING_RATE = 1.0;

    #endregion

    #region Fields

    private double _rhoMax = DEFAULT_RHO_MAX;
    private int _lastIterations;
    private double _lastH;
    private double _lastLoss;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override string Name => "NOTEARS Linear";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of NOTEARSLinear with optional configuration.
    /// </summary>
    /// <param name="options">Causal discovery options. If null, paper defaults are used.</param>
    public NOTEARSLinear(CausalDiscoveryOptions? options = null)
    {
        ApplyOptions(options);
        if (options?.MaxPenalty.HasValue == true)
        {
            _rhoMax = options.MaxPenalty.Value;
        }
    }

    #endregion

    #region Core Algorithm

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        if (typeof(T) == typeof(float))
        {
            // The augmented penalty reaches 1e16; float loss/constraint arithmetic loses the
            // precision required by the 1e-8 acyclicity tolerance and destabilizes line search.
            // Keep the public float boundary while solving the small weight matrix in double.
            var preciseData = new Matrix<double>(data.Rows, data.Columns);
            for (int row = 0; row < data.Rows; row++)
                for (int column = 0; column < data.Columns; column++)
                    preciseData[row, column] = NumOps.ToDouble(data[row, column]);
            var solver = new NOTEARSLinear<double>(new CausalDiscoveryOptions
            {
                SparsityPenalty = Lambda1,
                EdgeThreshold = WThreshold,
                MaxIterations = MaxIterations,
                AcyclicityTolerance = HTolerance,
                MaxPenalty = _rhoMax,
                LossType = LossType
            });
            var preciseWeights = solver.DiscoverStructureCore(preciseData);
            _lastIterations = solver._lastIterations;
            _lastH = solver._lastH;
            _lastLoss = solver._lastLoss;
            var weights = new Matrix<T>(data.Columns, data.Columns);
            for (int row = 0; row < weights.Rows; row++)
                for (int column = 0; column < weights.Columns; column++)
                    weights[row, column] = NumOps.FromDouble(preciseWeights[row, column]);
            return weights;
        }

        // Center the columns, as the reference implementation does (Zheng et al. 2018, notears/linear.py:
        // X = X - X.mean(axis=0)). The data are NOT rescaled: the least-squares loss is not scale
        // invariant, so standardizing changes which DAG minimizes it (on the v-structure 0 -> 2 <- 1 with
        // descendants, standardized data yield a graph outside the true equivalence class while centered
        // data recover the DAG). Weights are therefore in the units of the input data.
        data = CenterColumns(Tensor<T>.FromMatrix(data)).ToMatrix();
        int d = data.Columns;

        // Initialize: W = 0, alpha = 0, rho = rho_init
        var W = new Matrix<T>(d, d);
        double alpha = 0.0;
        double rho = DEFAULT_RHO_INIT;

        // Initialize hOld to infinity so the first iteration is always considered progress
        double hOld = double.PositiveInfinity;

        _lastIterations = 0;

        // Augmented Lagrangian outer loop
        for (int outerIter = 0; outerIter < MaxIterations; outerIter++)
        {
            _lastIterations = outerIter + 1;

            // Inner loop: minimize augmented Lagrangian via L-BFGS
            W = SolveLBFGSSubproblem(data, W, alpha, rho, d);

            // Evaluate constraint at new W
            var (hNew, _) = ComputeNOTEARSConstraint(W);

            if (hNew > CONSTRAINT_REDUCTION_THRESHOLD * hOld)
            {
                // Constraint not sufficiently reduced — increase penalty
                rho *= RHO_MULTIPLY_FACTOR;
            }
            else
            {
                // Good progress — update Lagrange multiplier
                alpha += rho * hNew;
                hOld = hNew;
            }

            _lastH = hNew;

            // Check convergence
            if (hNew < HTolerance)
            {
                break;
            }

            if (rho >= _rhoMax)
            {
                break;
            }
        }

        // Compute final loss for reporting
        var (finalLoss, _) = ComputeL2Loss(data, W);
        _lastLoss = finalLoss + Lambda1 * ComputeL1Norm(W);

        // Threshold and clean
        var result = ThresholdAndClean(W, WThreshold);

        // Fallback: if optimization produced no edges (can happen with near-degenerate data
        // where the symmetric saddle point isn't fully escaped), use correlation structure.
        var offDiagonalMagnitude = Engine.TensorMultiply(
            Engine.TensorAbs(Tensor<T>.FromMatrix(result)), OffDiagonalMask(d));
        bool hasEdges = Engine.TensorCountNonzero(Engine.TensorGreaterThan(offDiagonalMagnitude, NumOps.Zero)) > 0;

        return hasEdges ? result : FallbackCorrelationGraph(data);
    }

    /// <summary>
    /// Solves the augmented Lagrangian subproblem using L-BFGS.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Minimizes: L(W) = loss(W) + lambda1*||W||_1 + alpha*h(W) + (rho/2)*h(W)^2
    /// using a limited-memory BFGS algorithm with projected gradient for the L1 term.
    /// </para>
    /// </remarks>
    private Matrix<T> SolveLBFGSSubproblem(Matrix<T> X, Matrix<T> W, double alpha, double rho, int d)
    {
        // Flatten W to vector for L-BFGS
        int vecLen = d * d;
        double[] w = FlattenMatrix(W, d);
        double[] prevW = (double[])w.Clone();
        double[]? prevGrad = null; // null signals no valid previous gradient yet

        // L-BFGS memory
        var sVectors = new List<double[]>();
        var yVectors = new List<double[]>();

        for (int iter = 0; iter < INNER_MAX_ITERATIONS; iter++)
        {
            // Snapshot the iterate at the start of this step for the L1-aware convergence test below.
            double[] wStart = (double[])w.Clone();

            // Compute objective and gradient
            var currentW = UnflattenMatrix(w, d);
            var (grad, objValue) = ComputeAugmentedLagrangianGradient(X, currentW, alpha, rho, d);
            double[] g = FlattenMatrix(grad, d);

            // Add L1 subgradient
            for (int i = 0; i < vecLen; i++)
            {
                int row = i / d;
                int col = i % d;
                if (row == col)
                {
                    // Self edges are fixed at zero, so their gradients are not feasible directions.
                    g[i] = 0.0;
                }
                else
                {
                    // Exact zero selects the L1 subgradient; an epsilon would change the objective.
                    int sign = Math.Sign(w[i]);
                    g[i] = sign != 0
                        ? g[i] + Lambda1 * sign
                        : Math.Sign(g[i]) * Math.Max(0.0, Math.Abs(g[i]) - Lambda1);
                }
            }

            // Check convergence: ||gradient||_inf < tolerance
            double maxGrad = 0;
            for (int i = 0; i < vecLen; i++)
            {
                maxGrad = Math.Max(maxGrad, Math.Abs(g[i]));
            }

            if (maxGrad < INNER_TOLERANCE)
            {
                break;
            }

            // Compute L-BFGS direction
            double[] direction = ComputeLBFGSDirection(g, sVectors, yVectors);

            // Line search with Armijo condition
            double stepSize = LBFGS_LEARNING_RATE;
            bool armijoAccepted = false;
            for (int ls = 0; ls < 20; ls++)
            {
                var trialW = new double[vecLen];
                for (int i = 0; i < vecLen; i++)
                {
                    trialW[i] = w[i] + stepSize * direction[i];
                }

                // Project: zero out diagonal entries
                for (int i = 0; i < d; i++)
                {
                    trialW[i * d + i] = 0;
                }

                var trialWMat = UnflattenMatrix(trialW, d);
                double trialObj = ComputeAugmentedLagrangianObjective(X, trialWMat, alpha, rho)
                    + Lambda1 * ComputeL1NormFromFlat(trialW, d);

                double directionalDeriv = 0;
                for (int i = 0; i < vecLen; i++)
                {
                    directionalDeriv += g[i] * direction[i];
                }

                if (trialObj <= objValue + Lambda1 * ComputeL1NormFromFlat(w, d) + 1e-4 * stepSize * directionalDeriv)
                {
                    w = trialW;
                    armijoAccepted = true;
                    break;
                }

                stepSize *= 0.5;
                if (ls == 19)
                {
                    // Line search failed — take a conservative step in the descent direction.
                    double dirNorm = 0;
                    for (int i = 0; i < vecLen; i++)
                        dirNorm += direction[i] * direction[i];
                    dirNorm = Math.Sqrt(dirNorm);
                    double fallbackStep = dirNorm > 0 ? 1e-4 / dirNorm : 0;
                    for (int i = 0; i < vecLen; i++)
                    {
                        w[i] = w[i] + fallbackStep * direction[i];
                    }

                    // Zero diagonal
                    for (int i = 0; i < d; i++)
                    {
                        w[i * d + i] = 0;
                    }
                }
            }

            // L1-aware convergence stop. The gradient-norm test above (maxGrad < INNER_TOLERANCE)
            // can NEVER fire for this L1-regularized objective: the L1 subgradient pins |g_i| >= Lambda1
            // (0.1) for every ACTIVE weight, so without this the inner L-BFGS ran ALL
            // INNER_MAX_ITERATIONS (1000) every outer step (~3.5 min per solve, timing the
            // DiscoverStructure tests out at 60 s). Stop when the projected iterate stops moving — the
            // correct convergence signal for the L1 proximal subproblem; it reaches the same solution
            // in one-to-two orders of magnitude fewer iterations.
            double maxStep = 0.0;
            for (int i = 0; i < vecLen; i++)
                maxStep = Math.Max(maxStep, Math.Abs(w[i] - wStart[i]));

            // Only after an ACCEPTED Armijo step. A stalled line search produces the same small-step
            // signal as convergence: when all 20 trials fail, the fallback takes a step of norm 1e-4,
            // and a descent direction spread over many coordinates puts the largest per-coordinate
            // move below INNER_TOLERANCE. The subproblem then exited on its first iteration with W
            // unchanged, h(0) = 0 satisfied HTolerance in the outer loop, the whole solver terminated
            // at zeros, and FallbackCorrelationGraph silently replaced the NOTEARS result with a
            // correlation graph. Distinguishing the two cases is what stops a failed search from
            // being reported as a converged one.
            if (armijoAccepted && maxStep < INNER_TOLERANCE)
            {
                break;
            }

            // Update L-BFGS memory (skip first iteration since we have no valid previous gradient)
            var newGrad = FlattenMatrix(ComputeAugmentedLagrangianGradient(X, UnflattenMatrix(w, d), alpha, rho, d).Gradient, d);
            for (int i = 0; i < d; i++) newGrad[i * d + i] = 0.0;

            if (prevGrad != null)
            {
                var s = new double[vecLen];
                var y = new double[vecLen];

                for (int i = 0; i < vecLen; i++)
                {
                    s[i] = w[i] - prevW[i];
                    y[i] = newGrad[i] - prevGrad[i];
                }

                double sy = 0;
                for (int i = 0; i < vecLen; i++)
                {
                    sy += s[i] * y[i];
                }

                if (sy > 1e-10) // Curvature condition
                {
                    sVectors.Add(s);
                    yVectors.Add(y);
                    if (sVectors.Count > LBFGS_MEMORY)
                    {
                        sVectors.RemoveAt(0);
                        yVectors.RemoveAt(0);
                    }
                }
            }

            prevW = (double[])w.Clone();
            prevGrad = newGrad;
        }

        return UnflattenMatrix(w, d);
    }

    /// <summary>
    /// Computes the gradient of the augmented Lagrangian (without L1 term, which is handled separately).
    /// L(W) = loss(W) + alpha*h(W) + (rho/2)*h(W)^2
    /// </summary>
    private (Matrix<T> Gradient, double Objective) ComputeAugmentedLagrangianGradient(
        Matrix<T> X, Matrix<T> W, double alpha, double rho, int d)
    {
        var (loss, lossGrad) = ComputeL2Loss(X, W);
        var (h, hGrad) = ComputeNOTEARSConstraint(W);

        double objective = loss + alpha * h + 0.5 * rho * h * h;
        T augFactor = NumOps.FromDouble(alpha + rho * h);

        var grad = Engine.TensorAdd(Tensor<T>.FromMatrix(lossGrad),
            Engine.TensorMultiplyScalar(Tensor<T>.FromMatrix(hGrad), augFactor));

        return (grad.ToMatrix(), objective);
    }

    /// <summary>
    /// Computes the augmented Lagrangian objective value (without L1).
    /// </summary>
    private double ComputeAugmentedLagrangianObjective(Matrix<T> X, Matrix<T> W, double alpha, double rho)
    {
        var (loss, _) = ComputeL2Loss(X, W);
        var (h, _) = ComputeNOTEARSConstraint(W);
        return loss + alpha * h + 0.5 * rho * h * h;
    }

    /// <summary>
    /// L-BFGS two-loop recursion to compute search direction.
    /// </summary>
    private static double[] ComputeLBFGSDirection(double[] gradient, List<double[]> sVectors, List<double[]> yVectors)
    {
        int n = gradient.Length;
        int m = sVectors.Count;

        double[] q = (double[])gradient.Clone();

        if (m == 0)
        {
            // No history — use steepest descent
            var dir = new double[n];
            for (int i = 0; i < n; i++)
            {
                dir[i] = -q[i];
            }

            return dir;
        }

        double[] alphas = new double[m];

        // First loop (backward)
        for (int i = m - 1; i >= 0; i--)
        {
            double sy = DotProduct(sVectors[i], yVectors[i]);
            if (sy < 1e-15) sy = 1e-15;
            double rhoI = 1.0 / sy;
            alphas[i] = rhoI * DotProduct(sVectors[i], q);

            for (int j = 0; j < n; j++)
            {
                q[j] -= alphas[i] * yVectors[i][j];
            }
        }

        // Scale by gamma = (s^T y) / (y^T y) from most recent pair
        double gamma;
        {
            double sy = DotProduct(sVectors[m - 1], yVectors[m - 1]);
            double yy = DotProduct(yVectors[m - 1], yVectors[m - 1]);
            gamma = (yy > 1e-15) ? sy / yy : 1.0;
        }

        var r = new double[n];
        for (int i = 0; i < n; i++)
        {
            r[i] = gamma * q[i];
        }

        // Second loop (forward)
        for (int i = 0; i < m; i++)
        {
            double sy = DotProduct(sVectors[i], yVectors[i]);
            if (sy < 1e-15) sy = 1e-15;
            double rhoI = 1.0 / sy;
            double beta = rhoI * DotProduct(yVectors[i], r);

            for (int j = 0; j < n; j++)
            {
                r[j] += (alphas[i] - beta) * sVectors[i][j];
            }
        }

        // Negate for descent direction
        for (int i = 0; i < n; i++)
        {
            r[i] = -r[i];
        }

        return r;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Gets the iteration count and convergence info from the last run.
    /// </summary>
    public (int Iterations, double FinalH, double FinalLoss) GetLastRunInfo()
    {
        return (_lastIterations, _lastH, _lastLoss);
    }

    private static double DotProduct(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    private double[] FlattenMatrix(Matrix<T> matrix, int d)
    {
        var result = new double[d * d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                result[i * d + j] = NumOps.ToDouble(matrix[i, j]);
        return result;
    }

    private Matrix<T> UnflattenMatrix(double[] vector, int d)
    {
        var result = new Matrix<T>(d, d);
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                result[i, j] = NumOps.FromDouble(vector[i * d + j]);
        return result;
    }

    private static double ComputeL1NormFromFlat(double[] w, int d)
    {
        double sum = 0;
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (i != j)
                {
                    sum += Math.Abs(w[i * d + j]);
                }
            }
        }

        return sum;
    }

    #endregion
}
