using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// DAGMA Nonlinear — DAG learning via M-matrices and log-determinant with MLP structural equations.
/// </summary>
/// <remarks>
/// <para>
/// Extends DAGMA to nonlinear settings by parameterizing each structural equation with a small MLP.
/// Uses the same log-determinant acyclicity constraint as DAGMA Linear but applied to the adjacency
/// matrix extracted from MLP input-layer weights.
/// </para>
/// <para>
/// <b>Constraint:</b> h(theta, s) = -log det(sI - A∘A) + d*log(s), where A[i,j] = ||W1_j[:,i]||_2
/// </para>
/// <para>
/// <b>For Beginners:</b> This is like DAGMA Linear but can discover non-linear causal relationships
/// using small neural networks. While DAGMA Linear assumes Y = a*X + b, this version can learn
/// curved relationships like Y = sin(X) or Y = X^2.
/// </para>
/// <para>
/// This is the authors' <c>DagmaNonlinear</c> with a <c>DagmaMLP</c> of one hidden layer, with the same defaults: it
/// minimizes mu (d/2 log(||X - f(X)||^2 / n) + lambda1 ||W1||_1) + h by Adam for four decreasing values of mu, with an L2
/// penalty mu lambda2 on all parameters. When a step leaves the region in which h is valid, the stage starts again with
/// half the learning rate. The data are used in their own units. The problem is not convex, so the result depends on
/// the random start (<see cref="CausalDiscoveryOptions.Seed"/>), in the reference as well.
/// </para>
/// <para>
/// When no learning rate above 1e-10 keeps a stage in that region, the search has failed and throws an
/// <see cref="InvalidOperationException"/>. The reference returns the weights from before the stage instead.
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
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("DAGMA: Learning DAGs via M-matrices and a Log-Determinant Acyclicity Characterization", "https://proceedings.neurips.cc/paper_files/paper/2022/hash/2e6a3b0e4e43db1cbba0c5e5b7ee8a41-Abstract-Conference.html", Year = 2022, Authors = "Kevin Bello, Bryon Aragam, Pradeep Ravikumar")]
public class DAGMANonlinear<T> : ContinuousOptimizationBase<T>
{
    #region Constants

    /// <summary>
    /// Maximum number of entries of one [rows, d, h] activation tensor in the gradient pass; samples are
    /// processed in blocks of at most this many entries.
    /// </summary>
    private const int MaxSampleBlockElements = 1 << 22;

    // Defaults of dagma.nonlinear.DagmaNonlinear.fit.
    private const double DEFAULT_LAMBDA1 = 0.02;
    private const double DEFAULT_LAMBDA2 = 0.005;
    private const int STAGES = 4;
    private const double INITIAL_MU = 0.1;
    private const double MU_FACTOR = 0.1;
    private const double DOMAIN = 1.0;
    private const int WARM_ITERATIONS = 50000;
    private const int FINAL_ITERATIONS = 80000;
    private const double DEFAULT_LEARNING_RATE = 0.0002;
    private const double SMALLEST_LEARNING_RATE = 1e-10;
    private const double LEARNING_RATE_DECAY = 0.8;
    private const int CHECKPOINT_INTERVAL = 1000;
    private const double CONVERGENCE_TOLERANCE = 1e-6;
    private const double ADAM_BETA1 = 0.99;
    private const double ADAM_BETA2 = 0.999;
    private const int DEFAULT_HIDDEN_SIZE = 10;

    #endregion

    #region Fields

    private readonly int _hiddenSize;
    private readonly double _learningRate;
    private readonly double _lambda2 = DEFAULT_LAMBDA2;
    private readonly int? _iterationCap;
    private readonly int _seed = 42;
    private int _lastIterations;
    private double _lastH;
    private double _lastLoss;

    // MLP parameters, one MLP per output variable j:
    // _W1 [j, i, k] (input i to hidden k), _b1 [j, k], _W2 [j, k], _b2 [j].
    private Tensor<T> _W1 = new Tensor<T>(new[] { 1 });
    private Tensor<T> _b1 = new Tensor<T>(new[] { 1 });
    private Tensor<T> _W2 = new Tensor<T>(new[] { 1 });
    private Tensor<T> _b2 = new Tensor<T>(new[] { 1 });

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override string Name => "DAGMA Nonlinear";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.WeightDecay;

    /// <summary>
    /// Start values of the output layers, the d x h weights followed by the d biases, instead of random ones, so that a
    /// run can be compared with the reference step by step.
    /// </summary>
    internal double[]? InitialOutputLayer { get; set; }

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes DAGMA Nonlinear with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (default 0.02),
    /// <see cref="CausalDiscoveryOptions.WeightDecay"/> (0.005), <see cref="CausalDiscoveryOptions.EdgeThreshold"/>
    /// (0.3), <see cref="CausalDiscoveryOptions.HiddenUnits"/> (10),
    /// <see cref="CausalDiscoveryOptions.LearningRate"/> (0.0002), <see cref="CausalDiscoveryOptions.Seed"/>, and
    /// <see cref="CausalDiscoveryOptions.MaxIterations"/>, which caps the steps of each of the four stages (50,000 in the
    /// first three and 80,000 in the last).
    /// </param>
    public DAGMANonlinear(CausalDiscoveryOptions? options = null)
    {
        Lambda1 = DEFAULT_LAMBDA1;
        ApplyOptions(options);

        _hiddenSize = options?.HiddenUnits ?? DEFAULT_HIDDEN_SIZE;
        if (_hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(options), $"HiddenUnits must be > 0; got {_hiddenSize}.");

        _learningRate = options?.LearningRate ?? DEFAULT_LEARNING_RATE;
        if (double.IsNaN(_learningRate) || double.IsInfinity(_learningRate) || _learningRate <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(options), $"LearningRate must be a positive finite value; got {_learningRate}.");

        if (options?.WeightDecay is double decay)
        {
            if (double.IsNaN(decay) || double.IsInfinity(decay) || decay < 0)
                throw new ArgumentOutOfRangeException(
                    nameof(options), $"WeightDecay must be finite and not negative; got {decay}.");
            _lambda2 = decay;
        }

        _iterationCap = options?.MaxIterations;
        if (options?.Seed is int seed) _seed = seed;
    }

    #endregion

    #region Core Algorithm

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        InitializeMLPParameters(d, _hiddenSize);

        double mu = INITIAL_MU;
        // As in dagma.nonlinear, later stages reuse the rate of a successful retry.
        // An exhausted stage throws before its rate or weights can propagate.
        double learningRate = _learningRate;
        _lastIterations = 0;
        for (int stage = 0; stage < STAGES; stage++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            int iterations = stage < STAGES - 1 ? WARM_ITERATIONS : FINAL_ITERATIONS;
            if (_iterationCap is int cap) iterations = Math.Min(iterations, cap);

            // Every update makes new tensors, so these keep the values.
            var start = (_W1, _b1, _W2, _b2);
            bool decay = false;
            while (!Minimize(data, mu, iterations, learningRate, decay, stage + 1))
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                (_W1, _b1, _W2, _b2) = start;
                learningRate *= 0.5;
                decay = true;
                if (learningRate < SMALLEST_LEARNING_RATE)
                    throw new InvalidOperationException(
                        $"DAGMA Nonlinear could not stay in the domain at stage {stage + 1}: the weights reached cycles too strong to "
                        + $"measure, or values that are not finite. Use a smaller LearningRate (now {_learningRate}) or another Seed, "
                        + "or bring the columns to a smaller scale.");
            }

            mu *= MU_FACTOR;
        }

        var final = ComputeObjectiveAndGradients(data, 1);
        if (!ValidObjective(final.H, final.Objective))
            throw new InvalidOperationException(
                "DAGMA Nonlinear could not evaluate the final graph. Use a smaller LearningRate, or bring the columns to a smaller scale.");
        _lastH = final.H;
        _lastLoss = final.Objective - final.H;

        // Thresholding makes the graph acyclic when the run converged. EnforceAcyclic guarantees it otherwise.
        var adjacency = Engine.TensorSqrt(SquaredNorms()).ToMatrix();
        return EnforceAcyclic(ThresholdAndClean(adjacency, WThreshold));
    }

    /// <summary>
    /// One stage: Adam on mu (score + lambda1 ||W1||_1) + h. Returns false when h became negative beyond rounding,
    /// that is, when the weights left the region in which it measures cycles, or when a value is not finite.
    /// </summary>
    private bool Minimize(Matrix<T> data, double mu, int iterations, double learningRate, bool decay, int stage)
    {
        var (mW1, vW1) = (Engine.TensorZerosLike(_W1), Engine.TensorZerosLike(_W1));
        var (mB1, vB1) = (Engine.TensorZerosLike(_b1), Engine.TensorZerosLike(_b1));
        var (mW2, vW2) = (Engine.TensorZerosLike(_W2), Engine.TensorZerosLike(_W2));
        var (mB2, vB2) = (Engine.TensorZerosLike(_b2), Engine.TensorZerosLike(_b2));
        double previous = 1e16;
        T penalty = NumOps.FromDouble(mu * _lambda2);

        for (int i = 0; i < iterations; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var step = ComputeObjectiveAndGradients(data, mu);
            if (!ValidObjective(step.H, step.Objective)) return false;

            _lastIterations++;
            double correction1 = 1 - Math.Pow(ADAM_BETA1, i + 1), correction2 = 1 - Math.Pow(ADAM_BETA2, i + 1);
            // Check the whole step before committing any parameter. An overflowing second moment
            // can leave the parameter finite and unchanged even when the objective looks valid.
            var nextW1 = Update(nameof(_W1), _W1, step.W1, mW1, vW1);
            var nextB1 = Update(nameof(_b1), _b1, step.B1, mB1, vB1);
            var nextW2 = Update(nameof(_W2), _W2, step.W2, mW2, vW2);
            var nextB2 = Update(nameof(_b2), _b2, step.B2, mB2, vB2);
            (_W1, mW1, vW1) = nextW1;
            (_b1, mB1, vB1) = nextB1;
            (_W2, mW2, vW2) = nextW2;
            (_b2, mB2, vB2) = nextB2;

            (Tensor<T> Parameter, Tensor<T> M, Tensor<T> V) Update(
                string name, Tensor<T> parameter, Tensor<T> gradient, Tensor<T> m, Tensor<T> v)
            {
                var penalized = Engine.TensorAdd(gradient, Engine.TensorMultiplyScalar(parameter, penalty));
                var next = AdamUpdate(parameter, penalized, m, v, ADAM_BETA1, ADAM_BETA2, 1e-8, learningRate,
                    correction1, correction2);
                if (!AllFinite(next.Parameter) || !AllFinite(next.M) || !AllFinite(next.V))
                    throw new InvalidOperationException(
                        $"DAGMA Nonlinear produced a non-finite Adam update for {name} at stage {stage}, iteration {i + 1}.");
                return next;
            }

            if (decay && (i + 1) % CHECKPOINT_INTERVAL == 0) learningRate *= LEARNING_RATE_DECAY;
            if (i % CHECKPOINT_INTERVAL != 0 && i != iterations - 1) continue;
            if (Math.Abs((previous - step.Objective) / previous) <= CONVERGENCE_TOLERANCE) break;
            previous = step.Objective;
        }

        // The loop inspected the parameters before updating them. Validate the saved candidate too,
        // including when a single step was requested or the convergence check ended the loop.
        var candidate = ComputeObjectiveAndGradients(data, mu);
        return ValidObjective(candidate.H, candidate.Objective);
    }

    /// <remarks>Without cycles h is 0, and its rounding error in <typeparamref name="T"/> can be negative.</remarks>
    private bool ValidObjective(double h, double objective)
        => h >= -8 * _W2.Shape[0] * Precision && !double.IsInfinity(h) && !double.IsNaN(objective) && !double.IsInfinity(objective);

    private bool AllFinite(Tensor<T> tensor) => Engine.TensorCountNonzero(Engine.TensorIsFinite(tensor)) == tensor.Length;

    #endregion

    #region MLP Operations

    /// <summary>The start of <c>DagmaMLP</c>: hidden layers zero, output layers uniform in +-1/sqrt(h).</summary>
    private void InitializeMLPParameters(int d, int h)
    {
        var output = InitialOutputLayer;
        if (output is null)
        {
            var rng = RandomHelper.CreateSeededRandom(_seed);
            double bound = Math.Sqrt(1.0 / h);
            output = new double[d * h + d];
            for (int k = 0; k < output.Length; k++) output[k] = (2 * rng.NextDouble() - 1) * bound;
        }

        var values = new Tensor<double>(output, new[] { d * h + d }).Cast<T>();
        _W1 = new Tensor<T>(new[] { d, d, h });
        _b1 = new Tensor<T>(new[] { d, h });
        _W2 = Engine.TensorSlice(values, new[] { 0 }, new[] { d * h }).Reshape(new[] { d, h });
        _b2 = Engine.TensorSlice(values, new[] { d * h }, new[] { d });
    }

    /// <summary>
    /// Runs every per-variable MLP on every sample.
    /// </summary>
    /// <returns>Predictions [n, d] and sigmoid hidden activations [n, d, h].</returns>
    private (Tensor<T> Output, Tensor<T> Hidden) ForwardMLP(Tensor<T> x, int n, int d, int h)
    {
        // pre[s, j, k] = b1[j, k] + sum_i x[s, i] * W1[j, i, k]
        var weightsByInput = Engine.Reshape(Engine.TensorPermute(_W1, new[] { 1, 0, 2 }), new[] { d, d * h });
        var pre = Engine.TensorMatMul(x, weightsByInput).Reshape(new[] { n, d, h });
        pre = Engine.TensorAdd(pre, Engine.TensorBroadcastTo(_b1.Reshape(new[] { 1, d, h }), new[] { n, d, h }));
        var hidden = Engine.TensorSigmoid(pre);

        // output[s, j] = b2[j] + sum_k hidden[s, j, k] * W2[j, k]
        var weighted = Engine.TensorMultiply(hidden,
            Engine.TensorBroadcastTo(_W2.Reshape(new[] { 1, d, h }), new[] { n, d, h }));
        var output = Engine.TensorAdd(Engine.ReduceSum(weighted, new[] { 2 }, false),
            Engine.TensorBroadcastTo(_b2.Reshape(new[] { 1, d }), new[] { n, d }));

        return (output, hidden);
    }

    /// <summary>The [d, d] matrix of the sums of squares of the weights from input i into MLP j, at [i, j].</summary>
    private Tensor<T> SquaredNorms()
        => Engine.TensorTranspose(Engine.ReduceSum(Engine.TensorSquare(_W1), new[] { 2 }, false));

    #endregion

    #region Gradient Computation

    /// <summary>
    /// The objective mu (score + lambda1 ||W1||_1) + h with h = -log det(I - A) and A = <see cref="SquaredNorms"/>, h, and
    /// the gradients of the objective.
    /// </summary>
    private (double Objective, double H, Tensor<T> W1, Tensor<T> B1, Tensor<T> W2, Tensor<T> B2)
        ComputeObjectiveAndGradients(Matrix<T> data, double mu)
    {
        int n = data.Rows, d = data.Columns, h = _hiddenSize;
        var x = Tensor<T>.FromMatrix(data);
        T sampleCount = NumOps.FromDouble(n);

        // Data term and its backward pass through every MLP, summed over samples. The samples are processed
        // in blocks so the [rows, d, h] activations stay bounded (MaxSampleBlockElements) for large n;
        // dL/d(pred) is still normalized by the full sample count.
        var squaredError = new Tensor<T>(new[] { d });
        var gB2 = new Tensor<T>(new[] { d });
        var gW2 = new Tensor<T>(new[] { d, h });
        var gB1 = new Tensor<T>(new[] { d, h });
        var gradByInput = new Tensor<T>(new[] { d, d * h });
        int blockRows = Math.Max(1, Math.Min(n, MaxSampleBlockElements / Math.Max(1, d * h)));
        for (int b0 = 0; b0 < n; b0 += blockRows)
        {
            int rows = Math.Min(blockRows, n - b0);
            var unitShape = new[] { rows, d, h };
            var xb = Engine.TensorSlice(x, new[] { b0, 0 }, new[] { rows, d });
            var (pred, hidden) = ForwardMLP(xb, rows, d, h);
            var residual = Engine.TensorSubtract(pred, xb);
            squaredError = Engine.TensorAdd(squaredError, Engine.ReduceSum(Engine.TensorSquare(residual), new[] { 0 }, false));

            var dOutput = Engine.TensorDivideScalar(residual, sampleCount);
            gB2 = Engine.TensorAdd(gB2, Engine.ReduceSum(dOutput, new[] { 0 }, false));
            var dOutputPerUnit = Engine.TensorBroadcastTo(dOutput.Reshape(new[] { rows, d, 1 }), unitShape);
            gW2 = Engine.TensorAdd(gW2, Engine.ReduceSum(Engine.TensorMultiply(dOutputPerUnit, hidden), new[] { 0 }, false));

            // dHidden = dOutput * W2 * hidden * (1 - hidden)
            var dHidden = Engine.TensorMultiply(
                Engine.TensorMultiply(
                    Engine.TensorMultiply(dOutputPerUnit, Engine.TensorBroadcastTo(_W2.Reshape(new[] { 1, d, h }), unitShape)),
                    hidden),
                Engine.ScalarMinusTensor(NumOps.One, hidden));
            gB1 = Engine.TensorAdd(gB1, Engine.ReduceSum(dHidden, new[] { 0 }, false));

            // gW1[j, i, k] = sum_s x[s, i] * dHidden[s, j, k]
            gradByInput = Engine.TensorAdd(gradByInput,
                Engine.TensorMatMul(Engine.TensorTranspose(xb), dHidden.Reshape(new[] { rows, d * h })));
        }

        var gW1 = Engine.Reshape(Engine.TensorPermute(gradByInput.Reshape(new[] { d, d, h }), new[] { 1, 0, 2 }),
            new[] { d, d, h });

        // The gradients so far are those of e / 2 with e the squared error per sample. The score is d/2 log(e).
        double errorPerSample = Math.Max(NumOps.ToDouble(Engine.TensorSum(squaredError)) / n, 1e-300);
        double score = 0.5 * d * Math.Log(errorPerSample);
        T scoreScale = NumOps.FromDouble(mu * d / errorPerSample);
        gW1 = Engine.TensorMultiplyScalar(gW1, scoreScale);
        gB1 = Engine.TensorMultiplyScalar(gB1, scoreScale);
        gW2 = Engine.TensorMultiplyScalar(gW2, scoreScale);
        gB2 = Engine.TensorMultiplyScalar(gB2, scoreScale);

        // det(sI - A) must be positive. The sign of U alone misses the row swaps made by
        // partial pivoting. Use one factorization for the sign, log magnitude and gradient.
        var identity = Engine.TensorEye<T>(d);
        var m = Engine.TensorSubtract(Engine.TensorMultiplyScalar(identity, NumOps.FromDouble(DOMAIN)), SquaredNorms());
        var (lu, pivots) = LinalgDispatch<T>.LuFactor(m);
        var diagonal = Engine.TensorDiagonal(lu);
        var magnitudes = Engine.TensorAbs(diagonal);
        int swaps = Engine.TensorCountNonzero(Engine.TensorSubtract(pivots, Engine.TensorArange<int>(0, d)));
        int negatives = Engine.TensorCountNonzero(Engine.TensorLessThan(diagonal, NumOps.Zero));
        // Use the small-matrix inverse tolerance. Requiring positive pivots in magnitude also
        // rejects zero when the element type rounds that tolerance to zero.
        if (((swaps + negatives) & 1) != 0 || !AllFinite(diagonal)
            || Engine.TensorCountNonzero(Engine.TensorGreaterThan(magnitudes, NumOps.FromDouble(1e-12))) != d)
        {
            // The barrier is undefined outside the domain or at a singular pivot. Retry the stage
            // without solving a singular system or accepting gradients with the barrier missing.
            return (double.PositiveInfinity, double.PositiveInfinity, gW1, gB1, gW2, gB2);
        }
        double acyclicity = d * Math.Log(DOMAIN) - NumOps.ToDouble(Engine.TensorSum(Engine.TensorLog(magnitudes)));

        // dh/dW1[j, i, k] = 2 W1[j, i, k] (sI - A)^-1[j, i]
        var inverse = LinalgDispatch<T>.LuSolve(lu, pivots, identity);
        var perUnit = Engine.TensorBroadcastTo(inverse.Reshape(new[] { d, d, 1 }), new[] { d, d, h });
        gW1 = Engine.TensorAdd(gW1,
            Engine.TensorMultiplyScalar(Engine.TensorMultiply(perUnit, _W1), NumOps.FromDouble(2.0)));

        double l1 = NumOps.ToDouble(Engine.TensorSum(Engine.TensorAbs(_W1)));
        gW1 = Engine.TensorAdd(gW1,
            Engine.TensorMultiplyScalar(Engine.TensorSign(_W1), NumOps.FromDouble(mu * Lambda1)));

        return (mu * (score + Lambda1 * l1) + acyclicity, acyclicity, gW1, gB1, gW2, gB2);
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

    #endregion
}
