using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Deep Adaptation Network (DAN): a classifier whose task-specific layers are aligned across domains by minimizing
/// the multi-kernel maximum mean discrepancy (MK-MMD) between source and target activations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Implements Long et al. (2015). The objective is
/// <c>min (1/n_a) sum J(theta(x_i), y_i) + lambda * sum_l d_k^2(D_s^l, D_t^l)</c> over the task-specific layers l, here
/// the hidden layer and the logit layer. The kernel is a convex combination k = sum_u beta_u k_u of Gaussian kernels
/// k_u(a, b) = exp(-||a - b||^2 / sigma_u), sigma_u ranging from 2^-8 gamma to 2^8 gamma with a multiplicative step of
/// 2^(1/2), gamma being the median pairwise squared distance of the mini-batch.
/// </para>
/// <para>
/// MK-MMD is estimated with the paper's linear-time unbiased estimator: the mini-batch is split into quad-tuples
/// z_i = (x_s, x_s', x_t, x_t') and <c>d_k^2 = (2/n) sum_i g_k(z_i)</c> with
/// <c>g_k(z) = k(x_s, x_s') + k(x_t, x_t') - k(x_s, x_t') - k(x_s', x_t)</c>, whose gradient is back-propagated
/// through the network. After each epoch the kernel weights of every adapted layer are re-estimated by the paper's
/// quadratic program <c>min_beta beta^T (Q + epsilon I) beta</c> subject to <c>d^T beta = 1, beta &gt;= 0</c>, which
/// maximizes the test power of the MK-MMD (d holds the per-kernel MMD estimates and Q their covariance), and the
/// weights are normalized to sum to one.
/// </para>
/// <para>
/// Target-domain samples are supplied with <see cref="DomainAdaptationClassifierBase{T}.TrainWithTargetDomain"/> or
/// <see cref="DomainAdaptationClassifierBase{T}.SetTargetDomainData"/>; see <see cref="IDomainAdaptiveClassifier{T}"/>.
/// </para>
/// <para><b>For Beginners:</b> MMD measures how far apart two clouds of points are by comparing their averages after
/// a rich nonlinear transformation. Training reduces that distance between the source and target features, using a
/// mix of transformations at many scales and choosing the mix that detects differences best.</para>
/// </remarks>
/// <example>
/// <code>
/// var model = new DeepAdaptationNetwork&lt;double&gt;(new DeepAdaptationNetworkOptions&lt;double&gt; { Seed = 1 });
/// model.TrainWithTargetDomain(sourceFeatures, sourceLabels, unlabeledTargetFeatures);
/// Vector&lt;double&gt; targetPredictions = model.Predict(unlabeledTargetFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Learning Transferable Features with Deep Adaptation Networks", "https://proceedings.mlr.press/v37/long15.html", Year = 2015,
    Authors = "Mingsheng Long, Yue Cao, Jianmin Wang, Michael I. Jordan")]
public partial class DeepAdaptationNetwork<T> : DomainAdaptationClassifierBase<T>
{
    private const int AdaptedLayers = 2;

    // Learned by adaptation and read by GetKernelWeights, so it travels with the model; the bandwidths and moment
    // accumulators below are rebuilt by every training run and stay scratch. Declared state, not a parameter
    // component: the weights are solved from kernel moments, never updated by gradient descent.
    private double[][]? _kernelWeights;

    [Scratch]
    private double[]? _bandwidthMultipliers;

    [Scratch]
    private Tensor<T>[]? _estimateSums;

    [Scratch]
    private Tensor<T>[]? _estimateOuterSums;

    [Scratch]
    private int[]? _estimateCounts;

    /// <summary>Creates a DAN classifier.</summary>
    /// <param name="options">The options; the paper's defaults are used when <c>null</c>.</param>
    public DeepAdaptationNetwork(DeepAdaptationNetworkOptions<T>? options = null)
        : base(options ?? new DeepAdaptationNetworkOptions<T>())
    {
        var dan = DanOptions;
        if (!(dan.BandwidthLog2Step > 0) || double.IsInfinity(dan.BandwidthLog2Step))
            throw new ArgumentOutOfRangeException(nameof(options), "BandwidthLog2Step must be a positive, finite number.");
        if (!(dan.BandwidthLog2Range >= 0) || double.IsInfinity(dan.BandwidthLog2Range))
            throw new ArgumentOutOfRangeException(nameof(options), "BandwidthLog2Range must be a non-negative, finite number.");
        if (!(dan.KernelWeightRegularization > 0) || double.IsInfinity(dan.KernelWeightRegularization))
            throw new ArgumentOutOfRangeException(nameof(options), "KernelWeightRegularization must be a positive, finite number.");
    }

    private DeepAdaptationNetworkOptions<T> DanOptions => (DeepAdaptationNetworkOptions<T>)Options;

    /// <inheritdoc />
    /// <remarks>The alignment statistic is computed over pairs of rows, so a batch needs at least two.</remarks>
    protected override int MinimumAlignmentSamples => 2;

    /// <inheritdoc/>
    public override string AdaptationMethod => "DAN (multi-kernel maximum mean discrepancy)";

    /// <summary>
    /// Gets the learned kernel weights beta of the hidden layer (index 0) or the logit layer (index 1).
    /// </summary>
    /// <param name="layer">0 for the hidden layer, 1 for the logit layer.</param>
    /// <returns>The kernel weights, one per Gaussian bandwidth, summing to one.</returns>
    public Vector<double> GetKernelWeights(int layer)
    {
        if (layer < 0 || layer >= AdaptedLayers) throw new ArgumentOutOfRangeException(nameof(layer));
        var weights = _kernelWeights ?? throw new InvalidOperationException("The model has not been trained with target-domain data.");
        return new Vector<double>(weights[layer]);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ActivateHidden(Tensor<T> preActivation) => Engine.TensorReLU(preActivation);

    /// <inheritdoc/>
    protected override Tensor<T> ActivateHiddenDerivative(Tensor<T> preActivation, Tensor<T> activation)
        => Engine.TensorGreaterThan(preActivation, NumOps.Zero);

    /// <inheritdoc/>
    protected override void InitializeAlignment(int hiddenUnits, int outputUnits, Random random)
    {
        var options = DanOptions;
        if (options.BandwidthLog2Step <= 0) throw new InvalidOperationException("BandwidthLog2Step must be positive.");
        if (options.BandwidthLog2Range < 0) throw new InvalidOperationException("BandwidthLog2Range must be non-negative.");
        int kernels = (int)Math.Floor(2.0 * options.BandwidthLog2Range / options.BandwidthLog2Step + 1e-9) + 1;
        _bandwidthMultipliers = Enumerable.Range(0, kernels)
            .Select(u => Math.Pow(2.0, -options.BandwidthLog2Range + u * options.BandwidthLog2Step))
            .ToArray();
        _kernelWeights = Enumerable.Range(0, AdaptedLayers)
            .Select(_ => Enumerable.Repeat(1.0 / kernels, kernels).ToArray())
            .ToArray();
        ResetEstimates(kernels);
    }

    /// <inheritdoc/>
    protected override DomainAlignmentGradients<T> ComputeAlignmentGradients(
        Tensor<T> sourceHidden, Tensor<T> sourceOutput, Tensor<T> targetHidden, Tensor<T> targetOutput,
        double progress, double learningRate)
    {
        var engine = Engine;
        T lambda = NumOps.FromDouble(DanOptions.AdaptationWeight);
        var (sourceHiddenGrad, targetHiddenGrad) = MkMmdGradient(0, sourceHidden, targetHidden);
        var (sourceOutputGrad, targetOutputGrad) = MkMmdGradient(1, sourceOutput, targetOutput);
        return new DomainAlignmentGradients<T>(
            sourceHiddenGrad is null ? null : engine.TensorMultiplyScalar(sourceHiddenGrad, lambda),
            sourceOutputGrad is null ? null : engine.TensorMultiplyScalar(sourceOutputGrad, lambda),
            targetHiddenGrad is null ? null : engine.TensorMultiplyScalar(targetHiddenGrad, lambda),
            targetOutputGrad is null ? null : engine.TensorMultiplyScalar(targetOutputGrad, lambda));
    }

    /// <inheritdoc/>
    protected override void OnAdaptationEpochCompleted(int epoch)
    {
        var weights = _kernelWeights ?? throw new InvalidOperationException("Kernel weights not initialized.");
        var sums = _estimateSums ?? throw new InvalidOperationException("Kernel estimates not initialized.");
        var outerSums = _estimateOuterSums ?? throw new InvalidOperationException("Kernel estimates not initialized.");
        var counts = _estimateCounts ?? throw new InvalidOperationException("Kernel estimates not initialized.");
        int kernels = weights[0].Length;

        for (int layer = 0; layer < AdaptedLayers; layer++)
        {
            if (counts[layer] < 2) continue;
            double n = counts[layer];
            var mean = sums[layer].Cast<double>().ToArray().Select(v => v / n).ToArray();
            var second = outerSums[layer].Cast<double>().ToArray();
            var solved = SolveKernelWeights(mean, second, n, DanOptions.KernelWeightRegularization);
            if (solved is not null) weights[layer] = solved;
        }

        ResetEstimates(kernels);
    }

    // Gradient of the linear-time MK-MMD estimate d^2 = (1/m) sum_i g(z_i), m = number of quad-tuples, with respect
    // to the source and target activations of one layer. Quad-tuple i pairs row i with row i + m in each domain.
    private (Tensor<T>? Source, Tensor<T>? Target) MkMmdGradient(int layer, Tensor<T> source, Tensor<T> target)
    {
        if (Math.Min(source.Shape[0], target.Shape[0]) / 2 == 0) return (null, null);
        var inverseBandwidths = InverseBandwidths(Engine.TensorConcatenate(new[] { source, target }, 0));
        var result = LinearTimeMkMmd(source, target, inverseBandwidths, KernelWeightTensor(layer));
        AccumulateEstimates(layer, result.PerKernelTerms, result.PerKernelTerms.Shape[0]);
        return (result.SourceGradient, result.TargetGradient);
    }

    /// <summary>
    /// The paper's linear-time unbiased MK-MMD estimate d_k^2 = (1/m) sum_i g_k(z_i) and its gradient with respect to
    /// both activation sets.
    /// </summary>
    /// <param name="source">Source activations; rows i and i + m form a pair.</param>
    /// <param name="target">Target activations; rows i and i + m form a pair.</param>
    /// <param name="inverseBandwidths">1 / sigma_u as a [1, kernels] row.</param>
    /// <param name="beta">The kernel weights as a [kernels, 1] column.</param>
    /// <returns>
    /// The estimate, the per-kernel terms g_u(z_i) as an [m, kernels] tensor, and the gradients (rows beyond the 2m
    /// paired ones receive zero).
    /// </returns>
    /// <remarks>
    /// With quad-tuples z_i = (s_i, s_{i+m}, t_i, t_{i+m}),
    /// g(z) = k(s, s') + k(t, t') - k(s, t') - k(s', t), and d/da k_u(a, b) = -(2 / sigma_u) k_u(a, b) (a - b).
    /// </remarks>
    internal static (T Estimate, Tensor<T> PerKernelTerms, Tensor<T> SourceGradient, Tensor<T> TargetGradient) LinearTimeMkMmd(
        Tensor<T> source, Tensor<T> target, Tensor<T> inverseBandwidths, Tensor<T> beta)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int pairs = Math.Min(source.Shape[0], target.Shape[0]) / 2;
        if (pairs == 0) throw new ArgumentException("The linear-time MK-MMD needs at least two samples per domain.");
        int width = source.Shape[1];
        var sourceA = engine.TensorSlice(source, new[] { 0, 0 }, new[] { pairs, width });
        var sourceB = engine.TensorSlice(source, new[] { pairs, 0 }, new[] { pairs, width });
        var targetA = engine.TensorSlice(target, new[] { 0, 0 }, new[] { pairs, width });
        var targetB = engine.TensorSlice(target, new[] { pairs, 0 }, new[] { pairs, width });

        var deltaSS = engine.TensorSubtract(sourceA, sourceB);
        var deltaTT = engine.TensorSubtract(targetA, targetB);
        var deltaST = engine.TensorSubtract(sourceA, targetB);
        var deltaTS = engine.TensorSubtract(sourceB, targetA);

        var kernelSS = KernelValues(deltaSS, inverseBandwidths);
        var kernelTT = KernelValues(deltaTT, inverseBandwidths);
        var kernelST = KernelValues(deltaST, inverseBandwidths);
        var kernelTS = KernelValues(deltaTS, inverseBandwidths);

        var g = engine.TensorSubtract(engine.TensorAdd(kernelSS, kernelTT), engine.TensorAdd(kernelST, kernelTS));
        T scale = numOps.FromDouble(1.0 / pairs);
        T estimate = numOps.Multiply(engine.TensorSum(engine.TensorMatMul(g, beta)), scale);

        var gradientWeights = engine.TensorMultiply(beta,
            engine.TensorMultiplyScalar(engine.TensorTranspose(inverseBandwidths), numOps.FromDouble(2.0)));
        var termSS = AnomalyTensorOps.MultiplyColumn(deltaSS, engine.TensorMatMul(kernelSS, gradientWeights));
        var termTT = AnomalyTensorOps.MultiplyColumn(deltaTT, engine.TensorMatMul(kernelTT, gradientWeights));
        var termST = AnomalyTensorOps.MultiplyColumn(deltaST, engine.TensorMatMul(kernelST, gradientWeights));
        var termTS = AnomalyTensorOps.MultiplyColumn(deltaTS, engine.TensorMatMul(kernelTS, gradientWeights));

        var gradSourceA = engine.TensorMultiplyScalar(engine.TensorSubtract(termST, termSS), scale);
        var gradSourceB = engine.TensorMultiplyScalar(engine.TensorAdd(termSS, termTS), scale);
        var gradTargetA = engine.TensorMultiplyScalar(engine.TensorNegate(engine.TensorAdd(termTT, termTS)), scale);
        var gradTargetB = engine.TensorMultiplyScalar(engine.TensorSubtract(termTT, termST), scale);

        return (estimate, g,
            PadRows(engine.TensorConcatenate(new[] { gradSourceA, gradSourceB }, 0), source.Shape[0]),
            PadRows(engine.TensorConcatenate(new[] { gradTargetA, gradTargetB }, 0), target.Shape[0]));
    }

    // k_u for every row of a difference matrix and every bandwidth: exp(-||delta||^2 / sigma_u), a [rows, kernels] tensor.
    private static Tensor<T> KernelValues(Tensor<T> delta, Tensor<T> inverseBandwidths)
    {
        var engine = AiDotNetEngine.Current;
        var squaredNorms = engine.ReduceSum(engine.TensorSquare(delta), new[] { 1 }, true);
        return engine.TensorExp(engine.TensorNegate(engine.TensorMatMul(squaredNorms, inverseBandwidths)));
    }

    // 1 / sigma_u as a [1, kernels] row, sigma_u = multiplier_u * gamma with gamma the median nonzero pairwise squared
    // distance of the mini-batch (the paper's bandwidth heuristic).
    private Tensor<T> InverseBandwidths(Tensor<T> batch)
    {
        var multipliers = _bandwidthMultipliers ?? throw new InvalidOperationException("Kernel bandwidths not initialized.");
        var distances = AnomalyTensorOps.PairwiseSquaredDistances(batch, batch).Cast<double>().ToArray()
            .Where(v => v > 0).OrderBy(v => v).ToArray();
        double gamma = distances.Length == 0 ? 1.0 : distances[distances.Length / 2];
        var inverse = multipliers.Select(m => 1.0 / (m * gamma)).ToArray();
        return new Tensor<double>(new[] { 1, inverse.Length }, new Vector<double>(inverse)).Cast<T>();
    }

    private Tensor<T> KernelWeightTensor(int layer)
    {
        var weights = _kernelWeights ?? throw new InvalidOperationException("Kernel weights not initialized.");
        var beta = weights[layer];
        return new Tensor<double>(new[] { beta.Length, 1 }, new Vector<double>(beta)).Cast<T>();
    }

    private void AccumulateEstimates(int layer, Tensor<T> g, int pairs)
    {
        var sums = _estimateSums ?? throw new InvalidOperationException("Kernel estimates not initialized.");
        var outerSums = _estimateOuterSums ?? throw new InvalidOperationException("Kernel estimates not initialized.");
        var counts = _estimateCounts ?? throw new InvalidOperationException("Kernel estimates not initialized.");
        var engine = Engine;
        sums[layer] = engine.TensorAdd(sums[layer], engine.ReduceSum(g, new[] { 0 }, false));
        outerSums[layer] = engine.TensorAdd(outerSums[layer], engine.TensorMatMul(engine.TensorTranspose(g), g));
        counts[layer] += pairs;
    }

    private void ResetEstimates(int kernels)
    {
        _estimateSums = Enumerable.Range(0, AdaptedLayers).Select(_ => new Tensor<T>(new[] { kernels })).ToArray();
        _estimateOuterSums = Enumerable.Range(0, AdaptedLayers).Select(_ => new Tensor<T>(new[] { kernels, kernels })).ToArray();
        _estimateCounts = new int[AdaptedLayers];
    }

    private static Tensor<T> PadRows(Tensor<T> gradient, int rows)
    {
        int missing = rows - gradient.Shape[0];
        if (missing == 0) return gradient;
        return AiDotNetEngine.Current.TensorConcatenate(new[] { gradient, new Tensor<T>(new[] { missing, gradient.Shape[1] }) }, 0);
    }

    /// <summary>
    /// Solves min beta^T (Q + epsilon I) beta subject to d^T beta = 1, beta &gt;= 0 by projected gradient descent and
    /// normalizes the result to sum to one. Every kernel stays in the program: one with a non-positive MMD estimate
    /// cannot satisfy the equality constraint on its own, but through its covariance with the others it can still
    /// lower the objective. Returns <c>null</c> when no kernel has a positive estimate, since then no feasible
    /// weighting exists.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A dense quadratic program over the few dozen kernel weights, solved in double precision.")]
    internal static double[]? SolveKernelWeights(double[] mean, double[] secondMoment, double count, double epsilon)
    {
        int m = mean.Length;
        if (!mean.Any(u => u > 0)) return null;
        var active = Enumerable.Range(0, m).ToArray();
        int a = active.Length;

        // Q = E[g g^T] - E[g] E[g]^T (unbiased), restricted to the active kernels, plus the ridge.
        var q = new double[a, a];
        double trace = 0;
        for (int i = 0; i < a; i++)
        {
            for (int j = 0; j < a; j++)
            {
                int u = active[i], v = active[j];
                q[i, j] = (secondMoment[u * m + v] - count * mean[u] * mean[v]) / (count - 1);
            }
            q[i, i] += epsilon;
            trace += q[i, i];
        }

        var d = active.Select(u => mean[u]).ToArray();
        double dNormSquared = d.Sum(v => v * v);
        var beta = d.Select(v => v / dNormSquared).ToArray();
        double stepSize = 1.0 / (2.0 * Math.Max(trace, 1e-12));
        var gradient = new double[a];
        for (int iteration = 0; iteration < 2000; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            for (int i = 0; i < a; i++)
            {
                double sum = 0;
                for (int j = 0; j < a; j++) sum += q[i, j] * beta[j];
                gradient[i] = 2.0 * sum;
            }

            var candidate = new double[a];
            for (int i = 0; i < a; i++) candidate[i] = beta[i] - stepSize * gradient[i];
            var projected = ProjectOntoConstraint(candidate, d);
            double change = 0;
            for (int i = 0; i < a; i++) change = Math.Max(change, Math.Abs(projected[i] - beta[i]));
            beta = projected;
            if (change < 1e-12) break;
        }

        double total = beta.Sum();
        if (!(total > 0)) return null;
        var result = new double[m];
        for (int i = 0; i < a; i++) result[active[i]] = beta[i] / total;
        return result;
    }

    // Euclidean projection onto {beta >= 0, d^T beta = 1}: beta_i = max(0, v_i - tau d_i), with tau found by bisection
    // on h(tau) = sum_i d_i max(0, v_i - tau d_i) - 1. Every term is non-increasing in tau whatever the sign of d_i
    // (a negative d_i term is zero for small tau and falls linearly after), so h is monotone; with at least one
    // positive d_i it is positive for tau -> -inf and negative for tau -> +inf, so the bracket below always closes.
    [AiDotNet.Attributes.ScalarKernel("Projection of the few dozen kernel weights onto the quadratic program's feasible set.")]
    private static double[] ProjectOntoConstraint(double[] v, double[] d)
    {
        double Constraint(double tau)
        {
            double sum = 0;
            for (int i = 0; i < v.Length; i++) sum += d[i] * Math.Max(0, v[i] - tau * d[i]);
            return sum - 1.0;
        }

        double low = -1.0, high = 1.0;
        while (Constraint(low) < 0) low *= 2.0;
        while (Constraint(high) > 0) high *= 2.0;
        for (int iteration = 0; iteration < 200; iteration++)
        {
            double mid = 0.5 * (low + high);
            if (Constraint(mid) > 0) low = mid; else high = mid;
        }

        double tauStar = 0.5 * (low + high);
        var result = new double[v.Length];
        for (int i = 0; i < v.Length; i++) result[i] = Math.Max(0, v[i] - tauStar * d[i]);
        return result;
    }
}
