using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides tape-differentiable policy distribution computations for reinforcement learning.
/// All methods are engine-routed so gradients flow through the gradient tape; the calling
/// agent passes its own <see cref="IEngine"/> so the helper never reaches for a static
/// <c>AiDotNetEngine.Current</c> (which would break per-call engine overrides, DI in
/// serving / dashboard scenarios, and test-time engine isolation).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <b>For Beginners:</b> In reinforcement learning, the agent's "policy" is a probability
/// distribution over actions. To train the policy, we need to compute:
/// - <b>Log-probability:</b> How likely was the action the agent took? (used in policy gradient)
/// - <b>Entropy:</b> How "spread out" is the distribution? (used to encourage exploration)
///
/// These computations must use engine operations (not scalar math) so that the gradient
/// tape can automatically compute how to adjust the policy network's weights.
///
/// <b>Discrete actions:</b> The network outputs logits (raw scores) for each action.
/// We apply softmax to get probabilities, then take log of the selected action's probability.
///
/// <b>Continuous actions:</b> The network outputs mean and log-standard-deviation for a
/// Gaussian (normal) distribution. The log-probability follows the Gaussian formula.
/// </remarks>
public static class PolicyDistributionHelper<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private const double GaussianLogConst = -0.91893853320467274178; // -0.5 * ln(2 * pi)
    private const double GaussianEntropyConst = 1.41893853320467274178; // 0.5 * (1 + ln(2 * pi))

    private static bool CanUseCpuFastPath(IEngine engine)
        => engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null;

    private static bool IsDenseHost(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    private static bool IsFiniteDouble(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>
    /// Computes log-probabilities for discrete actions from logits using engine ops.
    /// </summary>
    /// <param name="engine">The agent's <see cref="IEngine"/> (typically <c>this.Engine</c>
    /// from a <see cref="NeuralNetworks.NeuralNetworkBase{T}"/>-derived agent) so tape
    /// routing matches the surrounding forward pass.</param>
    /// <param name="logits">Network output logits [batchSize, numActions].</param>
    /// <param name="actionIndices">Selected action index per sample [batchSize].</param>
    /// <returns>Log-probabilities tensor [batchSize] — tape-differentiable.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This converts raw network scores into log-probabilities:
    /// 1. Apply softmax to get probabilities that sum to 1
    /// 2. Take the log of the probability of the action that was actually taken
    /// 3. The result tells us "how surprising was this action under the current policy?"
    ///
    /// A log-probability of 0 means probability = 1 (the agent was certain).
    /// A very negative log-probability means the action was unlikely.
    /// </remarks>
    public static Tensor<T> ComputeDiscreteLogProb(IEngine engine, Tensor<T> logits, int[] actionIndices)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (actionIndices is null) throw new ArgumentNullException(nameof(actionIndices));

        int batchSize = actionIndices.Length;
        int numActions = logits.Shape.Length > 1 ? logits.Shape[1] : logits.Length;
        int logitsBatch = logits.Shape.Length > 1 ? logits.Shape[0] : 1;
        if (batchSize != logitsBatch)
        {
            throw new ArgumentException(
                $"actionIndices length ({batchSize}) must match logits batch size ({logitsBatch}).",
                nameof(actionIndices));
        }

        if (CanUseCpuFastPath(engine) && IsDenseHost(logits) && numActions > 0 && logits.Shape.Length <= 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            for (int i = 0; i < batchSize; i++)
            {
                int idx = actionIndices[i];
                if ((uint)idx >= (uint)numActions)
                {
                    throw new ArgumentOutOfRangeException(
                        nameof(actionIndices),
                        $"Action index {idx} at sample {i} is outside [0, {numActions - 1}].");
                }
            }

            var fastLogits2D = logits.Shape.Length == 1 ? engine.Reshape(logits, new[] { 1, numActions }) : logits;
            var fastLogProbs = engine.TensorLogSoftmax(fastLogits2D, axis: 1);
            if (IsDenseHost(fastLogProbs))
            {
                var gathered = new Tensor<T>(new[] { batchSize });
                ref T srcRef = ref MemoryMarshal.GetReference(fastLogProbs.AsSpan());
                ref T dstRef = ref MemoryMarshal.GetReference(gathered.AsWritableSpan());
                for (int b = 0; b < batchSize; b++)
                {
                    Unsafe.Add(ref dstRef, b) = Unsafe.Add(ref srcRef, b * numActions + actionIndices[b]);
                }
                return gathered;
            }
        }

        var maskData = new T[batchSize * numActions];
        for (int i = 0; i < batchSize; i++)
        {
            int idx = actionIndices[i];
            if ((uint)idx >= (uint)numActions)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(actionIndices),
                    $"Action index {idx} at sample {i} is outside [0, {numActions - 1}].");
            }
            maskData[i * numActions + idx] = NumOps.One;
        }

        var logits2D = logits.Shape.Length == 1 ? engine.Reshape(logits, [1, numActions]) : logits;
        var logProbs = engine.TensorLogSoftmax(logits2D, axis: 1);
        var mask = new Tensor<T>(maskData, [batchSize, numActions]);
        return SelectDiscreteLogProbFromLogProbs(engine, logProbs, mask);
    }

    /// <summary>
    /// Selects per-sample log-probabilities using a validated one-hot action mask without multiplying
    /// unselected <c>-Infinity</c> lanes by zero (which produces IEEE-754 <c>NaN</c> in forward/backward).
    /// </summary>
    internal static Tensor<T> SelectDiscreteLogProbFromLogProbs(
        IEngine engine,
        Tensor<T> logProbs,
        Tensor<T> oneHotActions)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (logProbs is null) throw new ArgumentNullException(nameof(logProbs));
        if (oneHotActions is null) throw new ArgumentNullException(nameof(oneHotActions));

        var zeros = engine.TensorZerosLike(logProbs);
        var selected = engine.TensorWhere(oneHotActions, logProbs, zeros);
        return engine.ReduceSum(selected, [1], keepDims: false);
    }

    /// <summary>
    /// Computes entropy of a discrete distribution from logits using engine ops.
    /// </summary>
    /// <param name="engine">The agent's <see cref="IEngine"/>.</param>
    /// <param name="logits">Network output logits [batchSize, numActions].</param>
    /// <returns>Entropy tensor [batchSize] — tape-differentiable.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Entropy measures how "uncertain" the policy is:
    /// - High entropy = the agent considers many actions equally likely (exploring)
    /// - Low entropy = the agent strongly prefers one action (exploiting)
    ///
    /// We add entropy as a bonus to the loss to encourage the agent to keep exploring
    /// rather than getting stuck always choosing the same action.
    ///
    /// Formula: H = -sum(p * log(p)) for each action probability p, using the convention 0 * log(0) = 0.
    /// </remarks>
    public static Tensor<T> ComputeDiscreteEntropy(IEngine engine, Tensor<T> logits)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (logits is null) throw new ArgumentNullException(nameof(logits));

        int actionAxis = logits.Shape.Length > 1 ? 1 : 0;
        if (CanUseCpuFastPath(engine) && IsDenseHost(logits) && logits.Shape.Length == 2
            && logits._shape[1] > 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (TryComputeDiscreteEntropyCpu(logits, logits._shape[0], logits._shape[1], out var fastEnt))
            {
                return fastEnt;
            }
        }

        var logProbs = engine.TensorLogSoftmax(logits, axis: actionAxis);
        return ComputeDiscreteEntropyFromLogProbs(engine, logProbs);
    }

    /// <summary>
    /// Computes discrete entropy directly from log-softmax outputs while gating zero-probability lanes via
    /// <see cref="IEngine.TensorWhere{T}(Tensor{T}, Tensor{T}, Tensor{T})"/> so masked or underflowed
    /// <c>-Infinity</c> log-probabilities never evaluate <c>0 * (-Infinity) = NaN</c> in forward or backward.
    /// </summary>
    internal static Tensor<T> ComputeDiscreteEntropyFromLogProbs(IEngine engine, Tensor<T> logProbs)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (logProbs is null) throw new ArgumentNullException(nameof(logProbs));

        if (CanUseCpuFastPath(engine) && IsDenseHost(logProbs) && logProbs.Shape.Length == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ComputeDiscreteEntropyFromLogProbsCpu(logProbs, logProbs._shape[0], logProbs._shape[1]);
        }

        var finiteMask = TensorFiniteness.FiniteMask(engine, logProbs);
        var zeros = engine.TensorZerosLike(logProbs);
        var safeLogProbs = engine.TensorWhere(finiteMask, logProbs, zeros);
        var safeProbs = engine.TensorWhere(finiteMask, engine.TensorExp(safeLogProbs), zeros);
        var pLogP = engine.TensorMultiply(safeProbs, safeLogProbs);
        var negPLogP = engine.TensorNegate(pLogP);

        // Sum over action dimension (axis 1) to get per-sample entropy
        if (negPLogP.Shape.Length > 1)
        {
            return engine.ReduceSum(negPLogP, [1], keepDims: false);
        }

        // Single sample — sum all
        var allAxes = Enumerable.Range(0, negPLogP.Shape.Length).ToArray();
        return engine.ReduceSum(negPLogP, allAxes, keepDims: false);
    }

    /// <summary>
    /// Computes log-probabilities for continuous (Gaussian) actions using engine ops.
    /// </summary>
    /// <param name="engine">The agent's <see cref="IEngine"/>.</param>
    /// <param name="means">Gaussian means from network [batchSize, actionSize].</param>
    /// <param name="logStds">Log standard deviations [batchSize, actionSize].</param>
    /// <param name="actions">Actions taken [batchSize, actionSize].</param>
    /// <returns>Total log-probability per sample [batchSize] — tape-differentiable.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> For continuous actions (like steering angles or forces),
    /// the policy outputs a Gaussian (bell curve) distribution for each action dimension.
    ///
    /// The network outputs:
    /// - <b>Mean (μ):</b> The center of the bell curve — the "preferred" action
    /// - <b>Log-std (log σ):</b> How wide the bell curve is — how much to explore
    ///
    /// The log-probability tells us how likely the actual action was under this distribution:
    /// log p(a) = -0.5 * ((a - μ)/σ)² - log(σ) - 0.5 * log(2π)
    ///
    /// This is summed across all action dimensions for the total log-probability.
    /// </remarks>
    public static Tensor<T> ComputeGaussianLogProb(IEngine engine, Tensor<T> means, Tensor<T> logStds, Tensor<T> actions)
    {
        // log_prob = -0.5 * ((action - mean) / std)^2 - log_std - 0.5 * log(2π)
        if (CanUseCpuFastPath(engine) && IsDenseHost(means) && IsDenseHost(logStds) && IsDenseHost(actions)
            && means._shape.Length == 2 && logStds._shape.Length == 2 && actions._shape.Length == 2
            && means._shape[0] == logStds._shape[0] && means._shape[0] == actions._shape[0]
            && means._shape[1] == logStds._shape[1] && means._shape[1] == actions._shape[1]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ComputeGaussianLogProbCpu(means, logStds, actions, means._shape[0], means._shape[1], 0.0, squashed: false);
        }

        var stds = engine.TensorExp(logStds);
        var safeStds = engine.TensorAddScalar(stds, NumOps.FromDouble(1e-8));
        var diff = engine.TensorSubtract(actions, means);
        var normalized = engine.TensorDivide(diff, safeStds);
        var normalizedSq = engine.TensorMultiply(normalized, normalized);
        var halfNormSq = engine.TensorMultiplyScalar(normalizedSq, NumOps.FromDouble(-0.5));

        var logStdTerm = engine.TensorNegate(logStds);
        var constTerm = NumOps.FromDouble(-0.5 * Math.Log(2.0 * Math.PI));

        var perElement = engine.TensorAdd(halfNormSq, engine.TensorAddScalar(logStdTerm, constTerm));

        // Sum over action dimensions to get total log-prob per sample
        if (perElement.Shape.Length > 1)
        {
            return engine.ReduceSum(perElement, [1], keepDims: false);
        }

        var allAxes = Enumerable.Range(0, perElement.Shape.Length).ToArray();
        return engine.ReduceSum(perElement, allAxes, keepDims: false);
    }

    /// <summary>
    /// Computes entropy of a Gaussian distribution using engine ops.
    /// </summary>
    /// <param name="engine">The agent's <see cref="IEngine"/>.</param>
    /// <param name="logStds">Log standard deviations [batchSize, actionSize].</param>
    /// <returns>Entropy per sample [batchSize] — tape-differentiable.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> For a Gaussian distribution, entropy depends only on
    /// the standard deviation (width of the bell curve), not the mean.
    ///
    /// Formula: H = 0.5 * log(2πe) + log_std (per dimension), summed across dimensions.
    ///
    /// Higher entropy = wider bell curves = more exploration.
    /// </remarks>
    public static Tensor<T> ComputeGaussianEntropy(IEngine engine, Tensor<T> logStds)
    {
        // H = 0.5 * log(2πe) + log_std = 0.5 * (1 + log(2π)) + log_std
        if (CanUseCpuFastPath(engine) && IsDenseHost(logStds) && logStds._shape.Length == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int batch = logStds._shape[0];
            int actionSize = logStds._shape[1];
            var result = new Tensor<T>(new[] { batch });
            double baseEnt = actionSize * GaussianEntropyConst;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logStds.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int b = 0; b < batch; b++)
                {
                    int row = b * actionSize;
                    double sum = baseEnt;
                    for (int j = 0; j < actionSize; j++)
                    {
                        sum += Unsafe.Add(ref src, row + j);
                    }
                    Unsafe.Add(ref dst, b) = sum;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logStds.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int b = 0; b < batch; b++)
                {
                    int row = b * actionSize;
                    double sum = baseEnt;
                    for (int j = 0; j < actionSize; j++)
                    {
                        sum += Unsafe.Add(ref src, row + j);
                    }
                    Unsafe.Add(ref dst, b) = (float)sum;
                }
            }
            return result;
        }

        var halfLogTwoPiE = NumOps.FromDouble(0.5 * (1.0 + Math.Log(2.0 * Math.PI)));
        var perElement = engine.TensorAddScalar(logStds, halfLogTwoPiE);

        if (perElement.Shape.Length > 1)
        {
            return engine.ReduceSum(perElement, [1], keepDims: false);
        }

        var allAxes = Enumerable.Range(0, perElement.Shape.Length).ToArray();
        return engine.ReduceSum(perElement, allAxes, keepDims: false);
    }

    /// <summary>
    /// Bounded action <c>a = scale * tanh(u)</c> for a squashed Gaussian policy — tape-differentiable.
    /// </summary>
    /// <param name="engine">The agent's <see cref="IEngine"/>.</param>
    /// <param name="preSquashActions">Pre-squash samples <c>u</c> [batchSize, actionSize].</param>
    /// <param name="scale">Half-width of the action interval, so the result lies in <c>(-scale, scale)</c>.</param>
    /// <remarks>
    /// <b>For Beginners:</b> A Gaussian can return any number at all, but a real actuator (or a trading
    /// position) has limits. Passing the sample through tanh squeezes it into a fixed range without
    /// clipping, so the policy can still be trained by gradients everywhere.
    /// </remarks>
    internal static Tensor<T> SquashAction(IEngine engine, Tensor<T> preSquashActions, double scale)
    {
        ValidateActionScale(scale);

        // Scaling unconditionally rather than testing scale == 1: multiplying by one is an identity, so
        // the guard would only trade an exact floating-point comparison for a negligible multiply.
        return engine.TensorMultiplyScalar(engine.TensorTanh(preSquashActions), NumOps.FromDouble(scale));
    }

    /// <summary>
    /// Log-probability of a tanh-squashed (and optionally scaled) Gaussian action — the bounded-action
    /// density from Soft Actor-Critic, Haarnoja et al. 2018, Appendix C.
    /// </summary>
    /// <param name="engine">The agent's <see cref="IEngine"/>.</param>
    /// <param name="means">Pre-squash means <c>mu</c> [batchSize, actionSize].</param>
    /// <param name="logStds">Pre-squash log standard deviations [batchSize, actionSize].</param>
    /// <param name="preSquashActions">The sampled <c>u</c> the action came from [batchSize, actionSize].</param>
    /// <param name="scale">The same half-width passed to <see cref="SquashAction"/>.</param>
    /// <returns>Total log-probability per sample [batchSize] — tape-differentiable.</returns>
    /// <remarks>
    /// <para>
    /// Squashing changes the density, so the Gaussian log-probability alone is wrong for the bounded
    /// action. The change-of-variables correction (Eq. 20/21) is
    /// <c>log pi(a|s) = log mu(u|s) - sum_i log(1 - tanh^2(u_i))</c>, and a constant scale divides the
    /// density once per dimension, contributing a further <c>-D * log(scale)</c>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Squeezing a bell curve into a fixed range piles up probability near the
    /// edges. This term accounts for that, so "how likely was this action" stays honest — without it the
    /// entropy bonus is measured against the wrong distribution and the temperature drifts.
    /// </para>
    /// </remarks>
    internal static Tensor<T> ComputeSquashedGaussianLogProb(
        IEngine engine, Tensor<T> means, Tensor<T> logStds, Tensor<T> preSquashActions, double scale)
    {
        ValidateActionScale(scale);

        if (CanUseCpuFastPath(engine) && IsDenseHost(means) && IsDenseHost(logStds) && IsDenseHost(preSquashActions)
            && means._shape.Length == 2 && logStds._shape.Length == 2 && preSquashActions._shape.Length == 2
            && means._shape[0] == logStds._shape[0] && means._shape[0] == preSquashActions._shape[0]
            && means._shape[1] == logStds._shape[1] && means._shape[1] == preSquashActions._shape[1]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            double scaleTerm = -preSquashActions._shape[1] * Math.Log(scale);
            return ComputeGaussianLogProbCpu(means, logStds, preSquashActions, means._shape[0], means._shape[1], scaleTerm, squashed: true);
        }

        var gaussianLogProb = ComputeGaussianLogProb(engine, means, logStds, preSquashActions);

        // -sum_i log(1 - tanh^2(u_i)). The epsilon keeps a saturated tanh from producing log(0).
        // 1 - tanh^2(u) is evaluated as sech^2(u) = 4e / (1 + e)^2 with e = exp(-2|u|): no cancellation, so a
        // float tensor gets it to float accuracy even where tanh rounds to 1 (|u| >~ 9), and the eager CPU path
        // (SquashJacobianTerm) gives the same value. e lies in (0, 1], so neither pass overflows.
        var e = engine.TensorExp(engine.TensorMultiplyScalar(engine.TensorAbs(preSquashActions), NumOps.FromDouble(-2.0)));
        var onePlusE = engine.TensorAddScalar(e, NumOps.One);
        var sechSquared = engine.TensorDivide(
            engine.TensorMultiplyScalar(e, NumOps.FromDouble(4.0)), engine.TensorSquare(onePlusE));
        var logJacobian = engine.TensorLog(
            engine.TensorAddScalar(sechSquared, NumOps.FromDouble(1e-6)));

        var summedJacobian = logJacobian.Shape.Length > 1
            ? engine.ReduceSum(logJacobian, [1], keepDims: false)
            : engine.ReduceSum(
                logJacobian, Enumerable.Range(0, logJacobian.Shape.Length).ToArray(), keepDims: false);

        var corrected = engine.TensorSubtract(gaussianLogProb, summedJacobian);

        int actionSize = preSquashActions.Shape.Length > 1
            ? preSquashActions.Shape[preSquashActions.Shape.Length - 1]
            : preSquashActions.Length;

        // log(1) is 0, so an unscaled policy is unaffected and no float comparison is needed.
        return engine.TensorAddScalar(corrected, NumOps.FromDouble(-actionSize * Math.Log(scale)));
    }
    /// <summary>
    /// Computes per-sample action log-probabilities and distribution entropies for either a continuous
    /// diagonal-Gaussian policy (<c>[batchSize, 2 * actionSize]</c> containing means followed by log-stds)
    /// or a discrete categorical policy (<c>[batchSize, numActions]</c> logits).
    /// </summary>
    internal static (Tensor<T> LogProbs, Tensor<T> Entropy) ComputePolicyLogProbAndEntropy(
        IEngine engine,
        Tensor<T> policyOutput,
        bool isContinuous,
        int batchSize,
        int actionSize,
        Tensor<T>? continuousActions,
        int[] discreteActionIndices)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (policyOutput is null) throw new ArgumentNullException(nameof(policyOutput));

        if (isContinuous)
        {
            var means = engine.TensorSlice(policyOutput, [0, 0], [batchSize, actionSize]);
            var logStds = engine.TensorSlice(policyOutput, [0, actionSize], [batchSize, actionSize]);
            var actions = continuousActions ?? throw new InvalidOperationException("Continuous actions tensor is required for continuous policies.");
            return (
                ComputeGaussianLogProb(engine, means, logStds, actions),
                ComputeGaussianEntropy(engine, logStds));
        }

        return (
            ComputeDiscreteLogProb(engine, policyOutput, discreteActionIndices),
            ComputeDiscreteEntropy(engine, policyOutput));
    }

    /// <summary>
    /// Computes the negated entropy-regularized policy objective <c>-mean(surrogateObjective) - entropyCoefficient * mean(entropy)</c>
    /// shared by advantage actor-critic (A2C, A3C) and proximal policy optimization (PPO).
    /// </summary>
    internal static Tensor<T> ComputeEntropyRegularizedPolicyLoss(
        IEngine engine,
        Tensor<T> surrogateObjective,
        Tensor<T> entropy,
        T entropyCoefficient)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (surrogateObjective is null) throw new ArgumentNullException(nameof(surrogateObjective));
        if (entropy is null) throw new ArgumentNullException(nameof(entropy));

        var objectiveAxes = Enumerable.Range(0, surrogateObjective.Shape.Length).ToArray();
        var entropyAxes = Enumerable.Range(0, entropy.Shape.Length).ToArray();
        var meanObjective = engine.ReduceMean(surrogateObjective, objectiveAxes, keepDims: false);
        var meanEntropy = engine.ReduceMean(entropy, entropyAxes, keepDims: false);
        return engine.TensorNegate(engine.TensorAdd(meanObjective, engine.TensorMultiplyScalar(meanEntropy, entropyCoefficient)));
    }

    /// <summary>
    /// Rejects a scale that cannot describe a valid action range.
    /// </summary>
    /// <remarks>
    /// Zero collapses every action onto the origin and sends the log-probability to infinity via
    /// -D*log(scale); negative, NaN and infinite scales produce invalid actions or a non-finite
    /// density. Failing here beats propagating a silent NaN into the temperature update.
    /// </remarks>
    private static void ValidateActionScale(double scale)
    {
        if (double.IsNaN(scale) || double.IsInfinity(scale) || scale <= 0.0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(scale), scale,
                "Action scale must be a finite positive value; it divides the squashed density once "
                + "per action dimension, so zero or a non-finite scale yields an undefined log-probability.");
        }
    }

    private static bool TryComputeDiscreteEntropyCpu(Tensor<T> logits, int batchSize, int numActions, out Tensor<T> result)
    {
        result = new Tensor<T>(new[] { batchSize });
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int b = 0; b < batchSize; b++)
            {
                int row = b * numActions;
                double max = Unsafe.Add(ref src, row);
                for (int j = 1; j < numActions; j++)
                {
                    double v = Unsafe.Add(ref src, row + j);
                    if (v > max || double.IsNaN(v)) max = v;
                }
                if (!IsFiniteDouble(max)) return false;

                double sumExp = 0.0;
                double sumExpShift = 0.0;
                for (int j = 0; j < numActions; j++)
                {
                    double shift = Unsafe.Add(ref src, row + j) - max;
                    if (IsFiniteDouble(shift))
                    {
                        double e = Math.Exp(shift);
                        sumExp += e;
                        sumExpShift += e * shift;
                    }
                }
                Unsafe.Add(ref dst, b) = Math.Log(sumExp) - sumExpShift / sumExp;
            }
            return true;
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int b = 0; b < batchSize; b++)
            {
                int row = b * numActions;
                double max = Unsafe.Add(ref src, row);
                for (int j = 1; j < numActions; j++)
                {
                    double v = Unsafe.Add(ref src, row + j);
                    if (v > max || double.IsNaN(v)) max = v;
                }
                if (!IsFiniteDouble(max)) return false;

                double sumExp = 0.0;
                double sumExpShift = 0.0;
                for (int j = 0; j < numActions; j++)
                {
                    double shift = Unsafe.Add(ref src, row + j) - max;
                    if (IsFiniteDouble(shift))
                    {
                        double e = Math.Exp(shift);
                        sumExp += e;
                        sumExpShift += e * shift;
                    }
                }
                Unsafe.Add(ref dst, b) = (float)(Math.Log(sumExp) - sumExpShift / sumExp);
            }
            return true;
        }
    }

    private static Tensor<T> ComputeDiscreteEntropyFromLogProbsCpu(Tensor<T> logProbs, int batchSize, int numActions)
    {
        var result = new Tensor<T>(new[] { batchSize });
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logProbs.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int b = 0; b < batchSize; b++)
            {
                int row = b * numActions;
                double ent = 0.0;
                for (int j = 0; j < numActions; j++)
                {
                    double lp = Unsafe.Add(ref src, row + j);
                    if (IsFiniteDouble(lp))
                    {
                        ent -= Math.Exp(lp) * lp;
                    }
                }
                Unsafe.Add(ref dst, b) = ent;
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logProbs.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int b = 0; b < batchSize; b++)
            {
                int row = b * numActions;
                double ent = 0.0;
                for (int j = 0; j < numActions; j++)
                {
                    double lp = Unsafe.Add(ref src, row + j);
                    if (IsFiniteDouble(lp))
                    {
                        ent -= Math.Exp(lp) * lp;
                    }
                }
                Unsafe.Add(ref dst, b) = (float)ent;
            }
        }
        return result;
    }

    /// <summary>
    /// log(1 - tanh^2(u) + 1e-6), with 1 - tanh^2(u) taken as sech^2(u) = 4e / (1 + e)^2, e = exp(-2|u|):
    /// the same cancellation-free form the engine path uses.
    /// </summary>
    private static double SquashJacobianTerm(double u)
    {
        double e = Math.Exp(-2.0 * Math.Abs(u));
        double onePlusE = 1.0 + e;
        return Math.Log(4.0 * e / (onePlusE * onePlusE) + 1e-6);
    }

    private static Tensor<T> ComputeGaussianLogProbCpu(
        Tensor<T> means, Tensor<T> logStds, Tensor<T> actions, int batch, int actionSize, double scaleTerm, bool squashed)
    {
        var result = new Tensor<T>(new[] { batch });
        double rowConst = actionSize * GaussianLogConst + scaleTerm;
        if (typeof(T) == typeof(double))
        {
            ref double rm = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(means.AsSpan()));
            ref double rl = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logStds.AsSpan()));
            ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(actions.AsSpan()));
            ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int b = 0; b < batch; b++)
            {
                int row = b * actionSize;
                double sum = rowConst;
                for (int j = 0; j < actionSize; j++)
                {
                    int idx = row + j;
                    double ls = Unsafe.Add(ref rl, idx);
                    double a = Unsafe.Add(ref ra, idx);
                    double std = Math.Exp(ls) + 1e-8;
                    double z = (a - Unsafe.Add(ref rm, idx)) / std;
                    sum += -0.5 * z * z - ls;
                    if (squashed)
                    {
                        sum -= SquashJacobianTerm(a);
                    }
                }
                Unsafe.Add(ref rd, b) = sum;
            }
        }
        else
        {
            ref float rm = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(means.AsSpan()));
            ref float rl = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logStds.AsSpan()));
            ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(actions.AsSpan()));
            ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int b = 0; b < batch; b++)
            {
                int row = b * actionSize;
                double sum = rowConst;
                for (int j = 0; j < actionSize; j++)
                {
                    int idx = row + j;
                    double ls = Unsafe.Add(ref rl, idx);
                    double a = Unsafe.Add(ref ra, idx);
                    double std = Math.Exp(ls) + 1e-8;
                    double z = (a - Unsafe.Add(ref rm, idx)) / std;
                    sum += -0.5 * z * z - ls;
                    if (squashed)
                    {
                        sum -= SquashJacobianTerm(a);
                    }
                }
                Unsafe.Add(ref rd, b) = (float)sum;
            }
        }
        return result;
    }
}
