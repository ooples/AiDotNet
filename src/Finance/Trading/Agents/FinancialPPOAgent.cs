using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.ReinforcementLearning;
using AiDotNet.LossFunctions;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.Finance.Trading.Agents;

/// <summary>
/// Proximal Policy Optimization (Schulman et al. 2017) for trading: the clipped surrogate objective trained over a
/// fixed-length rollout, as the paper and its reference code (OpenAI Baselines <c>ppo1</c>) define it.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>The algorithm (paper, Algorithm 1 and §5):</b> act for <c>T</c> steps (<see cref="FinancialPPOAgentOptions{T}.RolloutLength"/>,
/// across episode boundaries), estimate advantages with GAE(λ), then optimize
/// <c>L = L^CLIP − c₂·S + c₁·L^VF</c> for K epochs of minibatch Adam over that rollout.
/// <c>L^CLIP = E[min(r·Â, clip(r, 1 − ε, 1 + ε)·Â)]</c> with <c>r = π(a|s) / π_old(a|s)</c>.
/// </para>
/// <para>
/// <b>Defaults are the paper's MuJoCo setting (Table 3)</b>, the one for separate fully-connected policy and value
/// networks, which this agent builds: T = 2048, Adam step size 3e-4, 10 epochs, minibatch 64, γ = 0.99, λ = 0.95,
/// ε = 0.2, no entropy bonus. Baselines' <c>ppo1</c> fills what the paper leaves open: two 64-unit tanh layers
/// with normc initialization (0.01 on the policy head), a Gaussian policy with a learned state-independent log
/// standard deviation for continuous actions, observations standardized by running statistics (updated once per
/// rollout) and clipped to ±5, advantages standardized over the rollout, one Adam (ε = 1e-5) over both networks, and
/// the value loss added at weight 1. CleanRL's additions are options: an entropy bonus
/// (<see cref="TradingAgentOptions{T}.EntropyCoefficient"/>) and global gradient-norm clipping
/// (<see cref="FinancialPPOAgentOptions{T}.MaxGradientNorm"/>).
/// </para>
/// <para><b>For Beginners:</b> PPO improves its trading policy in small, safe steps: it collects a batch of experience,
/// then updates the policy several times on that batch, but stops any action's probability from moving too far from
/// where it was when the batch was collected. That keeps one unlucky batch from wrecking a policy that was working.</para>
/// </remarks>
/// <example>
/// <code>
/// var options = new FinancialPPOAgentOptions&lt;double&gt; { StateSize = 30, ActionSize = 3 };
/// var agent = new FinancialPPOAgent&lt;double&gt;(
///     new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 30, outputSize: 3),
///     new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 30, outputSize: 1),
///     options);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Proximal Policy Optimization Algorithms", "https://arxiv.org/abs/1707.06347", Year = 2017, Authors = "John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 3e-4, ReferenceBatchSize = 64,
                Source = "Schulman et al. 2017, Table 3: the Adam stepsize is 3e-4 with a minibatch "
                        + "size of 64 over 10 epochs at a horizon of 2048, for the MuJoCo "
                        + "one-million-timestep benchmark. The Roboschool table leaves the stepsize "
                        + "blank, so only the MuJoCo row is declared.")]
public partial class FinancialPPOAgent<T> : TradingAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>,
    IMaskableAgent<T>
{
    #region Fields

    // Baselines' RunningMeanStd: the sum starts at 0, the sum of squares and the count at epsilon = 1e-2, and the
    // variance is floored at 1e-2. Before any update the statistics are mean 0, standard deviation 1.
    private const double ObservationStatisticsEpsilon = 1e-2;

    private readonly TradingAgentOptions<T> _options;
    private readonly FinancialPPOAgentOptions<T> _ppoOptions;
    private readonly INeuralNetwork<T> _actor;
    private readonly INeuralNetwork<T> _critic;
    // The constructor's arguments, kept under their names so a clone can replay the constructor.
    private readonly NeuralNetworkArchitecture<T> _actorArchitecture;
    private readonly NeuralNetworkArchitecture<T> _criticArchitecture;
    // The continuous policy's log standard deviation, one per action dimension (Baselines' "logstd", zeros at init);
    // null for a discrete policy. Trained with the networks by the same optimizer.
    [TrainableParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private readonly Tensor<T>? _logStd;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly Random _random;

    // Running sums in double whatever T is: a sum of squares outgrows a narrow T (Half overflows at 65504 -- value 10
    // over one 2048-step rollout is 204800) and would leave every later standard deviation infinite.
    private double[]? _observationSum;
    private double[]? _observationSumOfSquares;
    private double _observationCount = ObservationStatisticsEpsilon;
    // The critic's own statistics when it has privileged inputs (PrivilegedCriticInputSize > 0); unused otherwise.
    private double[]? _criticObservationSum;
    private double[]? _criticObservationSumOfSquares;
    private double _criticObservationCount = ObservationStatisticsEpsilon;

    // The rollout: raw observations (normalized at update time, under the statistics the update uses), the actions,
    // rewards, value predictions made when each step was taken, episode ends and legal-action masks.
    [Scratch] private readonly List<Vector<T>> _states = new();
    [Scratch] private readonly List<Vector<T>> _actions = new();
    [Scratch] private readonly List<T> _rewards = new();
    [Scratch] private readonly List<T> _values = new();
    [Scratch] private readonly List<bool> _dones = new();
    [Scratch] private readonly List<bool[]?> _stepMasks = new();
    [Scratch] private Vector<T>? _lastNextState;
    // The critic's raw inputs (observation + privileged values) when the critic is asymmetric; empty otherwise.
    [Scratch] private readonly List<Vector<T>> _criticStates = new();
    [Scratch] private Vector<T>? _lastNextCriticState;

    [Scratch] private Vector<T>? _lastActionRawState;
    [Scratch] private Vector<T>? _lastActionVector;
    [Scratch] private bool[]? _lastActionMask;

    private bool _maskingInUse;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int FeatureCount => TradingOptions.StateSize;

    /// <summary>The number of steps collected since the last update.</summary>
    public int RolloutCount => _states.Count;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a PPO agent from its policy (actor) and value (critic) architectures.
    /// </summary>
    /// <param name="actorArchitecture">The policy network: <c>StateSize</c> inputs and <c>ActionSize</c> outputs (action
    /// logits, or the Gaussian's means for continuous actions). Left without layers, the agent builds Baselines' policy:
    /// the <see cref="TradingAgentOptions{T}.HiddenLayers"/> widths with tanh, normc-initialized, 0.01 on the head.</param>
    /// <param name="criticArchitecture">The value network: <c>StateSize</c> inputs and one output. Left without layers,
    /// the same hidden widths with a normc(1.0) head.</param>
    /// <param name="options">The agent's options; pass <see cref="FinancialPPOAgentOptions{T}"/> for PPO's own.</param>
    public FinancialPPOAgent(
        NeuralNetworkArchitecture<T> actorArchitecture,
        NeuralNetworkArchitecture<T> criticArchitecture,
        TradingAgentOptions<T> options)
        : base(options)
    {
        _options = options;
        // Plain trading options have no PPO section, but their BatchSize is still PPO's minibatch size.
        _ppoOptions = options as FinancialPPOAgentOptions<T> ?? new FinancialPPOAgentOptions<T> { MiniBatchSize = options.BatchSize };
        ValidatePpoOptions(_ppoOptions);

        EnsurePpoDefaultLayers(actorArchitecture, options.StateSize, options.ActionSize, headColumnNorm: 0.01);
        if (_ppoOptions.PrivilegedCriticInputSize < 0)
            throw new ArgumentOutOfRangeException(nameof(options), _ppoOptions.PrivilegedCriticInputSize,
                "PrivilegedCriticInputSize must be zero or positive.");
        EnsurePpoDefaultLayers(criticArchitecture, options.StateSize + _ppoOptions.PrivilegedCriticInputSize, 1, headColumnNorm: 1.0);

        _actorArchitecture = actorArchitecture;
        _criticArchitecture = criticArchitecture;
        // The networks do not clip their own gradients: the update clips only when MaxGradientNorm asks it to.
        var networkOptions = new AiDotNet.NeuralNetworks.Options.NeuralNetworkDefaultOptions { MaxGradNorm = 0.0 };
        var actor = new NeuralNetwork<T>(actorArchitecture, lossFunction: new MeanSquaredErrorLoss<T>(), options: networkOptions);
        _actor = actor;
        _critic = new NeuralNetwork<T>(criticArchitecture, lossFunction: new MeanSquaredErrorLoss<T>(), options: networkOptions);
        if (options.ContinuousActions) _logStd = new Tensor<T>([options.ActionSize]);
        _optimizer = CreatePpoOptimizer(actor, options, _ppoOptions);

        Networks.Add(_actor);
        Networks.Add(_critic);
        _random = options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    private static void ValidatePpoOptions(FinancialPPOAgentOptions<T> o)
    {
        if (o.RolloutLength < 2)
            throw new ArgumentOutOfRangeException(nameof(o.RolloutLength), o.RolloutLength,
                "The rollout must hold at least two steps: its advantages are standardized by their standard deviation.");
        if (o.MiniBatchSize <= 0 || o.MiniBatchSize > o.RolloutLength)
            throw new ArgumentOutOfRangeException(nameof(o.MiniBatchSize), o.MiniBatchSize,
                $"The minibatch must hold between 1 and RolloutLength ({o.RolloutLength}) steps.");
        if (o.NumEpochs <= 0) throw new ArgumentOutOfRangeException(nameof(o.NumEpochs), o.NumEpochs, "At least one epoch is needed.");
        if (!(o.AdamEpsilon > 0)) throw new ArgumentOutOfRangeException(nameof(o.AdamEpsilon), o.AdamEpsilon, "Adam's epsilon must be positive.");
        if (!(o.ObservationClipRange > 0)) throw new ArgumentOutOfRangeException(nameof(o.ObservationClipRange), o.ObservationClipRange, "The clip range must be positive.");
        if (o.MaxGradientNorm is double norm && !(norm > 0))
            throw new ArgumentOutOfRangeException(nameof(o.MaxGradientNorm), norm, "The gradient-norm bound must be positive, or null for none.");
    }

    private void EnsurePpoDefaultLayers(NeuralNetworkArchitecture<T> architecture, int expectedInputSize, int expectedOutputSize,
        double headColumnNorm)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));
        if (architecture.CalculatedInputSize != expectedInputSize)
            throw new ArgumentException($"Architecture input size {architecture.CalculatedInputSize} does not match expected {expectedInputSize}.", nameof(architecture));
        if (architecture.OutputSize != expectedOutputSize)
            throw new ArgumentException($"Architecture output size {architecture.OutputSize} does not match expected {expectedOutputSize}.", nameof(architecture));

        // Derive a reproducible init seed from options.Seed (when the architecture has none), so identically seeded
        // agents start from identical weights.
        ApplyNetworkSeed(architecture);
        if (architecture.Layers.Count > 0) return;

        var hiddenSizes = GetHiddenLayerSizes();
        AddSeededDefaultLayers(architecture, () =>
        {
            var layers = new List<ILayer<T>>(hiddenSizes.Length + 1);
            foreach (int width in hiddenSizes)
                layers.Add(new DenseLayer<T>(width, (IActivationFunction<T>)new TanhActivation<T>(),
                    new NormalizedColumnsInitializationStrategy<T>(1.0)));
            layers.Add(new DenseLayer<T>(expectedOutputSize, (IActivationFunction<T>)new IdentityActivation<T>(),
                new NormalizedColumnsInitializationStrategy<T>(headColumnNorm)));
            return layers;
        });
    }

    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePpoOptimizer(
        IFullModel<T, Tensor<T>, Tensor<T>> model, TradingAgentOptions<T> options, FinancialPPOAgentOptions<T> ppo)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(model, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = numOps.ToDouble(options.LearningRate),
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = ppo.AdamEpsilon,
            UseAdaptiveBetas = false,
            UseAMSGrad = false,
            // Baselines' ppo1 does not clip; CleanRL clips the global norm at 0.5 (MaxGradientNorm).
            EnableGradientClipping = ppo.MaxGradientNorm.HasValue,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = ppo.MaxGradientNorm ?? GradientClippingHelper.DefaultMaxNorm,
        });
    }

    #endregion

    #region Observation statistics

    // Baselines' RunningMeanStd over the raw observations: mean = sum / count, std = sqrt(max(sumsq / count - mean², 1e-2)).
    private (Tensor<T> Mean, Tensor<T> Std) ObservationStatistics(int size, bool critic = false)
    {
        var engine = AiDotNetEngine.Current;
        Tensor<double> sum;
        Tensor<double> squares;
        double count;
        var (pooledSum, pooledSquares, pooledCount) = critic
            ? (_criticObservationSum, _criticObservationSumOfSquares, _criticObservationCount)
            : (_observationSum, _observationSumOfSquares, _observationCount);
        if (pooledSum is { } s && s.Length == size && pooledSquares is { } q && q.Length == size)
        {
            sum = new Tensor<double>(s, new[] { size });
            squares = new Tensor<double>(q, new[] { size });
            count = pooledCount;
        }
        else
        {
            sum = new Tensor<double>(new[] { size });
            squares = new Tensor<double>(new[] { size });
            engine.TensorFill(squares, ObservationStatisticsEpsilon);
            count = ObservationStatisticsEpsilon;
        }

        // Only the final statistics come back to T; both stay well inside any T's range.
        var mean = engine.TensorDivideScalar(sum, count);
        var variance = engine.TensorSubtract(engine.TensorDivideScalar(squares, count), engine.TensorMultiply(mean, mean));
        var std = engine.TensorSqrt(engine.TensorClampMin(variance, 1e-2));
        return (mean.Cast<T>(), std.Cast<T>());
    }

    private void UpdateObservationStatistics(IReadOnlyList<Vector<T>> states, bool critic = false)
    {
        int size = states[0].Length;
        RequireStableStateSize(states, size);
        var engine = AiDotNetEngine.Current;
        Tensor<double> sum;
        Tensor<double> squares;
        var (existingSum, existingSquares, count) = critic
            ? (_criticObservationSum, _criticObservationSumOfSquares, _criticObservationCount)
            : (_observationSum, _observationSumOfSquares, _observationCount);
        if (existingSum is not null && existingSquares is not null && existingSum.Length == size)
        {
            sum = new Tensor<double>(existingSum, new[] { size });
            squares = new Tensor<double>(existingSquares, new[] { size });
        }
        else
        {
            sum = new Tensor<double>(new[] { size });
            squares = new Tensor<double>(new[] { size });
            engine.TensorFill(squares, ObservationStatisticsEpsilon);
            count = ObservationStatisticsEpsilon;
        }

        // Widened before squaring and summing, so neither the squares nor the sums can overflow T.
        var observations = engine.TensorStack(states.Select(state => state.AsTensor()).ToArray(), 0).Cast<double>();
        var newSum = engine.TensorAdd(sum, engine.ReduceSum(observations, new[] { 0 }, false)).ToArray();
        var newSquares = engine.TensorAdd(
            squares, engine.ReduceSum(engine.TensorMultiply(observations, observations), new[] { 0 }, false)).ToArray();
        count += states.Count;
        if (critic)
        {
            (_criticObservationSum, _criticObservationSumOfSquares, _criticObservationCount) = (newSum, newSquares, count);
        }
        else
        {
            (_observationSum, _observationSumOfSquares, _observationCount) = (newSum, newSquares, count);
        }
    }

    private static void RequireStableStateSize(IEnumerable<Vector<T>> states, int stateSize)
    {
        var mismatched = states.FirstOrDefault(state => state.Length != stateSize);
        if (mismatched is not null)
            throw new InvalidOperationException($"The rollout mixes state sizes ({stateSize} and {mismatched.Length}). Use a stable observation schema.");
    }

    // clip((x - mean) / std, -c, c) row by row over [rows, size], Baselines' "obz".
    private Tensor<T> Normalize(Tensor<T> states, Tensor<T> mean, Tensor<T> std)
    {
        var engine = AiDotNetEngine.Current;
        var shape = new[] { states.Shape[0], states.Shape[1] };
        var row = new[] { 1, states.Shape[1] };
        var z = engine.TensorDivide(
            engine.TensorSubtract(states, engine.TensorBroadcastTo(engine.Reshape(mean, row), shape)),
            engine.TensorBroadcastTo(engine.Reshape(std, row), shape));
        T clip = NumOps.FromDouble(_ppoOptions.ObservationClipRange);
        return engine.TensorClamp(z, NumOps.Negate(clip), clip);
    }

    private Tensor<T> NormalizedRow(Vector<T> state, bool critic = false)
    {
        var (mean, std) = ObservationStatistics(state.Length, critic);
        return Normalize(Tensor<T>.FromVector(state, new[] { 1, state.Length }), mean, std);
    }

    private bool HasPrivilegedCritic => _ppoOptions.PrivilegedCriticInputSize > 0;

    // V(s) for a stored step: the critic's own input and statistics when it is asymmetric.
    private T CriticValue(Vector<T> state, Vector<T>? criticState) => HasPrivilegedCritic
        ? _critic.Predict(NormalizedRow(criticState ?? throw new InvalidOperationException("The asymmetric critic needs its input."), critic: true)).GetFlat(0)
        : _critic.Predict(NormalizedRow(state)).GetFlat(0);

    #endregion

    #region Action Selection

    /// <inheritdoc/>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
        => SelectAction(state, training, legalActions: null);

    /// <inheritdoc cref="IMaskableAgent{T}.SelectAction(Vector{T}, bool, bool[])"/>
    /// <remarks>
    /// <para>Training samples from the policy (Baselines' <c>stochastic=True</c>); evaluation takes its mode, the most
    /// probable action or the Gaussian's mean.</para>
    /// <para><b>The mask is applied to the LOGITS, before the softmax.</b> Huang and Ontañón (2020) showed masking at
    /// this point keeps the policy gradient unbiased, and the update re-applies the same mask to the current policy, so
    /// the ratio compares the distributions the action was actually drawn from.</para>
    /// <para>The continuous branch REFUSES a mask: a real-valued action has no index set to restrict, and this agent
    /// advertises <see cref="IMaskableAgent{T}"/> whatever its <c>ContinuousActions</c> setting.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">A non-null mask was supplied to a continuous-action policy.</exception>
    public Vector<T> SelectAction(Vector<T> state, bool training, bool[]? legalActions)
    {
        var output = _actor.Predict(NormalizedRow(state)).ToVector();
        int actionSize = TradingOptions.ActionSize;

        if (_options.ContinuousActions)
        {
            if (legalActions is not null)
            {
                throw new InvalidOperationException(
                    "A legal-action mask was supplied, but this FinancialPPOAgent is configured with "
                    + "ContinuousActions = true and emits a real-valued action vector, which has no index set "
                    + "to restrict. Constraining a continuous action is projection onto a feasible region, not "
                    + "masking. Either configure the agent for discrete actions, or apply the constraint in "
                    + "the environment.");
            }

            Vector<T> continuous;
            if (actionSize == 0)
            {
                continuous = new Vector<T>(0);
            }
            else
            {
                using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                var engine = AiDotNetEngine.Current;
                var meanTensor = engine.TensorNarrow(output.AsTensor(), 0, 0, actionSize);
                if (training)
                {
                    using var noGradDouble = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
                    var noiseArr = new double[actionSize];
                    for (int j = 0; j < actionSize; j++)
                        noiseArr[j] = StandardNormal();
                    var noiseTensor = new Tensor<double>(noiseArr, new[] { actionSize });
                    var logStdTensor = engine.TensorNarrow(RequireLogStd(), 0, 0, actionSize).Cast<double>();
                    var stdTensor = engine.TensorExp(logStdTensor);
                    continuous = engine.TensorAdd(meanTensor.Cast<double>(), engine.TensorMultiply(stdTensor, noiseTensor)).Cast<T>().ToVector();
                }
                else
                {
                    continuous = meanTensor.ToVector();
                }
            }
            CacheSelectedAction(state, continuous, mask: null);
            return continuous;
        }

        var mask = ActionMasking.Validate(legalActions, actionSize);
        _maskingInUse |= mask is not null;
        var logits = ActionMasking.MaskLogits(output, mask, NumOps);
        int index;
        if (training)
        {
            var probabilities = AiDotNetEngine.Current.Softmax(Tensor<T>.FromVector(logits)).ToVector();
            index = SampleCategorical(probabilities);
        }
        else
        {
            index = ActionMasking.ArgMaxLegal(logits, mask, NumOps);
        }

        var action = new Vector<T>(actionSize);
        action[index] = NumOps.One;
        CacheSelectedAction(state, action, mask);
        return action;
    }

    private int SampleCategorical(Vector<T> probabilities)
    {
        var engine = AiDotNetEngine.Current;
        double r = _random.NextDouble();
        var values = probabilities.AsTensor();
        int count = probabilities.Length;

        // The cumulative sum is non-decreasing, so the entries at or below r form a prefix and their count is the
        // first index whose cumulative probability exceeds r.
        var above = engine.TensorGreaterThan(engine.TensorCumSum(values, 0), NumOps.FromDouble(r));
        int index = count - NumOps.ToInt32(engine.TensorSum(above));
        if (index < count) return index;

        // Rounding can leave the cumulative sum a hair under 1; the last legal entry takes the remainder: the
        // largest position (1-based, so position 0 never wins over a real entry) whose probability is positive.
        var positions = engine.TensorArange<T>(1, count + 1, 1);
        var positivePositions = engine.TensorMultiply(engine.TensorGreaterThan(values, NumOps.Zero), positions);
        int last = NumOps.ToInt32(engine.TensorMaxValue(positivePositions));
        return last > 0 ? last - 1 : count - 1;
    }

    private double StandardNormal()
    {
        double u1 = 1.0 - _random.NextDouble();
        double u2 = _random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private void CacheSelectedAction(Vector<T> rawState, Vector<T> action, bool[]? mask)
    {
        _lastActionRawState = CopyVector(rawState);
        _lastActionVector = CopyVector(action);
        // A copy: the caller owns the array it passed and may reuse it for the next state.
        _lastActionMask = mask is null ? null : (bool[])mask.Clone();
    }

    #endregion

    #region Experience

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool done, bool[]? nextLegalActions)
    {
        if (!done && nextLegalActions is not null)
        {
            if (_options.ContinuousActions)
                throw new InvalidOperationException("Continuous PPO does not support next-state action masks.");
            ActionMasking.Validate(nextLegalActions, TradingOptions.ActionSize);
        }
        // PPO bootstraps V(s'); its action distribution uses the captured current-state mask.
        StoreExperience(state, action, reward, nextState, done);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Records one step of the rollout with the value prediction for <paramref name="state"/> (Baselines' <c>vpred</c>,
    /// taken under the statistics the action was chosen with). A step whose state does not continue the previous
    /// step's next state ends the previous episode, so a caller that resets without passing <c>done</c> does not
    /// bootstrap across the reset.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        if (HasPrivilegedCritic)
            throw new InvalidOperationException(
                $"This agent's critic takes {_ppoOptions.PrivilegedCriticInputSize} privileged inputs; store experience with "
                + "StoreExperienceWithPrivilegedCritic.");
        StoreStep(state, action, reward, nextState, done, null, null);
    }

    /// <summary>
    /// Stores one step for an agent whose critic has privileged inputs (<see cref="FinancialPPOAgentOptions{T}.PrivilegedCriticInputSize"/>).
    /// </summary>
    /// <param name="state">The observation the action was selected from (the actor's input).</param>
    /// <param name="action">The action from the immediately preceding <c>SelectAction</c> call.</param>
    /// <param name="reward">The step's reward.</param>
    /// <param name="nextState">The next observation.</param>
    /// <param name="done">Whether the episode ended.</param>
    /// <param name="privileged">The critic-only values at <paramref name="state"/>.</param>
    /// <param name="nextPrivileged">The critic-only values at <paramref name="nextState"/> (bootstraps the rollout's last step).</param>
    public void StoreExperienceWithPrivilegedCritic(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done,
        Vector<T> privileged, Vector<T> nextPrivileged)
    {
        if (!HasPrivilegedCritic)
            throw new InvalidOperationException("This agent's critic has no privileged inputs (PrivilegedCriticInputSize is 0).");
        if (privileged is null || privileged.Length != _ppoOptions.PrivilegedCriticInputSize)
            throw new ArgumentException($"Expected {_ppoOptions.PrivilegedCriticInputSize} privileged values.", nameof(privileged));
        if (nextPrivileged is null || nextPrivileged.Length != _ppoOptions.PrivilegedCriticInputSize)
            throw new ArgumentException($"Expected {_ppoOptions.PrivilegedCriticInputSize} privileged values.", nameof(nextPrivileged));
        StoreStep(state, action, reward, nextState, done, Concatenate(state, privileged), Concatenate(nextState, nextPrivileged));
    }

    private static Vector<T> Concatenate(Vector<T> head, Vector<T> tail)
    {
        var joined = new T[head.Length + tail.Length];
        head.AsSpan().CopyTo(joined);
        tail.AsSpan().CopyTo(joined.AsSpan(head.Length));
        return new Vector<T>(joined);
    }

    private void StoreStep(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done,
        Vector<T>? criticState, Vector<T>? nextCriticState)
    {
        if (action.Length != TradingOptions.ActionSize)
            throw new ArgumentException($"Expected an action of {TradingOptions.ActionSize} entries, got {action.Length}.", nameof(action));
        MarkHiddenEpisodeBoundaryIfNeeded(state);

        bool[]? mask = null;
        if (_lastActionRawState is not null && _lastActionVector is not null
            && VectorsApproximatelyEqual(_lastActionRawState, state) && VectorsApproximatelyEqual(_lastActionVector, action))
        {
            mask = _lastActionMask;
        }
        else if (_maskingInUse)
        {
            // Refused rather than degraded: the cache is the only record of which actions were legal when this
            // action was chosen, and the update must re-apply that mask, or PPO's ratio would divide two different
            // policies. That does not fail - it trains, and the numbers stay plausible.
            throw new InvalidOperationException(
                "StoreExperience could not match this (state, action) to the selection that produced "
                + "it, and this agent has selected under a legal-action mask, so the mask for this step "
                + "cannot be recovered. PPO needs the mask to compute the behaviour log-probability "
                + "from the same distribution the action was drawn from. Call StoreExperience with the "
                + "state and action from the immediately preceding SelectAction call.");
        }

        _states.Add(CopyVector(state));
        _actions.Add(CopyVector(action));
        _rewards.Add(reward);
        _values.Add(CriticValue(state, criticState));
        _dones.Add(done);
        _stepMasks.Add(mask);
        _lastNextState = CopyVector(nextState);
        if (criticState is not null && nextCriticState is not null)
        {
            _criticStates.Add(criticState);
            _lastNextCriticState = nextCriticState;
        }
    }

    private void MarkHiddenEpisodeBoundaryIfNeeded(Vector<T> currentRawState)
    {
        int previous = _states.Count - 1;
        if (previous < 0 || _lastNextState is null || _dones[previous]) return;
        if (!VectorsApproximatelyEqual(_lastNextState, currentRawState)) _dones[previous] = true;
    }

    private bool VectorsApproximatelyEqual(Vector<T> left, Vector<T> right)
    {
        if (left.Length != right.Length) return false;
        var engine = AiDotNetEngine.Current;
        var a = left.AsTensor();
        var b = right.AsTensor();

        // |a - b| <= 1e-6 * max(1, |a|, |b|) at every entry.
        var tolerance = engine.TensorMultiplyScalar(
            engine.TensorMax(engine.TensorMax(engine.TensorAbs(a), engine.TensorAbs(b)), NumOps.One),
            NumOps.FromDouble(1e-6));
        var outside = engine.TensorGreaterThan(engine.TensorAbs(engine.TensorSubtract(a, b)), tolerance);
        return NumOps.Equals(engine.TensorSum(outside), NumOps.Zero);
    }

    private static Vector<T> CopyVector(Vector<T> source) => source.Clone();

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// <para>Returns zero until <see cref="FinancialPPOAgentOptions{T}.RolloutLength"/> steps have been stored, then runs
    /// one PPO update over them (Baselines' <c>pposgd_simple.learn</c> iteration) and returns its mean loss:</para>
    /// <list type="number">
    /// <item>GAE(λ) advantages and λ-returns from the stored values, bootstrapping the last step from V(s_T);</item>
    /// <item>advantages standardized over the rollout;</item>
    /// <item>the observation statistics updated with the rollout, and the old log-probabilities taken under them;</item>
    /// <item><see cref="FinancialPPOAgentOptions{T}.NumEpochs"/> passes over a fresh shuffle in minibatches of
    /// <see cref="FinancialPPOAgentOptions{T}.MiniBatchSize"/> (a final partial minibatch is dropped), each one Adam
    /// step on <c>−L^CLIP − c₂·S + c₁·L^VF</c> over both networks.</item>
    /// </list>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Every advantage in the rollout is equal, so standardizing them divides
    /// by zero (the reference divides regardless and trains on NaN).</exception>
    public override T Train()
    {
        int n = _states.Count;
        if (n < _ppoOptions.RolloutLength) return NumOps.Zero;
        TrainingSteps++;

        var (rawAdvantages, returns) = AdvantagesAndReturns();
        var advantages = Standardize(rawAdvantages);
        UpdateObservationStatistics(_states);
        if (HasPrivilegedCritic) UpdateObservationStatistics(_criticStates, critic: true);
        var order = Enumerable.Range(0, n).ToArray();
        var oldLogProbs = OldLogProbabilities(order);

        var losses = new List<T>();
        int batch = _ppoOptions.MiniBatchSize;
        Actor.SetTrainingMode(true);
        Critic.SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < _ppoOptions.NumEpochs; epoch++)
            {
                Shuffle(order);
                for (int start = 0; start + batch <= n; start += batch)
                {
                    var indices = new int[batch];
                    Array.Copy(order, start, indices, 0, batch);
                    losses.Add(UpdateMiniBatch(indices, oldLogProbs, advantages, returns));
                }
            }
        }
        finally
        {
            Actor.SetTrainingMode(false);
            Critic.SetTrainingMode(false);
        }

        var averageLoss = losses.Count == 0
            ? NumOps.Zero
            : NumOps.Divide(AiDotNetEngine.Current.Sum(new Vector<T>(losses)), NumOps.FromDouble(losses.Count));
        LossHistory.Add(averageLoss);
        ClearRollout();
        return averageLoss;
    }

    private void ClearRollout()
    {
        _states.Clear();
        _actions.Clear();
        _rewards.Clear();
        _values.Clear();
        _dones.Clear();
        _stepMasks.Clear();
        _criticStates.Clear();
    }

    // Baselines' add_vtarg_and_adv: delta_t = r_t + gamma * V(s_(t+1)) * (1 - done_t) - V(s_t) and
    // A_t = delta_t + gamma * lambda * (1 - done_t) * A_(t+1), the last step bootstrapping from V(s_T).
    private (Tensor<T> Advantages, Tensor<T> Returns) AdvantagesAndReturns()
    {
        var engine = AiDotNetEngine.Current;
        int n = _states.Count;
        T gamma = TradingOptions.DiscountFactor;
        T gammaLambda = NumOps.Multiply(gamma, NumOps.FromDouble(TradingOptions.GAELambda));
        T bootstrap = _dones[n - 1] ? NumOps.Zero : CriticValue(
            _lastNextState ?? throw new InvalidOperationException("The rollout has no next state."), _lastNextCriticState);

        var rewards = new Vector<T>(_rewards).AsTensor();
        var values = new Vector<T>(_values).AsTensor();
        var dones = Tensor<int>.FromVector(Vector<int>.Wrap(_dones.Select(done => done ? 1 : 0).ToArray()), new[] { n }).Cast<T>();
        var nonterminal = engine.TensorSubtract(engine.TensorOnesLike(dones), dones);
        var nextValues = engine.TensorConcatenate(new[]
        {
            engine.TensorSlice(values, new[] { 1 }, new[] { n - 1 }),
            new Tensor<T>(new[] { bootstrap }, new[] { 1 })
        }, 0);
        var deltas = engine.TensorSubtract(
            engine.TensorAdd(rewards, engine.TensorMultiplyScalar(engine.TensorMultiply(nextValues, nonterminal), gamma)),
            values);
        var advantages = EpisodicRecurrence<T>.SolveBackward(deltas, dones, gammaLambda, new Tensor<T>(new[] { 1 }));
        return (advantages, engine.TensorAdd(advantages, values));
    }

    // (A - mean) / std, the population standard deviation as numpy's default.
    internal static Tensor<T> Standardize(Tensor<T> values)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        // (A - mean) / std does not change when A is scaled, so A is first divided by its largest magnitude: the sum
        // behind the mean then stays within the step count, where the raw sum of a rollout's advantages overflows a
        // narrow T (Half tops out at 65504, so 100 advantages near 1000 already made the mean infinite).
        T magnitude = engine.TensorMaxValue(engine.TensorAbs(values));
        var unit = numOps.GreaterThan(magnitude, numOps.Zero) ? engine.TensorDivideScalar(values, magnitude) : values;
        T mean = engine.TensorMean(unit);
        var centered = engine.TensorSubtractScalar(unit, mean);
        // Divided by the largest deviation before squaring: (c / m) / std(c / m) = c / std(c), and the largest scaled
        // square is 1, so the variance cannot underflow to zero in a narrow T (Half flushes squares below ~3e-8) for
        // advantages that are close together but not equal. Only m = 0 -- every advantage equal -- is rejected.
        T largest = engine.TensorMaxValue(engine.TensorAbs(centered));
        if (!numOps.GreaterThan(largest, numOps.Zero))
            throw new InvalidOperationException(
                $"Every advantage in this rollout of {values.Length} steps equals {values.GetFlat(0)}, so standardizing them divides by "
                + "zero. PPO normalizes advantages by their standard deviation over the rollout; a rollout with no "
                + "variation in reward or value gives it nothing to learn from.");
        var scaled = engine.TensorDivideScalar(centered, largest);
        T std = numOps.Sqrt(engine.TensorMean(engine.TensorMultiply(scaled, scaled)));
        return engine.TensorDivideScalar(scaled, std);
    }

    // Fisher-Yates over the agent's generator (numpy.random.shuffle in the reference).
    private void Shuffle(int[] order)
    {
        for (int i = order.Length - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }
    }

    // log π_old(a|s) for every step, under the statistics just updated and the weights before this update
    // (Baselines assigns oldpi = pi after the observation filter's update).
    private Tensor<T> OldLogProbabilities(int[] order)
    {
        var (states, actions, bias) = BatchTensors(order);
        using var _ = new NoGradScope<T>();
        var logProbs = LogProbabilityAndEntropy(_actor.Predict(states), actions, bias).LogProb;
        return AiDotNetEngine.Current.Reshape(logProbs, new[] { order.Length });
    }

    // The minibatch's normalized states [B, S], its actions [B, A] (one-hot, or the continuous values), and the
    // additive legal-action bias [B, A] (0 or −∞; null when no step carried a mask, or for continuous actions).
    private (Tensor<T> States, Tensor<T> Actions, Tensor<T>? Bias) BatchTensors(int[] indices)
    {
        int b = indices.Length, stateSize = _states[indices[0]].Length, actionSize = TradingOptions.ActionSize;
        var engine = AiDotNetEngine.Current;
        var rows = indices.Select(index => _states[index]).ToArray();
        RequireStableStateSize(rows, stateSize);
        var (mean, std) = ObservationStatistics(stateSize);
        var states = Normalize(engine.TensorStack(rows.Select(state => state.AsTensor()).ToArray(), 0), mean, std);

        // Continuous actions are the stored values; a discrete action is the one-hot of its first maximum.
        var storedActions = engine.TensorStack(indices.Select(index => _actions[index].AsTensor()).ToArray(), 0);
        var actions = _options.ContinuousActions
            ? storedActions
            : engine.TensorOneHot<T>(FirstArgMaxPerRow(storedActions), actionSize);
        bool anyMask = indices.Any(index => _stepMasks[index] is not null);
        if (!anyMask || _options.ContinuousActions) return (states, actions, null);

        var bias = new Tensor<T>([b, actionSize]);
        var biasSpan = bias.AsWritableSpan();
        var blocked = ActionMasking.NegativeInfinity(NumOps);
        for (int i = 0; i < b; i++)
        {
            var mask = _stepMasks[indices[i]];
            if (mask is null) continue;
            for (int j = 0; j < actionSize; j++)
                if (!mask[j]) biasSpan[i * actionSize + j] = blocked;
        }
        return (states, actions, bias);
    }

    private T UpdateMiniBatch(int[] indices, Tensor<T> oldLogProbs, Tensor<T> advantages, Tensor<T> returns)
    {
        int b = indices.Length, actionSize = TradingOptions.ActionSize;
        var (states, actions, bias) = BatchTensors(indices);
        var engine = AiDotNetEngine.Current;
        var rows = new Tensor<int>(indices, new[] { b });
        var old = engine.TensorTake(oldLogProbs, rows);
        var adv = engine.TensorTake(advantages, rows);
        var ret = engine.Reshape(engine.TensorTake(returns, rows), new[] { b, 1 });
        int stateSize = states.Shape[1];
        // The critic's batch: its own normalized inputs when asymmetric, else the actor's states (packed once).
        Tensor<T>? criticStates = null;
        if (HasPrivilegedCritic)
        {
            var criticRows = indices.Select(index => _criticStates[index]).ToArray();
            var (criticMean, criticStd) = ObservationStatistics(criticRows[0].Length, critic: true);
            criticStates = Normalize(engine.TensorStack(criticRows.Select(row => row.AsTensor()).ToArray(), 0), criticMean, criticStd);
        }
        int criticSize = criticStates?.Shape[1] ?? 0;
        // Everything the objective reads per step travels in the packed input, which a compiled step rebinds on
        // every replay; the bias is packed as zeros when no step was masked.
        var packed = criticStates is null
            ? StepInputPacking<T>.Pack(states, actions, bias ?? new Tensor<T>([b, actionSize]), old, adv, ret)
            : StepInputPacking<T>.Pack(states, actions, bias ?? new Tensor<T>([b, actionSize]), old, adv, ret, criticStates);
        double clip = TradingOptions.PPOClipRange;
        double entropyCoefficient = TradingOptions.EntropyCoefficient, valueCoefficient = TradingOptions.ValueCoefficient;

        Tensor<T> Objective(Tensor<T> data)
        {
            var engine = AiDotNetEngine.Current;
            int offset = 0;
            Tensor<T> Next(int[] shape)
            {
                var part = StepInputPacking<T>.Slice(data, offset, shape);
                offset += shape.Aggregate(1, (x, y) => x * y);
                return part;
            }
            var s = Next([b, stateSize]);
            var a = Next([b, actionSize]);
            var maskBias = Next([b, actionSize]);
            var oldLogProb = Next([b]);
            var advantage = Next([b]);
            var target = Next([b, 1]);
            var criticInput = criticSize > 0 ? Next([b, criticSize]) : s;

            var (logProb, entropy) = LogProbabilityAndEntropy(Actor.ForwardForTraining(s), a, maskBias);
            var ratio = engine.TensorExp(engine.TensorSubtract(logProb, oldLogProb));
            var surrogate = engine.TensorMultiply(ratio, advantage);
            var clipped = engine.TensorMultiply(
                engine.TensorClamp(ratio, NumOps.FromDouble(1.0 - clip), NumOps.FromDouble(1.0 + clip)), advantage);
            // min(x, y) = −max(−x, −y)
            var pessimistic = engine.TensorNegate(engine.TensorMax(engine.TensorNegate(surrogate), engine.TensorNegate(clipped)));
            var policyLoss = engine.TensorNegate(engine.ReduceMean(pessimistic, [0], keepDims: false));
            var difference = engine.TensorSubtract(Critic.ForwardForTraining(criticInput), target);
            var valueLoss = engine.ReduceMean(engine.TensorMultiply(difference, difference), [0, 1], keepDims: false);
            var loss = engine.TensorAdd(policyLoss, engine.TensorMultiplyScalar(valueLoss, NumOps.FromDouble(valueCoefficient)));
            if (entropyCoefficient != 0)
                loss = engine.TensorSubtract(loss, engine.TensorMultiplyScalar(
                    engine.ReduceMean(entropy, [0], keepDims: false), NumOps.FromDouble(entropyCoefficient)));
            return loss;
        }

        return Actor.TrainObjectiveFused(packed, Objective, _optimizer, TrainedTensors);
    }

    private Tensor<T> RequireLogStd() => _logStd ?? throw new InvalidOperationException("A discrete policy has no log standard deviation.");

    private NeuralNetworkBase<T> Actor => (NeuralNetworkBase<T>)_actor;
    private NeuralNetworkBase<T> Critic => (NeuralNetworkBase<T>)_critic;

    // Both networks and the Gaussian's log standard deviation, under one optimizer (Baselines' var_list).
    private IReadOnlyList<Tensor<T>> TrainedTensors()
    {
        var tensors = new List<Tensor<T>>(Actor.CollectModelTrainableTensors());
        tensors.AddRange(Critic.CollectModelTrainableTensors());
        if (_logStd is not null) tensors.Add(_logStd);
        return tensors;
    }

    /// <summary>
    /// The log-probability of each row's action under the policy output, and the policy's entropy, exactly.
    /// </summary>
    /// <remarks>
    /// Discrete: <c>log π(a) = logit_a − logsumexp(logits + bias)</c> and <c>H = logsumexp − Σ p·logit</c>, which stay
    /// finite with −∞ biases (a masked entry has p = 0 and never meets its −∞ in a product). Continuous (Baselines'
    /// DiagGaussianPd): <c>log π(a) = −½ Σ ((a − μ)/σ)² − ½ log(2π)·A − Σ log σ</c> and <c>H = Σ (log σ + ½ log(2πe))</c>.
    /// </remarks>
    private (Tensor<T> LogProb, Tensor<T> Entropy) LogProbabilityAndEntropy(Tensor<T> output, Tensor<T> actions, Tensor<T>? bias)
    {
        var engine = AiDotNetEngine.Current;
        int b = actions.Shape[0], actionSize = actions.Shape[1];
        var policy = engine.Reshape(output, [b, actionSize]);
        if (_logStd is not null)
        {
            var logStd = engine.TensorTile(engine.Reshape(_logStd, [1, actionSize]), [b, 1]);
            var z = engine.TensorDivide(engine.TensorSubtract(actions, policy), engine.TensorExp(logStd));
            var squares = engine.ReduceSum(engine.TensorMultiply(z, z), [1], keepDims: false);
            var logStdSum = engine.ReduceSum(logStd, [1], keepDims: false);
            var logProb = engine.TensorAddScalar(
                engine.TensorSubtract(engine.TensorMultiplyScalar(squares, NumOps.FromDouble(-0.5)), logStdSum),
                NumOps.FromDouble(-0.5 * Math.Log(2.0 * Math.PI) * actionSize));
            var entropy = engine.TensorAddScalar(logStdSum, NumOps.FromDouble(0.5 * Math.Log(2.0 * Math.PI * Math.E) * actionSize));
            return (logProb, entropy);
        }

        var masked = bias is null ? policy : engine.TensorAdd(policy, bias);
        var max = engine.ReduceMax(masked, [1], keepDims: true);
        var logSumExp = engine.TensorAdd(
            engine.TensorLog(engine.ReduceSum(engine.TensorExp(engine.TensorSubtract(masked, max)), [1], keepDims: true)), max);
        var chosen = engine.ReduceSum(engine.TensorMultiply(actions, policy), [1], keepDims: false);
        var lse = engine.Reshape(logSumExp, [b]);
        var probabilities = engine.TensorExp(engine.TensorSubtract(masked, logSumExp));
        var expectedLogit = engine.ReduceSum(engine.TensorMultiply(probabilities, policy), [1], keepDims: false);
        return (engine.TensorSubtract(chosen, lse), engine.TensorSubtract(lse, expectedLogit));
    }

    // The index of each row's FIRST maximum (the scalar loop's strict-greater scan): among the entries equal to the
    // row maximum, the earliest carries the largest weight (width - j), so the argmax has no ties to break.
    private Tensor<int> FirstArgMaxPerRow(Tensor<T> rows)
    {
        var engine = AiDotNetEngine.Current;
        int count = rows.Shape[0], width = rows.Shape[1];
        var shape = new[] { count, width };
        var rowMax = engine.TensorBroadcastTo(engine.ReduceMax(rows, new[] { 1 }, true), shape);
        var weights = engine.TensorBroadcastTo(
            engine.Reshape(
                engine.TensorAddScalar(engine.TensorNegate(engine.TensorArange<T>(0, width, 1)), NumOps.FromDouble(width)),
                new[] { 1, width }),
            shape);
        return engine.TensorArgMax(engine.TensorMultiply(engine.TensorEquals(rows, rowMax), weights), 1);
    }

    #endregion

    #region Base Implementation

    /// <inheritdoc/>
    public override void LoadModel(string filepath) => Deserialize(File.ReadAllBytes(filepath));

    /// <inheritdoc/>
    public override void SaveModel(string filepath) => File.WriteAllBytes(filepath, Serialize());

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "AgentType", "FinancialPPO" },
                { "ParameterCount", ParameterCount }
            }
        };
    }

    /// <summary>The policy network's gradients of <paramref name="lossFunction"/> on one normalized observation.</summary>
    public Vector<T> ComputeGradients(Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
        => _actor.ComputeGradients(NormalizedRow(input), Tensor<T>.FromVector(target), lossFunction);

    /// <summary>Applies gradients to the policy network.</summary>
    public void ApplyGradients(Vector<T> gradients, T learningRate) => _actor.ApplyGradients(gradients, learningRate);

    #endregion
}
