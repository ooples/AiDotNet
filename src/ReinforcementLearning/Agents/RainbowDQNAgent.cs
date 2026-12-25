using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.ReinforcementLearning.Agents.Rainbow;

/// <summary>
/// Rainbow DQN agent combining six extensions to DQN.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Rainbow combines: Double Q-learning, Dueling networks, Prioritized replay,
/// Multi-step learning, Distributional RL (C51), and Noisy networks.
/// </para>
/// <para><b>For Beginners:</b>
/// Rainbow takes the best ideas from six different DQN improvements and combines them.
/// It's currently the strongest DQN variant, achieving state-of-the-art performance.
///
/// Six components:
/// 1. **Double Q-learning**: Reduces overestimation
/// 2. **Dueling Architecture**: Separates value and advantage
/// 3. **Prioritized Replay**: Samples important experiences more
/// 4. **Multi-step Returns**: Better credit assignment
/// 5. **Distributional RL (C51)**: Learns distribution of returns
/// 6. **Noisy Networks**: Parameter noise for exploration
///
/// Famous for: DeepMind's combination achieving human-level Atari performance
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Rainbow DQN agent combining six DQN improvements
/// var options = new RainbowDQNOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, NSteps = 3 };
/// var agent = new RainbowDQNAgent&lt;double&gt;(options);
///
/// // Select an action using distributional RL with noisy exploration
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Rainbow: Combining Improvements in Deep Reinforcement Learning",
    "https://arxiv.org/abs/1710.02298",
    Year = 2018,
    Authors = "Hessel, M., Modayil, J., van Hasselt, H., Schaul, T., Ostrovski, G., Dabney, W., Horgan, D., Piot, B., Azar, M., & Silver, D.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 6.25e-5, Epsilon = 1.5e-4,
                ReferenceBatchSize = 32,
                Source = "Hessel et al. 2018, Sec. 5: Rainbow uses Adam at a quarter of DQN's 0.00025 "
                        + "learning rate, selected among {a/2, a/4, a/6}, giving 6.25e-5, with 1.5e-4 "
                        + "for Adam's epsilon. The RMSprop the paper mentions belongs to the original "
                        + "DQN setup it builds on, not to Rainbow.")]
[System.Diagnostics.CodeAnalysis.SuppressMessage("ApiDesign", "RS0022", Justification =
    "DeepQAgentBase can only be constructed by the library's own agents, as for DQN, Double DQN and Dueling DQN; the agents " +
    "themselves stay open for inheritance.")]
public partial class RainbowDQNAgent<T> : DeepQAgentBase<T>
{
    private readonly RainbowDQNOptions<T> _options;

    // The transitions whose n-step return is not complete yet.
    [ExternalState]
    private readonly List<Experience<T, Vector<T>, Vector<T>>> _pending = new();

    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public RainbowDQNAgent() : this(new RainbowDQNOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public RainbowDQNAgent(RainbowDQNOptions<T> options)
        : base(Validated(options), agent => ((RainbowDQNAgent<T>)agent).CreateRainbowNetwork(options))
    {
        _options = options;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Retain the generated collection's wire key and encoding for existing checkpoints.
        const string pending = "RainbowDQNAgent._pending";
        state.DeclareObject<List<Experience<T, Vector<T>, Vector<T>>>>(pending,
            () => _options.SaveReplayBuffer ? _pending : null,
            restored =>
            {
                _pending.Clear();
                if (_options.SaveReplayBuffer && restored is not null) _pending.AddRange(restored);
            });
        state.ResetWhenAbsent(pending, _pending.Clear);

        // Both heads draw noise while computing the training targets, from independent streams.
        OnlineNetwork.Layers.OfType<DuelingCombinationLayer<T>>().Single()
            .RegisterNoiseState(state, "RainbowDQNAgent.onlineNoise");
        TargetNetwork.Layers.OfType<DuelingCombinationLayer<T>>().Single()
            .RegisterNoiseState(state, "RainbowDQNAgent.targetNoise");
    }

    private static RainbowDQNOptions<T> Validated(RainbowDQNOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.NSteps, nameof(options.NSteps));
        if (options.UseDistributional && options.NumAtoms < 2)
            throw new ArgumentOutOfRangeException(nameof(options), options.NumAtoms, "A return distribution needs at least two atoms.");
        if (options.UseDistributional && !(options.VMax > options.VMin))
            throw new ArgumentOutOfRangeException(nameof(options), options.VMax, "VMax must be above VMin.");
        return options;
    }

    private NeuralNetwork<T> CreateRainbowNetwork(RainbowDQNOptions<T> options)
    {
        var layers = options.SharedLayers
            .Select(width => (ILayer<T>)new DenseLayer<T>(
                width, (IActivationFunction<T>)new ReLUActivation<T>(), new TorchDefaultInitializationStrategy<T>(Random)))
            .ToList();
        int features = options.SharedLayers.Count > 0 ? options.SharedLayers[options.SharedLayers.Count - 1] : options.StateSize;
        int atoms = options.UseDistributional ? options.NumAtoms : 1;
        layers.Add(new DuelingCombinationLayer<T>(
            features, options.ActionSize, atoms, options.ValueStreamLayers.ToArray(), options.AdvantageStreamLayers.ToArray(),
            NextNetworkInitializationSeed(), options.UseNoisyNetworks ? options.NoisyNetSigma : null, options.SharedGradientScale));
        return CreateNetwork(options.StateSize, options.ActionSize * atoms, layers, CreateOptimizer(options));
    }

    /// <summary>The paper's Adam: epsilon 0.00015.</summary>
    private protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var options = (RainbowDQNOptions<T>)GetOptions();
        var adam = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = NumOps.ToDouble(LearningRate),
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1.5e-4,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = options.MaxGradientNorm > 0.0,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
        };
        if (options.MaxGradientNorm > 0.0) adam.MaxGradientNorm = options.MaxGradientNorm;
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, adam);
    }

    /// <inheritdoc/>
    private protected override bool UsesDoubleQ => true;

    /// <inheritdoc/>
    private protected override double RandomActionProbability => _options.UseNoisyNetworks ? 0.0 : Epsilon;

    /// <summary>With noisy networks a fresh draw of the noise decides the action, which is how the agent explores.</summary>
    private protected override Vector<T> TrainingActionValues(Vector<T> state)
        => _options.UseNoisyNetworks
            ? QValues(EvaluateWithNoise(OnlineNetwork, Tensor<T>.FromVector(state, [1, state.Length]))).ToVector()
            : ActionValues(state);

    /// <inheritdoc/>
    private protected override Tensor<T> Evaluate(NeuralNetwork<T> network, Tensor<T> states)
        => _options.UseNoisyNetworks ? EvaluateWithNoise(network, states) : base.Evaluate(network, states);

    /// <summary>The action values of <paramref name="input"/>, without noise.</summary>
    public override Vector<T> Predict(Vector<T> input) => ActionValues(input);

    /// <inheritdoc/>
    private protected override Tensor<T> QValues(Tensor<T> output)
    {
        if (!_options.UseDistributional) return output;
        int rows = output.Length / (_options.ActionSize * _options.NumAtoms);
        var support = Engine.Reshape(Support().Cast<T>(), [_options.NumAtoms, 1]);
        return Engine.Reshape(Engine.TensorMatMul(Probabilities(output), support), [rows, _options.ActionSize]);
    }

    private double AtomSpacing => (_options.VMax - _options.VMin) / (_options.NumAtoms - 1);

    private Tensor<double> Support()
        => Engine.TensorAddScalar(Engine.TensorMultiplyScalar(Engine.TensorArange<double>(0, _options.NumAtoms, 1), AtomSpacing), _options.VMin);

    /// <summary>The return distribution of every state and action, one per row.</summary>
    private Tensor<T> Probabilities(Tensor<T> output)
        => Engine.Softmax(Engine.Reshape(output, [output.Length / _options.NumAtoms, _options.NumAtoms]));

    /// <summary>Holds a transition back until its n-step return is complete, or the episode ends.</summary>
    private protected override void AddToReplay(Experience<T, Vector<T>, Vector<T>> experience)
    {
        _pending.Add(experience);
        bool ended = experience.Done || experience.Truncated;
        while (_pending.Count > 0 && (_pending.Count >= _options.NSteps || ended))
        {
            var rewards = Vector<T>.FromEnumerable(_pending.Select(entry => entry.Reward));
            Replay.Add(new Experience<T, Vector<T>, Vector<T>>(
                _pending[0].State, _pending[0].Action, RLTensorOps.DiscountedSum(rewards, DiscountFactor, out _),
                experience.NextState, experience.Done)
            {
                Truncated = experience.Truncated,
                Steps = _pending.Count,
            });
            _pending.RemoveAt(0);
        }
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        _pending.Clear();
    }

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        if (!_options.UseDistributional) return base.Update(sample);

        int count = sample.Count, actions = _options.ActionSize, atoms = _options.NumAtoms;
        var chosen = NextActions(QValues(Evaluate(OnlineNetwork, sample.NextStates)), count);
        var projected = Project(sample, Rows(Probabilities(Evaluate(TargetNetwork, sample.NextStates)), chosen).Cast<double>());

        var taken = sample.TakenActions;
        var current = Rows(Probabilities(Evaluate(OnlineNetwork, sample.States)), taken).Cast<double>();
        sample.Priorities = Divergences(projected, current);

        // Reduce the weighted per-row losses in the coefficients so the tape scales both loss and gradients.
        double divisor = _options.SumLossOverBatch ? 1.0 : count;
        var scale = sample.Weights is { } weights
            ? Engine.TensorDivideScalar(weights.AsTensor().Cast<double>(), divisor)
            : Engine.TensorFullLike(new Tensor<double>([count]), 1.0 / divisor);
        var weighted = Engine.TensorMultiply(projected, Engine.TensorTile(Engine.Reshape(scale, [count, 1]), [1, atoms])).Cast<T>();
        var mask = Engine.TensorTile(Engine.Reshape(TakenActionMask(taken, actions), [count, actions, 1]), [1, 1, atoms]);
        var everywhere = Engine.TensorTile(Engine.Reshape(weighted, [count, 1, atoms]), [1, actions, 1]);
        var coefficients = Engine.Reshape(Engine.TensorMultiply(mask, everywhere), [count, actions * atoms]);

        return OnlineNetwork.TrainCustomTapeStep(sample.States, coefficients, OnlineNetwork.ForwardForTraining, (output, target) =>
        {
            var logits = Engine.Reshape(output, [count * actions, atoms]);
            var logProbabilities = Engine.TensorLogSoftmax(logits, 1);
            var product = Engine.TensorMultiply(logProbabilities, Engine.Reshape(target, [count * actions, atoms]));
            return Engine.TensorNegate(Engine.ReduceSum(product, [0, 1], keepDims: false));
        });
    }

    /// <summary>The distribution of one action per state.</summary>
    private Tensor<T> Rows(Tensor<T> probabilities, IReadOnlyList<int> chosen)
        => Engine.TensorIndexSelect(
            probabilities,
            new Tensor<int>(chosen.Select((action, row) => row * _options.ActionSize + action).ToArray(), [chosen.Count]), 0);

    /// <summary>
    /// The distribution of r + discount * z for the next state's distribution, moved back onto the fixed atoms by
    /// sharing each probability between its two neighbours (Bellemare et al., 2017, algorithm 1).
    /// </summary>
    private Tensor<double> Project(ReplaySample<T> sample, Tensor<double> next)
    {
        int count = sample.Count, atoms = _options.NumAtoms;
        Tensor<double> Column(Vector<T> values)
            => Engine.TensorTile(Engine.Reshape(values.AsTensor().Cast<double>(), [count, 1]), [1, atoms]);

        var support = Engine.TensorTile(Engine.Reshape(Support(), [1, atoms]), [count, 1]);
        var moved = Engine.TensorAdd(Column(sample.Rewards), Engine.TensorMultiply(Column(sample.Discounts), support));
        var position = Engine.TensorClamp(
            Engine.TensorDivideScalar(Engine.TensorSubtractScalar(moved, _options.VMin), AtomSpacing), 0.0, atoms - 1.0);
        var lower = Engine.TensorFloor(position);
        var upperShare = Engine.TensorSubtract(position, lower);
        var upper = Engine.TensorClamp(Engine.TensorAddScalar(lower, 1.0), 0.0, atoms - 1.0);
        var rowStart = Engine.TensorTile(
            Engine.Reshape(Engine.TensorMultiplyScalar(Engine.TensorArange<double>(0, count, 1), (double)atoms), [count, 1]), [1, atoms]);

        Tensor<int> Slots(Tensor<double> atom) => Engine.Reshape(Engine.TensorAdd(rowStart, atom), [count * atoms]).Cast<int>();
        var upperMass = Engine.TensorMultiply(next, upperShare);
        var lowerMass = Engine.TensorSubtract(next, upperMass);
        var result = new Tensor<double>([count * atoms]);
        result = Engine.TensorScatterAdd(result, Slots(lower), Engine.Reshape(lowerMass, [count * atoms]), 0);
        result = Engine.TensorScatterAdd(result, Slots(upper), Engine.Reshape(upperMass, [count * atoms]), 0);
        return Engine.Reshape(result, [count, atoms]);
    }

    /// <summary>The Kullback-Leibler divergence of every row, which is what the paper ranks transitions by.</summary>
    private List<double> Divergences(Tensor<double> target, Tensor<double> predicted)
    {
        const double floor = 1e-38;
        var ratio = Engine.TensorSubtract(
            Engine.TensorLog(Engine.TensorClamp(target, floor, 1.0)), Engine.TensorLog(Engine.TensorClamp(predicted, floor, 1.0)));
        var rows = Engine.ReduceSum(Engine.TensorMultiply(target, ratio), [1], keepDims: false).ToVector();
        return rows.Select(value => Math.Max(0.0, value)).ToList();
    }

    /// <summary>
    /// Fits the action values, or the atoms' logits, for <paramref name="state"/> to <paramref name="target"/>.
    /// </summary>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (target is null) throw new ArgumentNullException(nameof(target));
        int outputs = _options.ActionSize * (_options.UseDistributional ? _options.NumAtoms : 1);
        if (target.Length != outputs)
        {
            base.Train(state, target);
            return;
        }

        OnlineNetwork.Train(Tensor<T>.FromVector(state), Tensor<T>.FromVector(target));
        TrainingSteps++;
    }
}
