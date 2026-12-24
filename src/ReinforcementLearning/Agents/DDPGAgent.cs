using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;
using AiDotNet.ReinforcementLearning.Policies.Exploration;

namespace AiDotNet.ReinforcementLearning.Agents.DDPG;

/// <summary>
/// Deep Deterministic Policy Gradient (DDPG) agent for continuous control.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DDPG is an actor-critic algorithm designed for continuous action spaces. It learns
/// a deterministic policy (actor) and uses an off-policy approach with experience replay
/// and target networks, extending DQN ideas to continuous control.
/// </para>
/// <para><b>For Beginners:</b>
/// DDPG is perfect for controlling things that need precise, continuous adjustments like:
/// - Robot arm angles (not just "left" or "right", but exact degrees)
/// - Car steering and acceleration (smooth continuous values)
/// - Temperature control, volume levels, etc.
///
/// Key components:
/// - **Actor**: Learns the best action to take (deterministic policy)
/// - **Critic**: Evaluates how good that action is (Q-value)
/// - **Target Networks**: Stable copies for training
/// - **Exploration Noise**: Adds randomness during training for exploration
///
/// Think of it like learning to drive: the actor is your decision-making (how much to
/// turn the wheel), the critic is your judgment (was that a good turn?), and noise
/// is trying slight variations to discover better techniques.
/// </para>
/// <para><b>Reference:</b>
/// Lillicrap et al., "Continuous control with deep reinforcement learning", 2015.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DDPG agent for continuous control tasks
/// var options = new DDPGOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, ActorLearningRate = 0.001 };
/// var agent = new DDPGAgent&lt;double&gt;(options);
///
/// // Select a continuous action for the current state
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Continuous Control with Deep Reinforcement Learning",
    "https://arxiv.org/abs/1509.02971",
    Year = 2016,
    Authors = "Lillicrap, T. P., Hunt, J. J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D., & Wierstra, D.")]
public partial class DDPGAgent<T> : ContinuousOffPolicyAgentBase<T>
{
    private const string ActorId = "ddpg/actor";
    private const string CriticId = "ddpg/critic";

    private readonly DDPGOptions<T> _options;
    // Restarts with every episode, so it is not saved.
    [ExternalState]
    private readonly OrnsteinUhlenbeckNoise<T> _noise;

    [ParameterAlias(ActorId)]
    private readonly NeuralNetwork<T> _actor;
    [ParameterAlias(CriticId)]
    private readonly NeuralNetwork<T> _critic;
    [Buffer]
    private readonly NeuralNetwork<T> _targetActor;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic;

    /// <summary>Initializes an agent for four state values and two action dimensions.</summary>
    public DDPGAgent() : this(new DDPGOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public DDPGAgent(DDPGOptions<T> options)
        : base(options, options is null ? throw new ArgumentNullException(nameof(options)) : options.ActorLearningRate, options.CriticLossFunction)
    {
        _options = options;
        foreach (double value in new[] { options.ExplorationNoise, options.ExplorationNoiseTheta, options.ExplorationNoiseTimeStep, options.CriticWeightDecay, options.OutputWeightRange })
            if (!(value >= 0.0) || double.IsInfinity(value))
                throw new ArgumentOutOfRangeException(
                    nameof(options), value, "The noise, weight decay and output range settings must be finite and not negative.");
        _noise = new OrnsteinUhlenbeckNoise<T>(
            options.ActionSize, options.ExplorationNoiseTheta, options.ExplorationNoise, dt: options.ExplorationNoiseTimeStep);
        _actor = CreateActor();
        _critic = CreateCritic();
        _targetActor = CreateActor();
        _targetCritic = CreateCritic();
        CopyToTargets();
        Networks.AddRange([_actor, _critic, _targetActor, _targetCritic]);
        SaveOptimizerOf(_actor);
        SaveOptimizerOf(_critic);
    }

    // Hidden layers start uniform in +-1/sqrt(fan-in), which is what the Torch default gives, and output layers in a
    // small range, so that the first actions and values are near zero.
    private NeuralNetwork<T> CreateActor()
    {
        var layers = _options.ActorHiddenLayers.Select(HiddenLayer).ToList();
        layers.Add(new DenseLayer<T>(
            _options.ActionSize, (IActivationFunction<T>)new TanhActivation<T>(), OutputInitialization()));
        return CreateNetwork(_options.StateSize, _options.ActionSize, layers, CreateNetworkOptimizer(_options.ActorLearningRate));
    }

    private NeuralNetwork<T> CreateCritic()
    {
        var layers = _options.CriticHiddenLayers
            .Select((width, index) => index == 0
                ? new StateThenActionLayer<T>(
                    _options.StateSize, _options.ActionSize, width, new TorchDefaultInitializationStrategy<T>(Random))
                : HiddenLayer(width))
            .ToList();
        layers.Add(new DenseLayer<T>(1, (IActivationFunction<T>)new IdentityActivation<T>(), OutputInitialization()));
        return CreateNetwork(_options.StateSize + _options.ActionSize, 1, layers, CreateCriticOptimizer());
    }

    private ILayer<T> HiddenLayer(int width) => new DenseLayer<T>(
        width, (IActivationFunction<T>)new ReLUActivation<T>(), new TorchDefaultInitializationStrategy<T>(Random));

    private IInitializationStrategy<T> OutputInitialization()
        => new SeededUniformInitializationStrategy<T>(_options.OutputWeightRange, Random);

    // The decay belongs to the gradient (L2), as in the paper, and not to the weights directly (AdamW).
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateCriticOptimizer()
        => new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = NumOps.ToDouble(_options.CriticLearningRate),
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
            Regularization = new L2Regularization<T, Tensor<T>, Tensor<T>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = _options.CriticWeightDecay }),
        });

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(ActorId, _actor);
        RegisterParameterComponent(CriticId, _critic);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        if (!RestoringSavedState) CopyToTargets();
    }

    private void CopyToTargets()
    {
        CopyNetworkWeights(_actor, _targetActor);
        CopyNetworkWeights(_critic, _targetCritic);
    }

    /// <summary>The actor's action, with Ornstein-Uhlenbeck noise during training.</summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (DrawsWarmupAction(training)) return UniformAction();
        var action = OutputFor(_actor, state);
        return training ? _noise.GetExplorationAction(state, action, action.Length, Random) : action;
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        _noise.Reset();
    }

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        int count = sample.Count;
        var nextPairs = StateActions(sample.NextStates, _targetActor.Predict(sample.NextStates));
        var targets = sample.Targets(RLTensorOps.FirstColumn(_targetCritic.Predict(nextPairs), count));
        var stateActions = StateActions(sample.States, sample.Actions);
        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(RLTensorOps.FirstColumn(_critic.Predict(stateActions), count), targets);

        T criticLoss = TrainCritic(_critic, stateActions, targets, sample.Weights, _options.CriticLossFunction);
        T actorLoss = TrainActorThroughCritic(_actor, _critic, sample.States);
        return NumOps.Add(criticLoss, actorLoss);
    }

    private protected override void AfterUpdate(long updates)
    {
        if (TargetsFollow(updates))
        {
            FollowOnline(_actor, _targetActor);
            FollowOnline(_critic, _targetCritic);
        }
    }
}
