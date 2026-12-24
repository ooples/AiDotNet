using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ReinforcementLearning.Agents.TD3;

/// <summary>
/// Twin Delayed Deep Deterministic Policy Gradient (TD3) agent for continuous control.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TD3 improves upon DDPG with three key innovations:
/// 1. Twin Q-Networks: Uses two Q-functions to reduce overestimation bias
/// 2. Delayed Policy Updates: Updates policy less frequently than Q-networks
/// 3. Target Policy Smoothing: Adds noise to target actions for robustness
/// </para>
/// <para><b>For Beginners:</b>
/// TD3 is one of the best algorithms for continuous control tasks (like robot movement).
/// It's more stable and robust than DDPG.
///
/// Key innovations:
/// - **Twin Critics**: Uses two Q-networks and takes the minimum to avoid overoptimism
/// - **Delayed Updates**: Waits before updating the policy to let Q-values stabilize
/// - **Target Smoothing**: Adds noise to target actions to prevent exploitation of errors
///
/// Think of it like getting a second opinion before making decisions, and taking time
/// to verify information before acting on it.
///
/// Used by: Robotic control, autonomous systems, continuous optimization
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TD3 agent for stable continuous control
/// var options = new TD3Options&lt;double&gt; { StateSize = 4, ActionSize = 2};
/// var agent = new TD3Agent&lt;double&gt;(options);
///
/// // Select a continuous action with target policy smoothing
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
[ResearchPaper("Addressing Function Approximation Error in Actor-Critic Methods",
    "https://arxiv.org/abs/1802.09477",
    Year = 2018,
    Authors = "Fujimoto, S., van Hoof, H., & Meger, D.")]
public partial class TD3Agent<T> : ContinuousOffPolicyAgentBase<T>
{
    private const string ActorId = "td3/actor";
    private const string Critic1Id = "td3/critic1";
    private const string Critic2Id = "td3/critic2";

    private readonly TD3Options<T> _options;

    [ParameterAlias(ActorId)]
    private readonly NeuralNetwork<T> _actor;
    [ParameterAlias(Critic1Id)]
    private readonly NeuralNetwork<T> _critic1;
    [ParameterAlias(Critic2Id)]
    private readonly NeuralNetwork<T> _critic2;
    [Buffer]
    private readonly NeuralNetwork<T> _targetActor;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic1;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic2;

    /// <summary>Initializes an agent for four state values and two action dimensions.</summary>
    public TD3Agent() : this(new TD3Options<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are those of the authors' code.</param>
    public TD3Agent(TD3Options<T> options)
        : base(Checked(options), options.ActorLearningRate, options.CriticLossFunction)
    {
        _options = options;
        _actor = CreateActor();
        _critic1 = CreateCritic();
        _critic2 = CreateCritic();
        _targetActor = CreateActor();
        _targetCritic1 = CreateCritic();
        _targetCritic2 = CreateCritic();
        CopyToTargets();
        Networks.AddRange([_actor, _critic1, _critic2, _targetActor, _targetCritic1, _targetCritic2]);
        SaveOptimizerOf(_actor);
        SaveOptimizerOf(_critic1);
        SaveOptimizerOf(_critic2);
    }

    private static TD3Options<T> Checked(TD3Options<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.PolicyUpdateFrequency, nameof(options.PolicyUpdateFrequency));
        foreach (double noise in new[] { options.ExplorationNoise, options.TargetPolicyNoise, options.TargetNoiseClip })
            if (!(noise >= 0.0) || double.IsInfinity(noise))
                throw new ArgumentOutOfRangeException(nameof(options), noise, "The noise settings must be finite and not negative.");
        return options;
    }

    private NeuralNetwork<T> CreateActor() => CreateMlp(
        _options.StateSize, _options.ActorHiddenLayers, _options.ActionSize, new TanhActivation<T>(),
        CreateNetworkOptimizer(_options.ActorLearningRate));

    private NeuralNetwork<T> CreateCritic() => CreateMlp(
        _options.StateSize + _options.ActionSize, _options.CriticHiddenLayers, 1, new IdentityActivation<T>(),
        CreateNetworkOptimizer(_options.CriticLearningRate));

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(ActorId, _actor);
        RegisterParameterComponent(Critic1Id, _critic1);
        RegisterParameterComponent(Critic2Id, _critic2);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        if (!RestoringSavedState) CopyToTargets();
    }

    private void CopyToTargets()
    {
        CopyNetworkWeights(_actor, _targetActor);
        CopyNetworkWeights(_critic1, _targetCritic1);
        CopyNetworkWeights(_critic2, _targetCritic2);
    }

    /// <summary>The actor's action, with Gaussian exploration noise during training.</summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (DrawsWarmupAction(training)) return UniformAction();
        var action = OutputFor(_actor, state);
        if (!training) return action;
        var noise = RLTensorOps.NormalRandom(Random, action.Length, NumOps.Zero, NumOps.FromDouble(_options.ExplorationNoise));
        return ClipAction(Engine.Add(action, noise));
    }

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        int count = sample.Count;
        T limit = NumOps.FromDouble(_options.TargetNoiseClip);
        var smoothing = Engine.TensorClamp(
            Engine.TensorMultiplyScalar(StandardNormal(count, _options.ActionSize), NumOps.FromDouble(_options.TargetPolicyNoise)),
            NumOps.Negate(limit), limit);
        var nextActions = Engine.TensorClamp(
            Engine.TensorAdd(_targetActor.Predict(sample.NextStates), smoothing), NumOps.FromDouble(-1.0), NumOps.One);
        var targets = sample.Targets(SmallerValue(_targetCritic1, _targetCritic2, StateActions(sample.NextStates, nextActions)));

        var stateActions = StateActions(sample.States, sample.Actions);
        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(RLTensorOps.FirstColumn(_critic1.Predict(stateActions), count), targets);
        T loss = NumOps.Add(
            TrainCritic(_critic1, stateActions, targets, sample.Weights, _options.CriticLossFunction),
            TrainCritic(_critic2, stateActions, targets, sample.Weights, _options.CriticLossFunction));

        long update = CompletedUpdates + 1;
        if (update % _options.PolicyUpdateFrequency == 0)
            TrainActorThroughCritic(_actor, _critic1, sample.States);

        return loss;
    }

    private protected override void AfterUpdate(long updates)
    {
        // The target frequency counts delayed policy updates, not critic gradients.
        int delay = _options.PolicyUpdateFrequency;
        if (updates % delay != 0 || !TargetsFollow(updates / delay)) return;
        FollowOnline(_critic1, _targetCritic1);
        FollowOnline(_critic2, _targetCritic2);
        FollowOnline(_actor, _targetActor);
    }
}
