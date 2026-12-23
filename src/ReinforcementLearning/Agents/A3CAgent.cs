using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Training;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ReinforcementLearning.Agents.A3C;

/// <summary>
/// Asynchronous advantage actor-critic (Mnih et al., 2016). Several workers play at the same time, each with its own copy
/// of the networks; every few steps a worker computes gradients on its copy, applies them to the shared networks and
/// takes over the new weights.
/// </summary>
/// <remarks>
/// <para>
/// Through the model builder, set <c>RLTrainingOptions.EnvironmentFactory</c> to give every worker its own environment.
/// Used by hand, or with a single environment, the agent is one worker. With several workers a seed fixes the starting
/// weights and each worker's random draws, but not the order of their updates, so runs differ.
/// </para>
/// <para><b>For Beginners:</b> Instead of one player learning from its own games, a team plays at once and shares
/// everything it learns. The variety of their games makes learning steadier.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var agent = new A3CAgent&lt;double&gt;(new A3COptions&lt;double&gt; { StateSize = 4, ActionSize = 2, NumWorkers = 8 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Asynchronous Methods for Deep Reinforcement Learning",
    "https://arxiv.org/abs/1602.01783",
    Year = 2016,
    Authors = "Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K.")]
[PaperOptimizer(OptimizerKind.RmsProp, Rho = 0.99,
                Source = "Mnih et al. 2016, Sec. 4: of the three optimizers investigated, the "
                        + "shared-statistics variant of non-centered RMSProp proved considerably more "
                        + "robust and is the one used, with an RMSProp decay factor of 0.99. No learning "
                        + "rate is declared because the paper samples it from LogUniform rather than "
                        + "fixing it.")]
public partial class A3CAgent<T> : OnPolicyAgentBase<T>, IParallelAgent<T>
{
    private readonly A3COptions<T> _options;
    private readonly object _sharedLock = new();

    // The agent whose networks this worker improves; null for the agent that owns the shared networks.
    [ExternalState]
    private readonly A3CAgent<T>? _shared;

    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public A3CAgent() : this(new A3COptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes, the number of workers and the training settings.</param>
    public A3CAgent(A3COptions<T> options) : base(options)
    {
        Positive(options.NumWorkers, nameof(options.NumWorkers));
        _options = options;
    }

    private A3CAgent(A3COptions<T> options, A3CAgent<T> shared) : this(options)
    {
        _shared = shared;
        TakeOverSharedWeights();
    }

    /// <summary>A rollout also ends with its episode (algorithm S3).</summary>
    internal override LearningSchedule Learning => new(LearningUnit.Rollout, _options.StepsPerUpdate, EndsWithEpisode: true);

    int IParallelAgent<T>.Workers => _options.NumWorkers;

    IRLAgent<T> IParallelAgent<T>.CreateWorker(int index)
    {
        var options = new A3COptions<T>(_options);
        if (options.Seed is int seed) options.Seed = unchecked(seed + index + 1);
        return new A3CAgent<T>(options, this);
    }

    object IParallelAgent<T>.SharedLock => _sharedLock;

    private protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(
        double learningRate, ILearningRateScheduler? schedule)
        => RmsProp(learningRate, schedule);

    /// <summary>
    /// A worker's step: gradients on its own weights, applied to the shared ones with the shared running averages.
    /// </summary>
    private protected override T Apply(Tensor<T> states, Tensor<T> data, int count)
    {
        if (_shared is null) return base.Apply(states, data, count);

        var own = JointParameters();
        T loss;
        Dictionary<Tensor<T>, Tensor<T>> gradients;
        using (var tape = new GradientTape<T>())
        {
            var objective = JointLoss(ForwardBoth(states), data, count);
            gradients = tape.ComputeGradients(objective, own.ToList());
            loss = objective[0];
        }

        lock (_shared._sharedLock)
        {
            _shared.ApplyWorkerGradients(own, gradients, loss);
            TakeOverSharedWeights();
        }

        return loss;
    }

    private void ApplyWorkerGradients(
        IReadOnlyList<Tensor<T>> workerParameters, Dictionary<Tensor<T>, Tensor<T>> gradients, T loss)
    {
        var parameters = JointParameters();
        var mapped = new Dictionary<Tensor<T>, Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        for (int i = 0; i < parameters.Count; i++)
            if (gradients.TryGetValue(workerParameters[i], out var gradient)) mapped[parameters[i]] = gradient;
        StepShared(parameters, mapped, loss);
    }

    private void TakeOverSharedWeights()
    {
        if (_shared is null) return;
        lock (_shared._sharedLock)
        {
            CopyNetworkWeights(_shared.PolicyNetwork, PolicyNetwork);
            if (_shared.ValueNetwork is { } shared && ValueNetwork is { } own) CopyNetworkWeights(shared, own);
        }
    }
}
