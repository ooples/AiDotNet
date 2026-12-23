using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.PPO;

/// <summary>
/// Proximal policy optimization (Schulman et al., 2017): it collects a rollout, then makes several passes of minibatch
/// updates over it with an objective that stops rewarding moves far from the collecting policy.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> PPO reuses each batch of experience several times, and a limit on how far the policy may
/// change keeps that safe. It is a good first choice for most problems.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var agent = new PPOAgent&lt;double&gt;(new PPOOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 });
/// Vector&lt;double&gt; action = agent.SelectAction(state);
/// agent.StoreExperience(state, action, reward, nextState, done);
/// agent.Train(); // learns once StepsPerUpdate steps are collected
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Proximal Policy Optimization Algorithms",
    "https://arxiv.org/abs/1707.06347",
    Year = 2017,
    Authors = "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.")]
public partial class PPOAgent<T> : OnPolicyAgentBase<T>
{
    private readonly PPOOptions<T> _options;

    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public PPOAgent() : this(new PPOOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public PPOAgent(PPOOptions<T> options) : base(Checked(options))
    {
        _options = options;
    }

    private static PPOOptions<T> Checked(PPOOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.MiniBatchSize, nameof(options.MiniBatchSize));
        Positive(options.TrainingEpochs, nameof(options.TrainingEpochs));
        if (!(MathHelper.GetNumericOperations<T>().ToDouble(options.ClipEpsilon) > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.ClipEpsilon, "ClipEpsilon must be positive.");
        if (options.ValueClipRange is double range && !(range > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), range, "ValueClipRange must be positive.");
        if (options.TargetKl is double kl && !(kl > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), kl, "TargetKl must be positive.");
        if (options.ValueClipRange is not null && options.ValueLossFunction is not LossFunctions.MeanSquaredErrorLoss<T>)
            throw new NotSupportedException("ValueClipRange clips the squared error, so it needs MeanSquaredErrorLoss as ValueLossFunction.");
        return options;
    }

    /// <summary>TrainingEpochs passes over the rollout in shuffled minibatches.</summary>
    private protected override T Learn(PolicyRollout<T> rollout)
    {
        T total = NumOps.Zero;
        int steps = 0;
        bool moved = false;
        for (int epoch = 0; epoch < _options.TrainingEpochs && !moved; epoch++)
        {
            var order = Enumerable.Range(0, rollout.Count).OrderBy(_ => Random.Next()).ToList();
            for (int start = 0; start < order.Count && !moved; start += _options.MiniBatchSize)
            {
                var rows = order.GetRange(start, Math.Min(_options.MiniBatchSize, order.Count - start));
                moved = _options.TargetKl is double target && KlDivergence(rollout, rows) > 1.5 * target;
                if (moved) break;
                total = NumOps.Add(total, Step(rollout, rows));
                steps++;
            }
        }

        return NumOps.Divide(total, NumOps.FromDouble(Math.Max(1, steps)));
    }

    // The low-variance estimate mean(r - 1 - log r) of http://joschu.net/blog/kl-approx.html, as in Stable-Baselines3.
    private double KlDivergence(PolicyRollout<T> rollout, IReadOnlyList<int> rows)
    {
        var states = RLTensorOps.StackRows(rows.Select(row => rollout.StateRows[row]).ToList());
        var actions = RLTensorOps.StackRows(rows.Select(row => rollout.ActionRows[row]).ToList());
        var logRatio = Engine.Subtract(
            LogProbabilityAndEntropy(PolicyNetwork.Predict(states), actions, rows.Count).LogProbability.ToVector(),
            Vector<T>.FromEnumerable(rows.Select(row => rollout.LogProbabilities[row])));
        double sum = NumOps.ToDouble(Engine.Sum(Engine.Subtract(Engine.Exp(logRatio), logRatio)));
        return sum / rows.Count - 1.0;
    }

    /// <summary>The clipped surrogate objective (equation 7).</summary>
    private protected override Tensor<T> PolicyObjective(
        Tensor<T> logProbabilities, Tensor<T> advantages, Tensor<T> oldLogProbabilities)
    {
        var ratio = Engine.TensorExp(Engine.TensorSubtract(logProbabilities, oldLogProbabilities));
        var limited = Engine.TensorClamp(
            ratio, NumOps.Subtract(NumOps.One, _options.ClipEpsilon), NumOps.Add(NumOps.One, _options.ClipEpsilon));
        // -min(a, b) = max(-a, -b)
        return Engine.ReduceMean(
            Engine.TensorMax(
                Engine.TensorNegate(Engine.TensorMultiply(ratio, advantages)),
                Engine.TensorNegate(Engine.TensorMultiply(limited, advantages))),
            [0], keepDims: false);
    }

    private protected override Tensor<T> ValueObjective(Tensor<T> values, Tensor<T> returns, Tensor<T> oldValues)
    {
        if (_options.ValueClipRange is not double range) return base.ValueObjective(values, returns, oldValues);
        var limited = Engine.TensorAdd(
            oldValues,
            Engine.TensorClamp(Engine.TensorSubtract(values, oldValues), NumOps.FromDouble(-range), NumOps.FromDouble(range)));
        var free = Engine.TensorSubtract(values, returns);
        var bound = Engine.TensorSubtract(limited, returns);
        return Engine.ReduceMean(
            Engine.TensorMax(Engine.TensorMultiply(free, free), Engine.TensorMultiply(bound, bound)), [0], keepDims: false);
    }
}
