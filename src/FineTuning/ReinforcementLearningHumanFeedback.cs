using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Validation;

namespace AiDotNet.FineTuning;

/// <summary>
/// Reinforcement Learning from Human Feedback (RLHF) with Proximal Policy Optimization (PPO).
/// </summary>
/// <remarks>
/// <para>The model answers a batch of questions. Its reward is the reward function's score at the last token, minus
/// <see cref="FineTuningOptions{T}.KLCoefficient"/> times log π/π_ref at every token (Ouyang et al., "Training language models to follow
/// instructions with human feedback", 2022). A value network predicts the reward that is still to come; generalized advantage estimation
/// turns both into an advantage for each token. Then <see cref="FineTuningOptions{T}.PPOEpochsPerBatch"/> updates follow with PPO's clipped
/// losses (Schulman et al., 2017) for the model and the value network, which have an optimizer each.</para>
/// <para><b>For Beginners:</b> A scoring function acts as a coach. The model writes answers, sees the scores and does more of what scored well,
/// without straying too far from where it started.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class ReinforcementLearningHumanFeedback<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    private IFullModel<T, TInput, TOutput>? _valueModel;

    /// <summary>
    /// Sets the reward function for evaluating responses.
    /// </summary>
    /// <param name="rewardFunction">A function that takes (input, output) and returns a reward score.</param>
    public void SetRewardFunction(Func<TInput, TOutput, double> rewardFunction)
    {
        Guard.NotNull(rewardFunction);
        RewardFunction = rewardFunction;
    }

    /// <summary>
    /// Sets the value model for PPO advantage estimation.
    /// </summary>
    /// <param name="valueModel">
    /// A network that takes the model's input and returns one number for each position, or an output like the model's own. It is trained in
    /// place. Without one, a copy of the model is used, whose value is the difference of its first two logits.
    /// </param>
    public void SetValueModel(IFullModel<T, TInput, TOutput> valueModel)
    {
        Guard.NotNull(valueModel);
        _valueModel = valueModel;
    }

    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public ReinforcementLearningHumanFeedback(FineTuningOptions<T> options) : base(options)
    {
        if (options.MethodType != FineTuningMethodType.PPO) options.MethodType = FineTuningMethodType.RLHF;
    }

    /// <inheritdoc/>
    public override string MethodName => "RLHF-PPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.ReinforcementLearning;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => true;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    /// <inheritdoc/>
    public override Task<IFullModel<T, TInput, TOutput>> FineTuneAsync(
        IFullModel<T, TInput, TOutput> baseModel,
        FineTuningData<T, TInput, TOutput> trainingData,
        CancellationToken cancellationToken = default)
    {
        var (reference, policy) = Start(baseModel, trainingData);
        var critic = policy.With(_valueModel is null ? CopyToTrain(reference.Network) : _valueModel as NeuralNetworkBase<T>
            ?? throw new NotSupportedException("The value model must be a neural network."));
        int accumulate = Math.Max(1, Options.GradientAccumulationSteps);
        int batches = (trainingData.Count + Options.BatchSize - 1) / Options.BatchSize;
        int updates = Epochs * ((batches + accumulate - 1) / accumulate) * Options.PPOEpochsPerBatch, update = 0;
        var policyTrainer = new AnswerTrainer<T>(policy.Network, Options, LearningRate, updates, UsesDropout);
        var criticTrainer = new AnswerTrainer<T>(critic.Network, Options, LearningRate, updates, UsesDropout);
        for (int epoch = 0; epoch < Epochs; epoch++)
        {
            var parts = Blocks(Shuffled(trainingData.Inputs)).ToArray();
            for (int first = 0; first < parts.Length; first += accumulate)
            {
                var played = parts.Skip(first).Take(accumulate).Select(inputs => Play(inputs, reference, policy, critic)).ToArray();
                CurrentMetrics.AverageReward = played.Average(part => part.Score);
                CurrentMetrics.KLDivergence = played.Average(part => part.Distance);
                for (int pass = 0; pass < Options.PPOEpochsPerBatch; pass++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    CurrentMetrics.PolicyLoss = policyTrainer.Update(played.Select(part => (part.Batch.Input, (Func<Tensor<T>, Tensor<T>>)(output =>
                    {
                        var loss = FineTuningObjectives<T>.ClippedPolicy(policy.Score(output, part.Batch), part.Old, part.Advantages, Options.PPOClipRange);
                        return Options.EntropyCoefficient == 0 ? loss : FineTuningObjectives<T>.Add(loss, FineTuningObjectives<T>.Scale(
                            FineTuningObjectives<T>.TokenMean(policy.Entropy(output, part.Batch), part.Batch), -Options.EntropyCoefficient));
                    }))).ToArray());
                    CurrentMetrics.ValueLoss = criticTrainer.Update(played.Select(part => (part.Batch.Input, (Func<Tensor<T>, Tensor<T>>)(output =>
                        FineTuningObjectives<T>.ClippedValue(critic.Values(output, part.Batch), part.Values, part.Returns, part.Batch, Options.PPOClipRange)))).ToArray());
                    Record(policyTrainer, epoch, ++update, updates, CurrentMetrics.PolicyLoss);
                }
            }
        }

        return Task.FromResult(Finish(policy));
    }

    /// <inheritdoc/>
    public override Task<FineTuningMetrics<T>> EvaluateAsync(
        IFullModel<T, TInput, TOutput> model,
        FineTuningData<T, TInput, TOutput> evaluationData,
        CancellationToken cancellationToken = default) => EvaluateRewards(model, evaluationData, 1.0, cancellationToken);

    /// <summary>What the policy wrote for a batch of questions, and what the updates need to know about it.</summary>
    private sealed record Rollout(AnswerBatch<T> Batch, Tensor<T> Old, Tensor<T> Values, Tensor<T> Returns, Tensor<T> Advantages, double Score, double Distance);

    private Rollout Play(IReadOnlyList<TInput> inputs, AnswerModel<T> reference, AnswerModel<T> policy, AnswerModel<T> critic)
    {
        var written = inputs.Select(input => new AnswerExample<T>(AsTensor(input),
            policy.Sample(AsTensor(input), 1, Sampling(1.0), Options.MaxNewTokens, Options.EndOfTextToken, Random))).ToArray();
        var scores = written.Select((example, i) => Reward(inputs[i], example.Answers[0])).ToArray();
        var batch = Prepare(policy, written);
        var old = policy.Evaluate(batch).Tokens;
        var values = critic.Values(critic.Output(batch), batch);
        var ratio = Engine.TensorSubtract(old, reference.Evaluate(batch).Tokens);
        var (returns, advantages) = Estimate(scores, ratio.ToArray().Select(NumOps.ToDouble).ToArray(), values.ToArray().Select(NumOps.ToDouble).ToArray(), batch);
        double distance = NumOps.ToDouble(FineTuningObjectives<T>.Mean(FineTuningObjectives<T>.RowSum(ratio)).ToArray()[0]);
        return new Rollout(batch, old, values, returns, advantages, scores.Average(), distance);
    }

    /// <summary>Generalized advantage estimation (Schulman et al., 2016), with advantages scaled to mean 0 and variance 1.</summary>
    [AiDotNet.Attributes.ScalarKernel("Each token's advantage depends on the next one's, and answers have a few hundred tokens.")]
    private (Tensor<T> Returns, Tensor<T> Advantages) Estimate(double[] scores, double[] ratio, double[] values, AnswerBatch<T> batch)
    {
        double klWeight = Options.KLCoefficient ?? 0.02;
        var advantages = new double[values.Length];
        var returns = new double[values.Length];
        var used = new List<int>();
        for (int row = 0; row < batch.Rows; row++)
        {
            double next = 0, nextValue = 0;
            for (int k = batch.Lengths[row] - 1; k >= 0; k--)
            {
                int at = row * batch.Columns + k;
                double reward = -klWeight * ratio[at] + (k == batch.Lengths[row] - 1 ? scores[row] : 0);
                next = reward + Options.Gamma * nextValue - values[at] + Options.Gamma * Options.GAELambda * next;
                nextValue = values[at];
                (advantages[at], returns[at]) = (next, next + values[at]);
                used.Add(at);
            }
        }

        double mean = used.Average(at => advantages[at]);
        double deviation = used.Count > 1 ? Math.Sqrt(used.Sum(at => (advantages[at] - mean) * (advantages[at] - mean)) / (used.Count - 1) + 1e-8) : 1;
        foreach (int at in used) advantages[at] = (advantages[at] - mean) / deviation;
        return (Table(returns), Table(advantages));

        Tensor<T> Table(double[] cells) => new(cells.Select(cell => NumOps.FromDouble(cell)).ToArray(), new[] { batch.Rows, batch.Columns });
    }
}
