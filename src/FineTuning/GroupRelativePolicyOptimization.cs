using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Validation;

namespace AiDotNet.FineTuning;

/// <summary>
/// Group Relative Policy Optimization (GRPO): the model writes several answers to each question and learns from how each one's reward
/// compares with the others.
/// </summary>
/// <remarks>
/// <para>For each batch of questions the model writes <see cref="FineTuningOptions{T}.GRPOGroupSize"/> answers. An answer's advantage is its reward
/// minus the group's mean, divided by the group's standard deviation. The loss is PPO's clipped objective for every token plus
/// <see cref="FineTuningOptions{T}.KLCoefficient"/> times the distance to the starting model (Shao et al., "DeepSeekMath: Pushing the Limits of
/// Mathematical Reasoning in Open Language Models", 2024, equations 3 and 4). There is one update for each batch of answers.</para>
/// <para><b>For Beginners:</b> You write a function that scores an answer, for example 1 if the result is right. The model tries several answers
/// and does more of what scored above average. No second network is needed.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class GroupRelativePolicyOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>
    /// Sets the reward function for evaluating responses.
    /// </summary>
    /// <param name="rewardFunction">A function that takes (input, output) and returns a reward score.</param>
    public void SetRewardFunction(Func<TInput, TOutput, double> rewardFunction)
    {
        Guard.NotNull(rewardFunction);
        RewardFunction = rewardFunction;
    }

    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public GroupRelativePolicyOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.GRPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "GRPO";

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
        if (Options.GRPOGroupSize < 2 || Options.GRPOTemperature <= 0)
            throw new InvalidOperationException("GRPO needs GRPOGroupSize of at least 2 and GRPOTemperature above zero.");
        var (reference, policy) = Start(baseModel, trainingData);
        double klWeight = Options.KLCoefficient ?? 0.04, temperature = Options.GRPOTemperature;
        Train(policy.Network, trainingData.Inputs, inputs =>
        {
            var groups = inputs.Select(input => new AnswerExample<T>(AsTensor(input),
                policy.Sample(AsTensor(input), Options.GRPOGroupSize, Sampling(temperature), Options.MaxNewTokens, Options.EndOfTextToken, Random))).ToArray();
            var rewards = groups.Select((group, i) => group.Answers.Select(answer => Reward(inputs[i], answer)).ToArray()).ToArray();
            CurrentMetrics.AverageReward = rewards.Average(group => group.Average());
            CurrentMetrics.GroupRewardVariance = rewards.Average(group => group.Sum(reward => Math.Pow(reward - group.Average(), 2)) / (group.Length - 1));

            var batch = Prepare(policy, groups);
            var old = policy.Evaluate(batch, temperature).Tokens;
            var start = klWeight == 0 ? null : reference.Evaluate(batch, temperature).Tokens;
            var advantages = rewards.SelectMany(FineTuningObjectives<T>.Advantages).ToArray();
            return (batch.Input, output => FineTuningObjectives<T>.GroupRelative(
                policy.Score(output, batch, temperature), old, start, advantages, Options.PPOClipRange, klWeight));
        }, 0, cancellationToken);
        return Task.FromResult(Finish(policy));
    }

    /// <inheritdoc/>
    public override Task<FineTuningMetrics<T>> EvaluateAsync(
        IFullModel<T, TInput, TOutput> model,
        FineTuningData<T, TInput, TOutput> evaluationData,
        CancellationToken cancellationToken = default) => EvaluateRewards(model, evaluationData, Options.GRPOTemperature, cancellationToken);
}
