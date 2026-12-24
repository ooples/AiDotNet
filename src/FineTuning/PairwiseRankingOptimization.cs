using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Preference Ranking Optimization (PRO): learns a whole ranking of answers, the best against all others, then the second against the
/// rest, and so on.
/// </summary>
/// <remarks>
/// <para>For each place the loss is −log of the answer's share exp(s)/Σexp(s) among itself and all worse answers, where s is log π divided by
/// the answer's length. 0.05·(n − 1)² times the negative log-likelihood of the best of n answers is added (Song et al., "Preference
/// Ranking Optimization for Human Alignment", 2023; 0.05 is the weight in the authors' training script).</para>
/// <para><b>For Beginners:</b> If you have several answers to a question in order of quality, PRO uses the whole order.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class PairwiseRankingOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public PairwiseRankingOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.PRO;
    }

    /// <inheritdoc/>
    public override string MethodName => "PRO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.RankingBased;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Rankings(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers)
    {
        var (sum, mean) = (answers.Scores.Sum, answers.Scores.Mean);
        return answers.Average(best => FineTuningObjectives<T>.Add(FineTuningObjectives<T>.Ranking(mean, best),
            FineTuningObjectives<T>.Scale(FineTuningObjectives<T>.Total(FineTuningObjectives<T>.Pick(sum, new[] { best[0] })), -0.05 * (best.Length - 1) * (best.Length - 1))));
    }
}
