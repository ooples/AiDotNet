using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Rank Responses to align Human Feedback (RRHF): a worse answer must not be more likely than a better one.
/// </summary>
/// <remarks>
/// <para>With s = log π divided by the answer's length, the loss is Σ max(0, s(worse) − s(better) + margin) over all pairs of a ranking, plus
/// the negative log-likelihood of the best answer (Yuan et al., "RRHF: Rank Responses to Align Language Models with Human Feedback
/// without tears", 2023, equations 2 to 4). The paper has no margin, which is <see cref="FineTuningOptions{T}.RankingMargin"/> = 0.</para>
/// <para><b>For Beginners:</b> Pairs that are already in the right order cost nothing, so the model only changes where it is wrong.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class RankResponsesHumanFeedback<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public RankResponsesHumanFeedback(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.RRHF;
    }

    /// <inheritdoc/>
    public override string MethodName => "RRHF";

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
        return answers.Average(best => Engine.TensorSubtract(FineTuningObjectives<T>.PairwiseHinge(mean, best, Options.RankingMargin),
            FineTuningObjectives<T>.Total(FineTuningObjectives<T>.Pick(sum, new[] { best[0] }))));
    }
}
