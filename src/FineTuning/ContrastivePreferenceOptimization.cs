using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Contrastive Preference Optimization (CPO): DPO's loss without a reference model, plus the likelihood of the chosen answer.
/// </summary>
/// <remarks>
/// <para>The loss is −log σ(β·(log π(chosen) − log π(rejected))) + α·NLL(chosen), with α =
/// <see cref="FineTuningOptions{T}.CPOAlpha"/> (Xu et al., "Contrastive Preference Optimization: Pushing the Boundaries of LLM
/// Performance in Machine Translation", 2024). NLL is the mean over the tokens of the chosen answers.</para>
/// <para><b>For Beginners:</b> CPO teaches the model to write the good answer and to avoid the almost good one.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class ContrastivePreferenceOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public ContrastivePreferenceOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.CPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "CPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Pairs(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers)
    {
        var preference = FineTuningObjectives<T>.Preference(
            FineTuningObjectives<T>.Scale(Engine.TensorSubtract(answers.Sum(0), answers.Sum(1)), Beta), Options.LabelSmoothing);
        double alpha = Options.CPOAlpha ?? 1.0;
        return alpha == 0 ? preference
            : FineTuningObjectives<T>.Add(preference, FineTuningObjectives<T>.Scale(answers.Scores.NegativeLogLikelihood(answers.Rows(0)), alpha));
    }
}
