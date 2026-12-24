using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Odds Ratio Preference Optimization (ORPO): supervised fine-tuning on the chosen answers and a preference loss in one step.
/// </summary>
/// <remarks>
/// <para>The loss is NLL(chosen) − λ·log σ(log odds(chosen) − log odds(rejected)), where odds(y) = p/(1 − p), p is the geometric mean
/// of the answer's token probabilities and λ is <see cref="FineTuningOptions{T}.ORPOLambda"/> (Hong et al., "ORPO: Monolithic
/// Preference Optimization without Reference Model", 2024, equations 6 and 7).</para>
/// <para><b>For Beginners:</b> ORPO learns to write good answers and to prefer them over bad ones at the same time, so you don't
/// need a separate supervised stage first.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class OddsRatioPreferenceOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public OddsRatioPreferenceOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.ORPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "ORPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Pairs(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers) => FineTuningObjectives<T>.Add(
        answers.Scores.NegativeLogLikelihood(answers.Rows(0)),
        FineTuningObjectives<T>.Scale(FineTuningObjectives<T>.OddsRatio(answers.Mean(0), answers.Mean(1)), Options.ORPOLambda));
}
