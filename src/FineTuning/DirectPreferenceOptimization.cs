using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Direct Preference Optimization (DPO): raises the probability of the chosen answer over the rejected one, relative to the
/// model that training started from.
/// </summary>
/// <remarks>
/// <para>The loss is −log σ(β·h), where h = log π(chosen)/π_ref(chosen) − log π(rejected)/π_ref(rejected) (Rafailov et al.,
/// "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", 2023, equation 7).
/// <see cref="FineTuningOptions{T}.LabelSmoothing"/> ε mixes in the loss of the swapped pair with weight ε (Mitchell, 2023).</para>
/// <para><b>For Beginners:</b> You give two answers to each question and say which one is better. The model learns to prefer the
/// better one without moving far from what it already knew. No reward model is needed.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class DirectPreferenceOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public DirectPreferenceOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.DPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "DPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Pairs(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers) =>
        FineTuningObjectives<T>.Preference(FineTuningObjectives<T>.Scale(answers.LogRatioDifference(), Beta), Options.LabelSmoothing);
}
