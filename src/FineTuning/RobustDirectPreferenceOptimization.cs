using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Robust DPO: <see cref="DirectPreferenceOptimization{T, TInput, TOutput}"/> with a loss that stays unbiased when some of the
/// preference labels are wrong.
/// </summary>
/// <remarks>
/// <para><see cref="FineTuningOptions{T}.LabelSmoothing"/> ε is the share of pairs whose labels are swapped, below 0.5. The loss is
/// ((1 − ε)·(−log σ(β·h)) − ε·(−log σ(−β·h))) / (1 − 2ε) (Chowdhury et al., "Provably Robust DPO: Aligning Language Models with
/// Noisy Feedback", 2024). With ε = 0, the default, it equals DPO.</para>
/// <para><b>For Beginners:</b> People who compare answers make mistakes. If you know roughly how often, this method corrects
/// for it.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class RobustDirectPreferenceOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public RobustDirectPreferenceOptimization(FineTuningOptions<T> options) : base(options)
    {
        if (options.LabelSmoothing is < 0 or >= 0.5)
            throw new ArgumentOutOfRangeException(nameof(options), "LabelSmoothing is the share of swapped labels: from 0 to below 0.5.");
        options.MethodType = FineTuningMethodType.RDPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "RDPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Pairs(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers) =>
        FineTuningObjectives<T>.Robust(FineTuningObjectives<T>.Scale(answers.LogRatioDifference(), Beta), Options.LabelSmoothing);
}
