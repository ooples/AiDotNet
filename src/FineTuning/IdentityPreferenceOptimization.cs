using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Identity Preference Optimization (IPO): like DPO, but it pulls the difference between the answers to a fixed value instead of
/// making it as large as possible.
/// </summary>
/// <remarks>
/// <para>The loss is (h − 1/(2β))², with h as in <see cref="DirectPreferenceOptimization{T, TInput, TOutput}"/> (Azar et al., "A General
/// Theoretical Paradigm to Understand Learning from Human Preferences", 2023, equation 17, where β is called τ). As in Hugging
/// Face's TRL, log-probabilities are averages per token.</para>
/// <para><b>For Beginners:</b> DPO can become overconfident when every label agrees. IPO stops once the better answer is ahead by
/// a set amount.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class IdentityPreferenceOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public IdentityPreferenceOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.IPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "IPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Pairs(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers) => FineTuningObjectives<T>.Identity(answers.LogRatioDifference(perToken: true), Beta);
}
