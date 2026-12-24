using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Simple Preference Optimization (SimPO): compares answers by their probability per token, with a margin and without a reference model.
/// </summary>
/// <remarks>
/// <para>The loss is −log σ(β·(s(chosen) − s(rejected)) − γ), where s is log π divided by the answer's length, β is
/// <see cref="FineTuningOptions{T}.SimPOBeta"/> and γ is <see cref="FineTuningOptions{T}.SimPOGamma"/> (Meng et al., "SimPO: Simple
/// Preference Optimization with a Reference-Free Reward", 2024, equation 6).</para>
/// <para><b>For Beginners:</b> SimPO needs less memory and time than DPO, because the original model isn't asked again.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class SimplePreferenceOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public SimplePreferenceOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.SimPO;
    }

    /// <inheritdoc/>
    public override string MethodName => "SimPO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => Pairs(data);

    private protected override Tensor<T> Loss(ExampleScores<T> answers) => FineTuningObjectives<T>.Preference(FineTuningObjectives<T>.AddConstant(
        FineTuningObjectives<T>.Scale(Engine.TensorSubtract(answers.Mean(0), answers.Mean(1)), Options.SimPOBeta ?? 2.0), -Options.SimPOGamma), Options.LabelSmoothing);
}
