using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Self-Play Fine-Tuning (SPIN): the model learns to prefer the answers in the data over those it wrote itself before the
/// current round.
/// </summary>
/// <remarks>
/// <para>In each of <see cref="FineTuningOptions{T}.SPINIterations"/> rounds the current model answers every question once. It then trains for
/// <see cref="FineTuningOptions{T}.Epochs"/> with DPO's loss: the answer from the data is chosen, its own is rejected, and the model at the
/// start of the round is the reference (Chen et al., "Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models", 2024,
/// algorithm 1).</para>
/// <para><b>For Beginners:</b> Like a chess player who trains against an earlier self. You only need questions with good answers.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class SelfPlayFineTuning<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public SelfPlayFineTuning(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.SPIN;
    }

    /// <inheritdoc/>
    public override string MethodName => "SPIN";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.SelfPlay;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    /// <inheritdoc/>
    public override Task<IFullModel<T, TInput, TOutput>> FineTuneAsync(
        IFullModel<T, TInput, TOutput> baseModel,
        FineTuningData<T, TInput, TOutput> trainingData,
        CancellationToken cancellationToken = default)
    {
        var (_, policy) = Start(baseModel, trainingData);
        int updates = 0;
        for (int round = 0; round < Options.SPINIterations; round++)
        {
            var examples = Examples(trainingData, policy);
            ScoreReference(policy, examples);
            updates = Train(policy, examples, updates, cancellationToken);
        }

        return Task.FromResult(Finish(policy));
    }

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) => data.HasSFTData
        ? data.Inputs.Select((question, i) => new AnswerExample<T>(AsTensor(question), AsTensor(data.Outputs[i]),
            reference.Sample(AsTensor(question), 1, Sampling(1.0), Options.MaxNewTokens, Options.EndOfTextToken, Random)[0])).ToArray()
        : throw new ArgumentException("SPIN needs one of Outputs for every input.", nameof(data));

    private protected override Tensor<T> Loss(ExampleScores<T> answers) =>
        FineTuningObjectives<T>.Preference(FineTuningObjectives<T>.Scale(answers.LogRatioDifference(), Beta), Options.LabelSmoothing);
}
