using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Kahneman-Tversky Optimization (KTO): learns from single answers that are marked as good or bad.
/// </summary>
/// <remarks>
/// <para>With r = log π(y|x)/π_ref(y|x), a good answer costs 1 − σ(β·(r − KL)) and a bad one 1 − σ(β·(KL − r)), each times its weight. KL is
/// the mean of r over answers that belong to another question, at least zero (Ethayarajh et al., "KTO: Model Alignment as Prospect
/// Theoretic Optimization", 2024, section 4). Those answers are the other ones of the same batch, so the batch size must be at least two.</para>
/// <para>The data is either pairs of ChosenOutputs and RejectedOutputs, or DesirabilityLabels with one entry for each input: the first
/// input marked as desirable has the first of the ChosenOutputs, and so on.</para>
/// <para><b>For Beginners:</b> A thumbs-up or thumbs-down for each answer is enough. You don't need two answers to the same question.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class KahnemanTverskyOptimization<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public KahnemanTverskyOptimization(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.KTO;
    }

    /// <inheritdoc/>
    public override string MethodName => "KTO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.DirectPreference;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    private protected override bool ComparesAnswers => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference)
    {
        if (Options.BatchSize < 2)
            throw new InvalidOperationException("KTO compares each answer with others of its batch: set BatchSize to at least 2.");
        var marked = new List<(Tensor<T> Question, Tensor<T> Answer, bool Desirable)>();
        if (data.HasPairwisePreferenceData)
        {
            foreach (var pair in Pairs(data))
                marked.AddRange(new[] { (pair.Question, pair.Answers[0], true), (pair.Question, pair.Answers[1], false) });
        }
        else if (data.HasUnpairedPreferenceData && data.DesirabilityLabels.Length == data.Inputs.Length
            && data.DesirabilityLabels.Count(good => good) == data.ChosenOutputs.Length)
        {
            int chosen = 0, rejected = 0;
            for (int i = 0; i < data.Inputs.Length; i++)
            {
                bool good = data.DesirabilityLabels[i];
                marked.Add((AsTensor(data.Inputs[i]), AsTensor(good ? data.ChosenOutputs[chosen++] : data.RejectedOutputs[rejected++]), good));
            }
        }
        else
        {
            throw new ArgumentException("KTO needs ChosenOutputs and RejectedOutputs for every input, or one of DesirabilityLabels for every input "
                + "with as many ChosenOutputs as desirable and RejectedOutputs as undesirable inputs.", nameof(data));
        }

        // The second answer of an example is the one before it in its block, which was written for another question.
        return Blocks(marked).SelectMany(block => block.Select((item, i) =>
            new AnswerExample<T>(item.Question, item.Answer, block[(i + block.Count - 1) % block.Count].Answer) { Desirable = item.Desirable })).ToArray();
    }

    private protected override Tensor<T> Loss(ExampleScores<T> answers)
    {
        var distance = Engine.TensorMax(Engine.StopGradient(FineTuningObjectives<T>.Mean(answers.LogRatio(1))), NumOps.Zero);
        return FineTuningObjectives<T>.Prospect(answers.LogRatio(0), answers.Examples.Select(example => example.Desirable).ToArray(),
            distance, Beta, Options.KTODesirableWeight, Options.KTOUndesirableWeight);
    }
}
