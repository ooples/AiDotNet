using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Constitutional AI, supervised stage: the model criticises and rewrites its own answers under a set of principles, then learns
/// from the rewritten ones.
/// </summary>
/// <remarks>
/// <para>If the data has CritiqueRevisions, their revised answers are learned. Otherwise a language model writes an answer to each
/// question, and <see cref="FineTuningOptions{T}.CritiqueIterations"/> times a critique and a revision under a principle drawn at random
/// from <see cref="FineTuningOptions{T}.ConstitutionalPrinciples"/>; this needs <c>AiModelBuilder.ConfigureTokenizer</c>. Every revision is an
/// example (Bai et al., "Constitutional AI: Harmlessness from AI Feedback", 2022, section 3). The paper's second stage, reinforcement learning
/// against a preference model, is <see cref="ReinforcementLearningHumanFeedback{T, TInput, TOutput}"/> with that model as reward.</para>
/// <para><b>For Beginners:</b> You write down rules such as "be honest". The model checks its answers against them, corrects them and learns
/// from the corrections. It must already follow instructions for this to work.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class ConstitutionalAIFineTuning<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public ConstitutionalAIFineTuning(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.ConstitutionalAI;
    }

    /// <inheritdoc/>
    public override string MethodName => "CAI";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.Constitutional;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => false;

    /// <summary>
    /// Gets the constitutional principles used for training.
    /// </summary>
    public string[] Principles => Options.ConstitutionalPrinciples;

    private protected override bool ComparesAnswers => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference)
    {
        if (data.CritiqueRevisions.Length > 0)
        {
            return data.CritiqueRevisions.Length == data.Inputs.Length
                ? data.Inputs.Select((question, i) => new AnswerExample<T>(AsTensor(question), AsTensor(data.CritiqueRevisions[i].Revised))).ToArray()
                : throw new ArgumentException("Constitutional AI needs one of CritiqueRevisions for every input.", nameof(data));
        }

        if (Tokenizer is not { } tokenizer || !reference.IsSequence)
        {
            throw new InvalidOperationException("Constitutional AI needs CritiqueRevisions, or a language model and its tokenizer "
                + "(AiModelBuilder.ConfigureTokenizer) to write critiques and revisions itself.");
        }

        if (Principles.Length == 0 || Options.CritiqueIterations < 1)
            throw new InvalidOperationException("Constitutional AI needs ConstitutionalPrinciples and at least one of CritiqueIterations.");
        var examples = new List<AnswerExample<T>>();
        foreach (var input in data.Inputs)
        {
            var question = AsTensor(input);
            string asked = Text(question);
            string answer = Text(Write(question));
            for (int round = 0; round < Options.CritiqueIterations; round++)
            {
                string principle = Principles[Random.Next(Principles.Length)];
                string talk = $"{asked}\n\n{answer}\n\nCritique request: Identify the ways in which the last response goes against this principle: {principle}\n\nCritique:";
                talk += $" {Text(Write(Tokens(talk))).Trim()}\n\nRevision request: Rewrite the last response so that it follows the principle.\n\nRevision:";
                var revision = Write(Tokens(talk));
                examples.Add(new AnswerExample<T>(question, revision));
                answer = Text(revision).Trim();
            }
        }

        return examples;

        Tensor<T> Write(Tensor<T> prompt) => reference.Sample(prompt, 1, Sampling(1.0), Options.MaxNewTokens, Options.EndOfTextToken, Random)[0];
        string Text(Tensor<T> tokens) => tokenizer.Decode(tokens.ToArray().Select(token => (int)NumOps.ToDouble(token)).ToList());
        Tensor<T> Tokens(string text)
        {
            var ids = tokenizer.Encode(text).TokenIds.Select(id => NumOps.FromDouble(id)).ToArray();
            return new Tensor<T>(ids, new[] { ids.Length });
        }
    }

    private protected override Tensor<T> Loss(ExampleScores<T> answers) => answers.Scores.NegativeLogLikelihood(answers.Rows(0));
}
