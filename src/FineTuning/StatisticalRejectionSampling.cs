using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.FineTuning;

/// <summary>
/// Statistical Rejection Sampling Optimization (RSO): lets the model write its own answers, keeps those a better model would write,
/// and learns from pairs of them.
/// </summary>
/// <remarks>
/// <para>With <see cref="FineTuningConfiguration{T, TInput, TOutput}.RewardFunction"/>, the starting model writes 8 answers for each one kept
/// (temperature 0.7, top 40). An answer with reward r is kept with probability exp((r − r_max)/β), where β is
/// <see cref="FineTuningOptions{T}.RankingTemperature"/> and r_max the highest reward not yet kept, until there are
/// <see cref="FineTuningOptions{T}.GRPOGroupSize"/>. Neighbours form pairs, which the reward puts in order. Without a reward function the pairs
/// come from RankedOutputs, or from ChosenOutputs and RejectedOutputs. The loss is −log σ(γ·h), with h as in DPO and γ =
/// <see cref="FineTuningOptions{T}.Beta"/> (Liu et al., "Statistical Rejection Sampling Improves Preference Optimization", 2024, equation 8
/// and algorithm 1).</para>
/// <para><b>For Beginners:</b> Preference data usually shows answers of other models. RSO makes pairs from answers this model could
/// give, which it can learn from more directly.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public partial class StatisticalRejectionSampling<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    /// <summary>Initializes the method.</summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public StatisticalRejectionSampling(FineTuningOptions<T> options) : base(options)
    {
        options.MethodType = FineTuningMethodType.RSO;
    }

    /// <inheritdoc/>
    public override string MethodName => "RSO";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.RankingBased;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => true;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference)
    {
        if (RewardFunction is null)
        {
            return Rankings(data).SelectMany(ranked => Enumerable.Range(0, ranked.Answers.Length).SelectMany(i =>
                Enumerable.Range(i + 1, ranked.Answers.Length - i - 1).Select(j => new AnswerExample<T>(ranked.Question, ranked.Answers[i], ranked.Answers[j])))).ToArray();
        }

        var pairs = new List<AnswerExample<T>>();
        foreach (var input in data.Inputs)
        {
            var question = AsTensor(input);
            var written = reference.Sample(question, 8 * Options.GRPOGroupSize, Sampling(0.7, topK: 40), Options.MaxNewTokens, Options.EndOfTextToken, Random);
            var kept = Accept(written.Select(answer => (answer, Reward(input, answer))).ToList(), Options.GRPOGroupSize);
            for (int i = 0; i + 1 < kept.Count; i += 2)
            {
                var (first, second) = (kept[i], kept[i + 1]);
                if (first.Reward > second.Reward) pairs.Add(new AnswerExample<T>(question, first.Answer, second.Answer));
                if (first.Reward < second.Reward) pairs.Add(new AnswerExample<T>(question, second.Answer, first.Answer));
            }
        }

        return pairs.Count > 0 ? pairs : throw new InvalidOperationException(
            "RSO found no two answers with different rewards. The reward function has to tell the model's own answers apart.");
    }

    private protected override Tensor<T> Loss(ExampleScores<T> answers) =>
        FineTuningObjectives<T>.Preference(FineTuningObjectives<T>.Scale(answers.LogRatioDifference(), Beta), Options.LabelSmoothing);

    private List<(Tensor<T> Answer, double Reward)> Accept(List<(Tensor<T> Answer, double Reward)> candidates, int count)
    {
        var accepted = new List<(Tensor<T> Answer, double Reward)>();
        while (accepted.Count < count && candidates.Count > 0)
        {
            // The best candidate left is always accepted, so each pass gets at least one.
            for (int i = 0; i < candidates.Count && accepted.Count < count;)
            {
                double best = candidates.Max(candidate => candidate.Reward);
                if (Random.NextDouble() < Math.Exp((candidates[i].Reward - best) / Options.RankingTemperature))
                {
                    accepted.Add(candidates[i]);
                    candidates.RemoveAt(i);
                }
                else
                {
                    i++;
                }
            }
        }

        return accepted;
    }
}
