using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.FineTuning;

/// <summary>
/// The losses of the fine-tuning methods as functions of answers' log-probabilities. Each takes tensors with one value per pair
/// or answer, builds on the gradient tape, and returns the mean as one scalar.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class FineTuningObjectives<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>−(1−ε)·log σ(m) − ε·log σ(−m). With m = β·(log-ratio chosen − log-ratio rejected) this is DPO (Rafailov et al.,
    /// 2023, eq. 7); ε is the chance that a label is wrong (cDPO; Mitchell, 2023).</summary>
    public static Tensor<T> Preference(Tensor<T> margin, double smoothing = 0) =>
        Mean(smoothing == 0 ? NegativeLogSigmoid(margin) : Add(Scale(NegativeLogSigmoid(margin), 1 - smoothing), Scale(Engine.Softplus(margin), smoothing)));

    /// <summary>((1−ε)·(−log σ(m)) + ε·log σ(−m)) / (1−2ε): DPO made unbiased under labels flipped with chance ε
    /// (Chowdhury et al., "Provably Robust DPO", 2024, eq. 12).</summary>
    public static Tensor<T> Robust(Tensor<T> margin, double flipped) =>
        Mean(Scale(Add(Scale(NegativeLogSigmoid(margin), 1 - flipped), Scale(Engine.Softplus(margin), -flipped)), 1 / (1 - 2 * flipped)));

    /// <summary>(h − 1/(2τ))² with h the difference of the log-ratios (Azar et al., 2023, eq. 17).</summary>
    public static Tensor<T> Identity(Tensor<T> logRatio, double tau)
    {
        var off = AddConstant(logRatio, -1 / (2 * tau));
        return Mean(Engine.TensorMultiply(off, off));
    }

    /// <summary>−log σ of the log odds ratio of per-token mean log-probabilities (Hong et al., "ORPO", 2024, eq. 4 and 7).</summary>
    public static Tensor<T> OddsRatio(Tensor<T> chosen, Tensor<T> rejected) =>
        Preference(Engine.TensorSubtract(LogOdds(chosen), LogOdds(rejected)));

    /// <summary>Kahneman-Tversky optimization (Ethayarajh et al., 2024, eq. 7): 1 − σ(β·(r − KL)) for a desirable and
    /// 1 − σ(β·(KL − r)) for an undesirable answer with log-ratio r, each times its weight.</summary>
    public static Tensor<T> Prospect(Tensor<T> logRatio, bool[] desirable, Tensor<T> kl, double beta, double desirableWeight, double undesirableWeight)
    {
        var sign = Values(desirable.Select(good => good ? beta : -beta).ToArray());
        var weight = Values(desirable.Select(good => good ? desirableWeight : undesirableWeight).ToArray());
        var gain = Engine.Sigmoid(Engine.TensorMultiply(Engine.TensorSubtract(logRatio, Repeat(kl, desirable.Length)), sign));
        return Mean(Engine.TensorMultiply(weight, AddConstant(Scale(gain, -1), 1)));
    }

    /// <summary>Preference ranking optimization (Song et al., "PRO", 2023, eq. 5): for each place but the last, −log of the
    /// softmax share of that answer among itself and all worse ones. <paramref name="best"/> comes first.</summary>
    public static Tensor<T> Ranking(Tensor<T> scores, int[] best)
    {
        Tensor<T>? total = null;
        for (int place = 0; place < best.Length - 1; place++)
        {
            var rest = Pick(scores, best.Skip(place).ToArray());
            var share = Engine.TensorSubtract(Engine.TensorLogSumExp(Engine.Reshape(rest, new[] { 1, rest.Length }), 1, false), Pick(scores, new[] { best[place] }));
            total = total is null ? share : Add(total, share);
        }

        return total is not null ? Total(total) : throw new ArgumentException("A ranking needs at least two answers.", nameof(best));
    }

    /// <summary>Σ max(0, p(worse) − p(better) + margin) over all pairs of a ranking (Yuan et al., "RRHF", 2023, eq. 2, which has
    /// margin 0). <paramref name="best"/> comes first.</summary>
    public static Tensor<T> PairwiseHinge(Tensor<T> scores, int[] best, double margin)
    {
        var pairs = Enumerable.Range(0, best.Length).SelectMany(i => Enumerable.Range(i + 1, best.Length - i - 1).Select(j => (Better: best[i], Worse: best[j]))).ToArray();
        if (pairs.Length == 0) throw new ArgumentException("A ranking needs at least two answers.", nameof(best));
        var gap = Engine.TensorSubtract(Pick(scores, pairs.Select(pair => pair.Worse).ToArray()), Pick(scores, pairs.Select(pair => pair.Better).ToArray()));
        return Total(Engine.TensorMax(AddConstant(gap, margin), NumOps.Zero));
    }

    /// <summary>
    /// Group relative policy optimization (Shao et al., "DeepSeekMath", 2024, eq. 3): −min(ρ·A, clip(ρ, 1−ε, 1+ε)·A) + β·KL for
    /// each token, averaged over the tokens of an answer and then over answers. ρ is the probability ratio to the policy that
    /// wrote the answers, A the reward normalized within its group, KL the estimate e^d − d − 1 with d = log reference − log policy.
    /// </summary>
    public static Tensor<T> GroupRelative(
        AnswerScores<T> policy, Tensor<T> old, Tensor<T>? reference, double[] advantages, double clip, double klWeight)
    {
        var advantage = Engine.TensorMultiply(PerRow(advantages, policy.Batch.Columns), policy.Batch.Mask);
        var ratio = Engine.TensorExp(Engine.TensorSubtract(policy.Tokens, old));
        var clipped = Engine.TensorClamp(ratio, NumOps.FromDouble(1 - clip), NumOps.FromDouble(1 + clip));
        var loss = Scale(Engine.TensorMin(Engine.TensorMultiply(ratio, advantage), Engine.TensorMultiply(clipped, advantage)), -1);
        if (reference is not null && klWeight != 0)
        {
            var distance = Engine.TensorSubtract(reference, policy.Tokens);
            var kl = Engine.TensorMultiply(AddConstant(Engine.TensorSubtract(Engine.TensorExp(distance), distance), -1), policy.Batch.Mask);
            loss = Add(loss, Scale(kl, klWeight));
        }

        return Mean(policy.PerToken(Engine.ReduceSum(loss, new[] { 1 }, keepDims: false)));
    }

    /// <summary>PPO's policy loss −min(ρ·A, clip(ρ, 1−ε, 1+ε)·A) (Schulman et al., 2017, eq. 7), averaged over all answer tokens.</summary>
    public static Tensor<T> ClippedPolicy(AnswerScores<T> policy, Tensor<T> old, Tensor<T> advantages, double clip)
    {
        var ratio = Engine.TensorExp(Engine.TensorSubtract(policy.Tokens, old));
        var clipped = Engine.TensorClamp(ratio, NumOps.FromDouble(1 - clip), NumOps.FromDouble(1 + clip));
        return Scale(TokenMean(Engine.TensorMin(Engine.TensorMultiply(ratio, advantages), Engine.TensorMultiply(clipped, advantages)), policy.Batch), -1);
    }

    /// <summary>Half the squared error of the value, or of the value kept within ε of the old one if that is larger, averaged over all answer
    /// tokens, as in OpenAI's PPO code.</summary>
    public static Tensor<T> ClippedValue(Tensor<T> values, Tensor<T> old, Tensor<T> returns, AnswerBatch<T> batch, double clip)
    {
        var step = Engine.TensorClamp(Engine.TensorSubtract(values, old), NumOps.FromDouble(-clip), NumOps.FromDouble(clip));
        Tensor<T> Squared(Tensor<T> value)
        {
            var error = Engine.TensorSubtract(value, returns);
            return Engine.TensorMultiply(error, error);
        }

        return Scale(TokenMean(Engine.TensorMin(Scale(Squared(values), -1), Scale(Squared(Add(old, step)), -1)), batch), -0.5);
    }

    /// <summary>Averages one value per token over the tokens of all answers.</summary>
    public static Tensor<T> TokenMean(Tensor<T> tokens, AnswerBatch<T> batch) => Total(Engine.TensorMultiply(
        RowSum(Engine.TensorMultiply(tokens, batch.Mask)), Values(Enumerable.Repeat(1.0 / batch.Lengths.Sum(), batch.Rows).ToArray())));

    public static Tensor<T> RowSum(Tensor<T> tokens) => Engine.ReduceSum(tokens, new[] { 1 }, keepDims: false);

    /// <summary>Rewards minus the mean of their group, divided by its standard deviation (n − 1) plus 1e-4.</summary>
    public static double[] Advantages(double[] rewards)
    {
        double mean = rewards.Average();
        double deviation = rewards.Length > 1 ? Math.Sqrt(rewards.Sum(reward => (reward - mean) * (reward - mean)) / (rewards.Length - 1)) : 0;
        return rewards.Select(reward => (reward - mean) / (deviation + 1e-4)).ToArray();
    }

    /// <summary>One value as a row of <paramref name="count"/> equal ones.</summary>
    public static Tensor<T> Repeat(Tensor<T> value, int count) => Pick(Engine.Reshape(value, new[] { 1 }), new int[count]);

    public static Tensor<T> Pick(Tensor<T> values, int[] rows) => Engine.TensorGather(values, new Tensor<int>(rows, new[] { rows.Length }), 0);

    public static Tensor<T> Values(double[] values) => new(values.Select(value => NumOps.FromDouble(value)).ToArray(), new[] { values.Length });

    public static Tensor<T> Add(Tensor<T> a, Tensor<T> b) => Engine.TensorAdd(a, b);

    public static Tensor<T> Scale(Tensor<T> values, double factor) => Engine.TensorMultiplyScalar(values, NumOps.FromDouble(factor));

    public static Tensor<T> Mean(Tensor<T> values) => Engine.ReduceMean(values, new[] { 0 }, keepDims: false);

    public static Tensor<T> Total(Tensor<T> values) => Engine.ReduceSum(values, new[] { 0 }, keepDims: false);

    public static Tensor<T> AddConstant(Tensor<T> values, double constant) => Engine.TensorAddScalar(values, NumOps.FromDouble(constant));

    private static Tensor<T> NegativeLogSigmoid(Tensor<T> values) => Engine.Softplus(Scale(values, -1));

    // log p − log(1 − p); an answer of probability one would give infinity.
    private static Tensor<T> LogOdds(Tensor<T> logProbability) => Engine.TensorSubtract(logProbability,
        Engine.TensorLog(Engine.TensorMax(AddConstant(Scale(Engine.TensorExp(logProbability), -1), 1), NumOps.FromDouble(1e-7))));

    private static Tensor<T> PerRow(double[] values, int columns) => new(
        values.SelectMany(value => Enumerable.Repeat(NumOps.FromDouble(value), columns)).ToArray(), new[] { values.Length, columns });
}
