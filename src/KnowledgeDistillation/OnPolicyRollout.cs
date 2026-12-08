using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// On-policy distillation rollouts: every <c>interval</c>-th distillation batch, the student continues each prompt
/// with <c>tokens</c> tokens sampled from its own next-token distribution, and that batch trains on the student's own
/// sequences (the teacher scores them) instead of the dataset's.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Training only on dataset prefixes teaches the student to continue text it never produces itself; at generation time
/// its own mistakes compound (exposure bias). Generalized knowledge distillation (Agarwal et al., 2024) mixes in
/// sequences the student sampled, so the teacher corrects the student on the states the student actually visits.
/// </para>
/// <para>
/// A batch is a token sequence <c>[batch, length]</c> of token ids, and the student maps it to next-token logits
/// <c>[batch, length, vocabulary]</c>. Each sampled token is appended and the oldest one dropped, so a rollout keeps the
/// batch's shape (and any compiled training plan keyed on it). Tokens are drawn with the Gumbel-max trick on the
/// device; the noise for batch <c>b</c> is seeded from <c>(seed, b)</c>, so the same seed draws the same rollouts and
/// a run resumed at batch <c>b</c> draws exactly what the uninterrupted run would have.
/// </para>
/// </remarks>
internal sealed class OnPolicyRollout<T>
{
    private readonly int _interval;
    private readonly int _tokens;
    private readonly int _seed;
    private long _batches;

    /// <summary>Creates the sampler; <paramref name="seed"/> null draws one.</summary>
    internal OnPolicyRollout(int interval, int tokens, int? seed, long startBatch = 0)
    {
        if (interval < 1) throw new ArgumentOutOfRangeException(nameof(interval), interval, "interval must be at least 1.");
        if (tokens < 1) throw new ArgumentOutOfRangeException(nameof(tokens), tokens, "tokens must be at least 1.");
        if (startBatch < 0) throw new ArgumentOutOfRangeException(nameof(startBatch), startBatch, "startBatch cannot be negative.");
        _interval = interval;
        _tokens = tokens;
        _seed = seed ?? RandomHelper.CreateSecureRandom().Next();
        _batches = startBatch;
    }

    /// <summary>The distillation batches counted so far (the next batch's 0-based index).</summary>
    internal long Batches => _batches;

    /// <summary>Counts one distillation batch; <c>true</c> when that batch trains on a rollout.</summary>
    internal bool NextBatchIsRollout() => ++_batches % _interval == 0;

    /// <summary>
    /// Continues every prompt row with sampled tokens and returns the last <c>length</c> tokens of each.
    /// </summary>
    /// <param name="studentLogits">The student's forward: <c>[batch, length]</c> ids to <c>[batch, length, vocabulary]</c> logits.</param>
    /// <param name="prompts">The batch's token ids, <c>[batch, length]</c>.</param>
    internal Tensor<T> RollOut(Func<Tensor<T>, Tensor<T>> studentLogits, Tensor<T> prompts)
    {
        if (studentLogits is null) throw new ArgumentNullException(nameof(studentLogits));
        if (prompts is null) throw new ArgumentNullException(nameof(prompts));
        if (prompts.Rank != 2 || prompts.Shape[1] < 1)
            throw new NotSupportedException(
                "On-policy rollouts need token-sequence batches shaped [batch, length] (token ids); got " +
                $"[{string.Join(", ", prompts.Shape.ToArray())}].");

        var engine = AiDotNetEngine.Current;
        int batch = prompts.Shape[0], length = prompts.Shape[1];
        var random = new Random(unchecked((int)(((uint)_seed * 2654435761u) ^ (uint)(_batches * 40503L))));
        var sequence = prompts;
        for (int t = 0; t < _tokens; t++)
        {
            var logits = studentLogits(sequence);
            if (logits.Rank != 3 || logits.Shape[0] != batch || logits.Shape[1] != length)
                throw new NotSupportedException(
                    $"On-policy rollouts need a student that returns next-token logits [batch, length, vocabulary] = [{batch}, {length}, V]; " +
                    $"it returned [{string.Join(", ", logits.Shape.ToArray())}].");

            int vocabulary = logits.Shape[2];
            var last = engine.Reshape(engine.TensorNarrow(logits, 1, length - 1, 1).Contiguous(), new[] { batch, vocabulary });
            // Gumbel-max: argmax(logits + g), g ~ Gumbel(0, 1), is a sample from softmax(logits).
            var next = engine.TensorArgMax(engine.TensorAdd(last, GumbelNoise(random, batch, vocabulary)), 1);
            var nextTokens = engine.Reshape(next.Cast<T>(), new[] { batch, 1 });
            sequence = length == 1
                ? nextTokens
                : engine.TensorConcatenate(new[] { engine.TensorNarrow(sequence, 1, 1, length - 1).Contiguous(), nextTokens }, 1);
        }

        return sequence;
    }

    private static Tensor<T> GumbelNoise(Random random, int rows, int columns)
    {
        var noise = new double[rows * columns];
        for (int i = 0; i < noise.Length; i++)
        {
            // u in (0, 1): both logs stay finite.
            double u = (random.NextDouble() * (1.0 - 2e-12)) + 1e-12;
            noise[i] = -Math.Log(-Math.Log(u));
        }

        return new Tensor<double>(new[] { rows, columns }, new Vector<double>(noise)).Cast<T>();
    }
}
