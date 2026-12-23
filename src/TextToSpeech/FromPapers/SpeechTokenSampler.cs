namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Draws the next token of a speech language model from a contiguous range of its vocabulary, with a temperature
/// and Holtzman et al.'s nucleus (top-p) cut.</summary>
internal static class SpeechTokenSampler<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The drawn id, one of those in <paramref name="ranges"/>.</summary>
    /// <param name="engine">The engine.</param>
    /// <param name="logits">The logits of the last position, <paramref name="vocabulary"/> values in any shape.</param>
    /// <param name="vocabulary">The vocabulary size.</param>
    /// <param name="ranges">The runs of consecutive ids that may be drawn, as (first id, count).</param>
    /// <param name="temperature">The temperature, above 0.</param>
    /// <param name="topP">The nucleus threshold; 1 keeps every id.</param>
    /// <param name="random">The source of the draw.</param>
    public static int Draw(IEngine engine, Tensor<T> logits, int vocabulary, IReadOnlyList<(int First, int Count)> ranges,
        double temperature, double topP, Random random)
    {
        var flat = engine.Reshape(logits, new[] { vocabulary });
        var parts = ranges.Select(r => engine.TensorSlice(flat, new[] { r.First }, new[] { r.Count })).ToArray();
        var scores = parts.Length == 1 ? parts[0] : engine.TensorConcatenate(parts, 0);
        var probabilities = engine.Softmax(engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1.0 / temperature)), axis: 0);
        var values = probabilities.ToArray();
        var ids = new int[values.Length];
        int at = 0;
        foreach (var (first, count) in ranges)
            for (int i = 0; i < count; i++) ids[at++] = first + i;
        var candidates = new List<(int Token, double Weight)>(values.Length);
        for (int i = 0; i < values.Length; i++) candidates.Add((ids[i], NumOps.ToDouble(values[i])));
        HuggingFaceNucleusSampling.Retain(candidates, topP);
        double total = candidates.Sum(c => c.Weight), target = random.NextDouble() * total, running = 0;
        foreach (var (token, weight) in candidates)
        {
            running += weight;
            if (running > target) return token;
        }
        return candidates[candidates.Count - 1].Token;
    }
}
