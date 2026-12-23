namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Draws the next token of a speech language model from a contiguous range of its vocabulary, with a temperature
/// and Holtzman et al.'s nucleus (top-p) cut.</summary>
internal static class SpeechTokenSampler<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The drawn id in [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>).</summary>
    /// <param name="engine">The engine.</param>
    /// <param name="logits">The logits of the last position, <paramref name="vocabulary"/> values in any shape.</param>
    /// <param name="vocabulary">The vocabulary size.</param>
    /// <param name="first">The first id that may be drawn.</param>
    /// <param name="count">How many consecutive ids may be drawn.</param>
    /// <param name="temperature">The temperature, above 0.</param>
    /// <param name="topP">The nucleus threshold; 1 keeps every id.</param>
    /// <param name="random">The source of the draw.</param>
    public static int Draw(IEngine engine, Tensor<T> logits, int vocabulary, int first, int count, double temperature, double topP,
        Random random)
    {
        var scores = engine.TensorSlice(engine.Reshape(logits, new[] { vocabulary }), new[] { first }, new[] { count });
        var probabilities = engine.Softmax(engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1.0 / temperature)), axis: 0);
        var values = probabilities.ToArray();
        var candidates = new List<(int Token, double Weight)>(count);
        for (int i = 0; i < values.Length; i++) candidates.Add((i, NumOps.ToDouble(values[i])));
        HuggingFaceNucleusSampling.Retain(candidates, topP);
        double total = candidates.Sum(c => c.Weight), target = random.NextDouble() * total, running = 0;
        foreach (var (token, weight) in candidates)
        {
            running += weight;
            if (running > target) return first + token;
        }
        return first + candidates[candidates.Count - 1].Token;
    }
}
