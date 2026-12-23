using AiDotNet.NeuralNetworks.Generation;

namespace AiDotNet.TextToSpeech.Latest;

/// <summary>Beam search over IndexTTS's codes as its releases run Hugging Face's <c>generate</c>: the shared
/// <see cref="TextGenerator"/> with a length penalty of 0.</summary>
internal static class IndexTtsBeamSearch
{
    /// <summary>The best code sequence, without the stop token.</summary>
    /// <param name="startToken">The token that opened the codes.</param>
    /// <param name="stopToken">The token that ends them.</param>
    /// <param name="decoding">The search settings.</param>
    /// <param name="random">Draws the candidates when sampling.</param>
    /// <param name="logitsOfLast">The scores of every beam's next code.</param>
    /// <param name="advance">Continues the beams: the beam each one follows, its code, and the codes written so far.</param>
    public static int[] Generate(int startToken, int stopToken, IndexTtsDecoding decoding, Random random,
        Func<double[][]> logitsOfLast, Action<int[], int[], int> advance)
    {
        var settings = new TextDecoding
        {
            MaxNewTokens = decoding.MaxTokens, BeamCount = decoding.Beams, Sample = decoding.Sample, Temperature = decoding.Temperature,
            TopK = decoding.TopK, TopP = decoding.TopP, RepetitionPenalty = decoding.RepetitionPenalty, LengthPenalty = 0,
            StopTokenIds = new[] { stopToken },
        };
        // The repetition penalty also sees generate's placeholder prompt, whose ids are all 1, and the start token.
        var generator = new TextGenerator(new BeamState(logitsOfLast, advance), settings, new[] { 1, startToken }, settings.StopTokenIds,
            _ => string.Empty, random);
        var best = generator.Generate(1, _ => string.Empty)[0];
        return best.EndsWithStopToken ? best.Tokens.Take(best.Tokens.Length - 1).ToArray() : best.Tokens;
    }

    // The callers' caches hold one row per beam from the start and are read once.
    private sealed class BeamState : IDecodingState
    {
        private readonly Func<double[][]> _logits;
        private readonly Action<int[], int[], int> _advance;
        private int _written;

        public BeamState(Func<double[][]> logits, Action<int[], int[], int> advance)
        {
            _logits = logits;
            _advance = advance;
            Logits = logits();
        }

        public IReadOnlyList<double[]> Logits { get; private set; }

        public void Restart()
        {
            if (_written > 0) throw new InvalidOperationException("These beams can only be searched once.");
        }

        public void Advance(IReadOnlyList<int> sources, IReadOnlyList<int> tokens)
        {
            _advance(sources.ToArray(), tokens.ToArray(), ++_written);
            Logits = _logits();
        }
    }
}
