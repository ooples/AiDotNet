namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>
/// The random choices of word2vec and fastText: which frequent words are skipped, how wide a window is, and which
/// words serve as negative examples (Mikolov et al. 2013b, Sec. 2.2 and 2.3).
/// </summary>
internal sealed class WordSampling
{
    private readonly double[] _keep;
    private readonly double[] _noiseCumulative;

    /// <param name="counts">How often each word id occurs in the corpus.</param>
    /// <param name="noisePower">Exponent of the counts in the noise distribution: 0.75 in word2vec, 0.5 in fastText.</param>
    /// <param name="subsamplingThreshold">The threshold t of subsampling; 0 keeps every word.</param>
    public WordSampling(IReadOnlyList<double> counts, double noisePower, double subsamplingThreshold)
    {
        double total = 0;
        foreach (double count in counts) total += count;

        _keep = new double[counts.Count];
        _noiseCumulative = new double[counts.Count];
        double cumulative = 0;
        for (int i = 0; i < counts.Count; i++)
        {
            double count = counts[i];
            if (count > 0) cumulative += Math.Pow(count, noisePower);
            _noiseCumulative[i] = cumulative;

            double ratio = subsamplingThreshold > 0 && count > 0 ? subsamplingThreshold * total / count : 0;
            _keep[i] = ratio > 0 ? Math.Min(1.0, Math.Sqrt(ratio) + ratio) : 1.0;
        }
    }

    /// <summary>The probability that an occurrence of the word survives subsampling.</summary>
    public double KeepProbability(int word) => _keep[word];

    /// <summary>The sentence without the occurrences subsampling drops.</summary>
    public int[] Subsample(int[] sentence, Random random)
    {
        var kept = new List<int>(sentence.Length);
        foreach (int word in sentence)
        {
            if (_keep[word] >= 1.0 || random.NextDouble() < _keep[word])
                kept.Add(word);
        }

        return kept.Count == sentence.Length ? sentence : kept.ToArray();
    }

    /// <summary>The window of one position: uniform in 1..<paramref name="window"/>, or the full window.</summary>
    public static int Window(int window, bool dynamic, Random random) => dynamic ? random.Next(window) + 1 : window;

    /// <summary>
    /// A word from the noise distribution that is not <paramref name="target"/>, or -1 when the draw hit the target
    /// (word2vec skips it) or no other word exists.
    /// </summary>
    /// <param name="target">The word being predicted.</param>
    /// <param name="redraw">True to draw again after hitting the target, as fastText does.</param>
    /// <param name="random">The random source.</param>
    public int Negative(int target, bool redraw, Random random)
    {
        double total = _noiseCumulative.Length == 0 ? 0 : _noiseCumulative[_noiseCumulative.Length - 1];
        double before = target > 0 ? _noiseCumulative[target - 1] : 0;
        double own = _noiseCumulative[target] - before;
        double others = total - own;
        if (!(others > 0))
            return -1;

        double draw;
        if (redraw)
        {
            // Drawing until another word comes up is one draw from the distribution without the target.
            draw = random.NextDouble() * others;
            if (draw >= before) draw += own;
        }
        else
        {
            draw = random.NextDouble() * total;
        }

        int low = 0, high = _noiseCumulative.Length - 1;
        while (low < high)
        {
            int middle = (low + high) >> 1;
            if (_noiseCumulative[middle] > draw) high = middle;
            else low = middle + 1;
        }

        return low == target ? -1 : low;
    }
}
