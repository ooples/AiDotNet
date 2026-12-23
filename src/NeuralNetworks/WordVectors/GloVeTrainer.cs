namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>The settings of <see cref="GloVeTrainer"/>.</summary>
internal sealed record GloVeSettings
{
    public int Dimension { get; init; } = 100;
    public int Window { get; init; } = 10;
    public bool Symmetric { get; init; } = true;
    public int Epochs { get; init; } = 25;
    public double LearningRate { get; init; } = 0.05;
    public double XMax { get; init; } = 100;
    public double Alpha { get; init; } = 0.75;
    public double GradientClip { get; init; } = 100;
    public int Seed { get; init; }
}

/// <summary>
/// Trains GloVe vectors (Pennington et al. 2014) one co-occurrence at a time with AdaGrad, in the order of steps of the
/// official C program: the step uses the squared gradients gathered before it, and the bias step has no learning rate.
/// </summary>
internal sealed class GloVeTrainer
{
    private readonly GloVeSettings _settings;
    private readonly int _words;
    private readonly int _stride;
    private readonly double[] _squares;

    /// <summary>
    /// The weights: a row per word, then a row per context word, each holding the vector followed by its bias.
    /// </summary>
    public double[] Weights { get; }

    public GloVeTrainer(GloVeSettings settings, int words, double[]? weights = null)
    {
        _settings = settings;
        _words = words;
        _stride = settings.Dimension + 1;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(settings.Seed);
        Weights = weights ?? new double[checked(2 * words * _stride)];
        if (weights is null)
            WordVectorTrainer.FillUniform(Weights, settings.Dimension, 0.5, random);
        _squares = new double[Weights.Length];
        for (int i = 0; i < _squares.Length; i++) _squares[i] = 1.0;
    }

    /// <summary>
    /// The co-occurrence counts, each pair weighted by the inverse of its distance (Sec. 4.2). A key is
    /// <c>word * words + context</c>.
    /// </summary>
    public static SortedDictionary<long, double> Count(IEnumerable<int[]> sentences, int words, int window, bool symmetric)
    {
        var counts = new SortedDictionary<long, double>();
        foreach (var sentence in sentences)
        {
            for (int j = 0; j < sentence.Length; j++)
            {
                for (int distance = 1; distance <= window && distance <= j; distance++)
                {
                    Add((long)sentence[j] * words + sentence[j - distance], 1.0 / distance);
                    if (symmetric)
                        Add((long)sentence[j - distance] * words + sentence[j], 1.0 / distance);
                }
            }
        }

        return counts;

        void Add(long key, double value)
        {
            counts.TryGetValue(key, out double count);
            counts[key] = count + value;
        }
    }

    /// <summary>The weighting function f of Eq. 9.</summary>
    public static double Weight(double count, double xMax, double alpha) => count < xMax ? Math.Pow(count / xMax, alpha) : 1.0;

    /// <summary>Runs all passes over the counts, each in a new random order.</summary>
    /// <param name="counts">The co-occurrence counts.</param>
    /// <param name="onEpoch">Told the number and mean loss of every finished epoch; false stops the training.</param>
    /// <returns>The mean loss per count in the last epoch.</returns>
    public double Train(SortedDictionary<long, double> counts, Func<int, double, bool>? onEpoch = null)
    {
        var pairs = counts.ToArray();
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(unchecked(_settings.Seed + 1));
        double mean = 0;
        for (int epoch = 0; epoch < _settings.Epochs && pairs.Length > 0; epoch++)
        {
            for (int i = pairs.Length - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (pairs[i], pairs[j]) = (pairs[j], pairs[i]);
            }

            double loss = 0;
            foreach (var pair in pairs)
                loss += Step((int)(pair.Key / _words), (int)(pair.Key % _words), pair.Value);
            mean = loss / pairs.Length;
            if (onEpoch is not null && !onEpoch(epoch, mean))
                break;
        }

        return mean;
    }

    /// <summary>The mean loss per count (Eq. 8, halved as in the official program) without changing a weight.</summary>
    public double Evaluate(SortedDictionary<long, double> counts)
    {
        double loss = 0;
        foreach (var pair in counts)
        {
            double difference = Difference((int)(pair.Key / _words), (int)(pair.Key % _words), pair.Value);
            loss += 0.5 * Weight(pair.Value, _settings.XMax, _settings.Alpha) * difference * difference;
        }

        return counts.Count == 0 ? 0 : loss / counts.Count;
    }

    private double Difference(int word, int context, double count)
    {
        int dimension = _settings.Dimension;
        var w = Weights.AsSpan(word * _stride, _stride);
        var c = Weights.AsSpan((_words + context) * _stride, _stride);
        double difference = w[dimension] + c[dimension] - Math.Log(count);
        for (int i = 0; i < dimension; i++) difference += w[i] * c[i];
        return difference;
    }

    /// <summary>One AdaGrad step on one co-occurrence. Returns its loss before the step.</summary>
    public double Step(int word, int context, double count)
    {
        int dimension = _settings.Dimension;
        var w = Weights.AsSpan(word * _stride, _stride);
        var c = Weights.AsSpan((_words + context) * _stride, _stride);
        var wSquares = _squares.AsSpan(word * _stride, _stride);
        var cSquares = _squares.AsSpan((_words + context) * _stride, _stride);

        double difference = Difference(word, context, count);
        double weighted = Weight(count, _settings.XMax, _settings.Alpha) * difference;

        double clip = _settings.GradientClip;
        for (int i = 0; i < dimension; i++)
        {
            double wStep = Math.Max(-clip, Math.Min(clip, weighted * c[i])) * _settings.LearningRate;
            double cStep = Math.Max(-clip, Math.Min(clip, weighted * w[i])) * _settings.LearningRate;
            w[i] -= wStep / Math.Sqrt(wSquares[i]);
            c[i] -= cStep / Math.Sqrt(cSquares[i]);
            wSquares[i] += wStep * wStep;
            cSquares[i] += cStep * cStep;
        }

        w[dimension] -= weighted / Math.Sqrt(wSquares[dimension]);
        c[dimension] -= weighted / Math.Sqrt(cSquares[dimension]);
        wSquares[dimension] += weighted * weighted;
        cSquares[dimension] += weighted * weighted;
        return 0.5 * weighted * difference;
    }

    /// <summary>The published vector of a word: the sum of its word and context vectors (Sec. 4.2).</summary>
    public double[] Vector(int word)
    {
        var vector = new double[_settings.Dimension];
        for (int i = 0; i < vector.Length; i++)
            vector[i] = Weights[word * _stride + i] + Weights[(_words + word) * _stride + i];
        return vector;
    }
}
