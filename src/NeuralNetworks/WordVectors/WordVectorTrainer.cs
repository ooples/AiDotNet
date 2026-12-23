using System.Runtime.InteropServices;

namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>What the trainer predicts, and from what.</summary>
internal enum WordVectorObjective
{
    /// <summary>One context word predicts the center word (Mikolov et al. 2013).</summary>
    SkipGram,

    /// <summary>The mean of the context words predicts the center word.</summary>
    ContinuousBagOfWords,

    /// <summary>The document vector alone predicts each word (Le and Mikolov 2014, Sec. 2.3).</summary>
    DocumentBagOfWords,

    /// <summary>The mean of the document vector and the context words predicts the word (Sec. 2.2).</summary>
    DocumentMean,

    /// <summary>The document vector and the context words side by side predict the word (Sec. 2.2).</summary>
    DocumentConcatenation,
}

/// <summary>The settings of <see cref="WordVectorTrainer"/>.</summary>
internal sealed record WordVectorSettings
{
    public WordVectorObjective Objective { get; init; }
    public int Dimension { get; init; } = 100;
    public int Window { get; init; } = 5;
    public bool DynamicWindow { get; init; } = true;
    public int NegativeSamples { get; init; } = 5;
    public bool HierarchicalSoftmax { get; init; }
    public double SubsamplingThreshold { get; init; } = 1e-3;
    public double NoisePower { get; init; } = 0.75;
    /// <summary>True for fastText's reading of a skip-gram pair and its redraw of a negative example that hits the target.</summary>
    public bool FastTextConvention { get; init; }
    public int Epochs { get; init; } = 5;
    public double LearningRate { get; init; } = 0.025;

    /// <summary>Half the width of the uniform start of the input vectors, times the dimension: 0.5 in word2vec, 1 in fastText.</summary>
    public double InitialRange { get; init; } = 0.5;

    public int Seed { get; init; }

    /// <summary>True to measure the loss while training, which costs a logarithm per prediction.</summary>
    public bool TrackLoss { get; init; }
}

/// <summary>
/// Trains word and document vectors one prediction at a time with stochastic gradient descent, as the official
/// word2vec and fastText programs do. Word2Vec, fastText and Doc2Vec share it.
/// </summary>
/// <remarks>
/// The logistic function is evaluated exactly, where the official programs read it from a table. The learning rate
/// falls linearly with the share of words processed and is updated before every sentence.
/// </remarks>
internal sealed class WordVectorTrainer
{
    private readonly WordVectorSettings _settings;
    private readonly int[][] _features;
    private readonly WordSampling _sampling;
    private readonly HuffmanTree? _tree;
    private readonly int _hiddenSize;

    /// <summary>Input vectors, one row of the dimension per feature: the words first, then any subwords.</summary>
    public double[] Input { get; }

    /// <summary>Output vectors of negative sampling, one row per word.</summary>
    public double[] Output { get; }

    /// <summary>Output vectors of the inner nodes of hierarchical softmax.</summary>
    public double[] NodeOutput { get; }

    /// <param name="settings">The training settings.</param>
    /// <param name="counts">How often each word occurs.</param>
    /// <param name="features">For each word the input rows whose mean is its vector, or null for one row per word.</param>
    /// <param name="input">The starting input vectors.</param>
    /// <param name="output">Trained output vectors to go on with, or null to start at zero.</param>
    /// <param name="nodeOutput">Trained inner-node vectors to go on with, or null to start at zero.</param>
    public WordVectorTrainer(WordVectorSettings settings, IReadOnlyList<double> counts, int[][]? features, double[] input,
        double[]? output = null, double[]? nodeOutput = null)
    {
        _settings = settings;
        _features = features ?? Enumerable.Range(0, counts.Count).Select(word => new[] { word }).ToArray();
        _sampling = new WordSampling(counts, settings.NoisePower, settings.SubsamplingThreshold);
        _tree = settings.HierarchicalSoftmax ? new HuffmanTree(counts) : null;
        _hiddenSize = settings.Objective == WordVectorObjective.DocumentConcatenation
            ? checked(settings.Dimension * (2 * settings.Window + 1))
            : settings.Dimension;
        Input = input;
        Output = output ?? new double[checked((settings.NegativeSamples > 0 ? counts.Count : 0) * _hiddenSize)];
        NodeOutput = nodeOutput ?? new double[checked((_tree is null ? 0 : Math.Max(0, counts.Count - 1)) * _hiddenSize)];
    }

    /// <summary>The uniform start of <paramref name="rows"/> input vectors.</summary>
    public static double[] UniformRows(int rows, int dimension, double range, Random random)
    {
        var values = new double[checked(rows * dimension)];
        FillUniform(values, dimension, range, random);
        return values;
    }

    /// <summary>Fills one or more vectors with their uniform start.</summary>
    public static void FillUniform(Span<double> values, int dimension, double range, Random random)
    {
        for (int i = 0; i < values.Length; i++)
            values[i] = (2.0 * random.NextDouble() - 1.0) * range / dimension;
    }

    /// <summary>
    /// Trains on the sentences. For a document objective, sentence <c>i</c> belongs to row <c>i</c> of
    /// <paramref name="documents"/>.
    /// </summary>
    /// <param name="sentences">Word ids.</param>
    /// <param name="documents">Document vectors, trained in place; null for word objectives.</param>
    /// <param name="freezeWords">True to train only the document vectors, which is how a new document is inferred
    /// (Le and Mikolov 2014, Sec. 2.2).</param>
    /// <param name="onEpoch">Told the number and mean loss of every finished epoch; false stops the training.</param>
    /// <returns>The mean loss per predicted word in the last epoch, or 0 when it isn't tracked.</returns>
    public double Train(IReadOnlyList<int[]> sentences, double[]? documents = null, bool freezeWords = false,
        Func<int, double, bool>? onEpoch = null)
    {
        long total = 0;
        foreach (var sentence in sentences) total += sentence.Length;
        total *= _settings.Epochs;
        if (total == 0)
            return 0;

        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_settings.Seed);
        var step = new Step(this, freezeWords);
        long processed = 0;
        double loss = 0;
        for (int epoch = 0; epoch < _settings.Epochs; epoch++)
        {
            step.ResetLoss();
            for (int s = 0; s < sentences.Count; s++)
            {
                double rate = _settings.LearningRate * Math.Max(1e-4, 1.0 - (double)processed / (total + 1));
                processed += sentences[s].Length;
                var sentence = _sampling.Subsample(sentences[s], random);
                step.TrainSentence(sentence, documents, s, rate, random);
            }

            loss = step.MeanLoss;
            if (onEpoch is not null && !onEpoch(epoch, loss))
                break;
        }

        return loss;
    }

    /// <summary>
    /// The mean loss per predicted word without changing a vector. The random windows and negative examples are the same
    /// on every call, so two calls compare the vectors and nothing else.
    /// </summary>
    public static double Evaluate(WordVectorSettings settings, IReadOnlyList<double> counts, int[][]? features, double[] input,
        double[] output, double[] nodeOutput, IReadOnlyList<int[]> sentences)
        => new WordVectorTrainer(settings with { LearningRate = 0, Epochs = 1, Seed = 0, SubsamplingThreshold = 0, TrackLoss = true },
            counts, features, input, output, nodeOutput).Train(sentences);

    /// <summary><c>-log sigmoid(x)</c> without overflow.</summary>
    private static double LogLoss(double x) => Math.Max(-x, 0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));

    private static double Logistic(double x) => 1.0 / (1.0 + Math.Exp(-x));

    private static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        var sum = System.Numerics.Vector<double>.Zero;
        var va = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(a);
        var vb = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(b);
        for (int i = 0; i < va.Length; i++) sum += va[i] * vb[i];
        double result = System.Numerics.Vector.Dot(sum, System.Numerics.Vector<double>.One);
        for (int i = va.Length * System.Numerics.Vector<double>.Count; i < a.Length; i++) result += a[i] * b[i];
        return result;
    }

    /// <summary><c>target += scale * source</c>.</summary>
    private static void AddScaled(Span<double> target, ReadOnlySpan<double> source, double scale)
    {
        var factor = new System.Numerics.Vector<double>(scale);
        var vt = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(target);
        var vs = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(source);
        for (int i = 0; i < vt.Length; i++) vt[i] += factor * vs[i];
        for (int i = vt.Length * System.Numerics.Vector<double>.Count; i < target.Length; i++) target[i] += scale * source[i];
    }

    /// <summary>The buffers and updates of one training thread.</summary>
    private sealed class Step
    {
        private readonly WordVectorTrainer _owner;
        private readonly WordVectorSettings _settings;
        private readonly bool _freezeWords;
        private readonly double[] _hidden;
        private readonly double[] _error;
        private readonly int _dimension;
        private double _loss;
        private long _predictions;

        public double MeanLoss => _predictions == 0 ? 0 : _loss / _predictions;

        public void ResetLoss()
        {
            _loss = 0;
            _predictions = 0;
        }

        public Step(WordVectorTrainer owner, bool freezeWords)
        {
            _owner = owner;
            _settings = owner._settings;
            _freezeWords = freezeWords;
            _dimension = _settings.Dimension;
            _hidden = new double[owner._hiddenSize];
            _error = new double[owner._hiddenSize];
        }

        public void TrainSentence(int[] sentence, double[]? documents, int document, double rate, Random random)
        {
            for (int position = 0; position < sentence.Length; position++)
            {
                if (_settings.Objective == WordVectorObjective.DocumentBagOfWords)
                {
                    var vector = Document(documents, document);
                    vector.CopyTo(_hidden);
                    Predict(sentence[position], rate, random);
                    AddScaled(vector, _error, 1.0);
                    continue;
                }

                int window = _settings.Objective == WordVectorObjective.DocumentConcatenation
                    ? _settings.Window
                    : WordSampling.Window(_settings.Window, _settings.DynamicWindow, random);
                int first = Math.Max(0, position - window), last = Math.Min(sentence.Length - 1, position + window);
                switch (_settings.Objective)
                {
                    case WordVectorObjective.SkipGram:
                        TrainSkipGram(sentence, position, first, last, rate, random);
                        break;
                    case WordVectorObjective.DocumentConcatenation:
                        TrainConcatenation(sentence, position, documents, document, rate, random);
                        break;
                    default:
                        TrainMean(sentence, position, first, last, documents, document, rate, random);
                        break;
                }
            }
        }

        private void TrainSkipGram(int[] sentence, int position, int first, int last, double rate, Random random)
        {
            // word2vec.c reads the pair as "context predicts center", fastText as "center's subwords predict context".
            bool fastText = _settings.FastTextConvention;
            for (int c = first; c <= last; c++)
            {
                if (c == position) continue;
                int source = fastText ? sentence[position] : sentence[c];
                int target = fastText ? sentence[c] : sentence[position];
                Array.Clear(_hidden, 0, _hidden.Length);
                int rows = AddWord(source);
                Scale(_hidden, 1.0 / rows);
                Predict(target, rate, random);
                UpdateWord(source);
            }
        }

        private void TrainMean(int[] sentence, int position, int first, int last, double[]? documents, int document,
            double rate, Random random)
        {
            Array.Clear(_hidden, 0, _hidden.Length);
            int rows = 0;
            bool hasDocument = _settings.Objective == WordVectorObjective.DocumentMean;
            if (hasDocument)
            {
                AddScaled(_hidden, Document(documents, document), 1.0);
                rows = 1;
            }

            for (int c = first; c <= last; c++)
            {
                if (c != position) rows += AddWord(sentence[c]);
            }

            if (rows == 0)
                return;

            Scale(_hidden, 1.0 / rows);
            Predict(sentence[position], rate, random);
            if (hasDocument)
                AddScaled(Document(documents, document), _error, 1.0);
            for (int c = first; c <= last; c++)
            {
                if (c != position) UpdateWord(sentence[c]);
            }
        }

        private void TrainConcatenation(int[] sentence, int position, double[]? documents, int document, double rate,
            Random random)
        {
            // Slot 0 holds the document, the others the neighbours by distance. A position outside the document reads
            // the padding vector, the last input row.
            int padding = _owner.Input.Length / _dimension - 1;
            Document(documents, document).CopyTo(_hidden);
            for (int slot = 1; slot <= 2 * _settings.Window; slot++)
                Row(Neighbour(sentence, position, slot, padding)).CopyTo(_hidden.AsSpan(slot * _dimension, _dimension));

            Predict(sentence[position], rate, random);
            AddScaled(Document(documents, document), _error.AsSpan(0, _dimension), 1.0);
            if (_freezeWords)
                return;
            for (int slot = 1; slot <= 2 * _settings.Window; slot++)
                AddScaled(Row(Neighbour(sentence, position, slot, padding)), _error.AsSpan(slot * _dimension, _dimension), 1.0);
        }

        private int Neighbour(int[] sentence, int position, int slot, int padding)
        {
            int offset = slot <= _settings.Window ? slot - _settings.Window - 1 : slot - _settings.Window;
            int index = position + offset;
            return index >= 0 && index < sentence.Length ? sentence[index] : padding;
        }

        /// <summary>Moves the output vectors and leaves the step for the hidden vector in <see cref="_error"/>.</summary>
        private void Predict(int target, double rate, Random random)
        {
            Array.Clear(_error, 0, _error.Length);
            _predictions++;
            if (_owner._tree is { } tree)
            {
                var points = tree.Points[target];
                var codes = tree.Codes[target];
                for (int i = 0; i < points.Length; i++)
                    Classify(_owner.NodeOutput, points[i], codes[i] ? 0.0 : 1.0, rate);
            }

            if (_settings.NegativeSamples > 0)
            {
                Classify(_owner.Output, target, 1.0, rate);
                for (int n = 0; n < _settings.NegativeSamples; n++)
                {
                    int negative = _owner._sampling.Negative(target, _settings.FastTextConvention, random);
                    if (negative >= 0) Classify(_owner.Output, negative, 0.0, rate);
                }
            }
        }

        private void Classify(double[] table, int row, double label, double rate)
        {
            var output = table.AsSpan(row * _hidden.Length, _hidden.Length);
            double score = Dot(_hidden, output);
            if (_settings.TrackLoss) _loss += LogLoss(label > 0 ? score : -score);
            double gradient = (label - Logistic(score)) * rate;
            AddScaled(_error, output, gradient);
            if (!_freezeWords) AddScaled(output, _hidden, gradient);
        }

        private Span<double> Row(int row) => _owner.Input.AsSpan(row * _dimension, _dimension);

        private Span<double> Document(double[]? documents, int document)
            => (documents ?? throw new InvalidOperationException("A document objective needs document vectors."))
                .AsSpan(document * _dimension, _dimension);

        private int AddWord(int word)
        {
            var rows = _owner._features[word];
            foreach (int row in rows) AddScaled(_hidden, Row(row), 1.0);
            return rows.Length;
        }

        private void UpdateWord(int word)
        {
            if (_freezeWords) return;
            foreach (int row in _owner._features[word]) AddScaled(Row(row), _error, 1.0);
        }

        private static void Scale(double[] values, double factor)
        {
            if (factor == 1.0) return;
            for (int i = 0; i < values.Length; i++) values[i] *= factor;
        }
    }
}
