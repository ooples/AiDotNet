using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.FineTuning;

/// <summary>
/// A network seen as a distribution over answers: a language model, which scores every token of an answer after its question,
/// or a classifier, whose answer is a class.
/// </summary>
/// <typeparam name="T">The numeric type of the network.</typeparam>
internal sealed class AnswerModel<T>
{
    // Batches are padded to a multiple of this length, so that a compiled step sees few different shapes.
    private const int LengthStep = 64;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly bool _isSequence;
    private readonly bool _headIsProbability;
    private readonly int _maxLength;

    private static IEngine Engine => AiDotNetEngine.Current;

    public NeuralNetworkBase<T> Network { get; }

    /// <summary>Gets whether this is a language model, whose answers are lists of tokens.</summary>
    public bool IsSequence => _isSequence;

    /// <summary>Gets the number of tokens in the vocabulary, or of classes.</summary>
    public int Choices { get; }

    private AnswerModel(NeuralNetworkBase<T> network, bool isSequence, bool headIsProbability, int choices, int maxLength)
    {
        Network = network;
        _isSequence = isSequence;
        _headIsProbability = headIsProbability;
        Choices = choices;
        _maxLength = maxLength;
    }

    /// <summary>Finds out from one question how <paramref name="model"/> answers.</summary>
    /// <exception cref="NotSupportedException">The model gives no probabilities for answers.</exception>
    public static AnswerModel<T> Create(object model, object? question, string method, int maxLength) =>
        TryCreate(model, question, method, maxLength, out string? problem) ?? throw new NotSupportedException(problem);

    /// <summary>Like <see cref="Create"/>, but returns null and the reason when the model gives no probabilities for answers.</summary>
    public static AnswerModel<T>? TryCreate(object model, object? question, string method, int maxLength, out string? problem)
    {
        if (model is not NeuralNetworkBase<T> network || question is not Tensor<T> input)
        {
            problem = $"{method} needs the probability a model gives to an answer, which {model.GetType().Name} doesn't provide. "
                + "Use a neural network with Tensor inputs and outputs: a language model or a classifier.";
            return null;
        }

        input = WithoutBatchAxis(input);
        // Twice the same question: the first axis of the output is then surely the batch.
        var output = Evaluate(network, Stack(new[] { input, input }));
        int rank = output.Shape.Length;
        bool isSequence = rank == 3 && input.Shape.Length == 1 && output.Shape[0] == 2 && output.Shape[1] == input.Length;
        if ((!isSequence && !(rank == 2 && output.Shape[0] == 2)) || output.Shape[rank - 1] < 2)
        {
            problem = $"{method} can't read answers from {network.GetType().Name}: for two questions of shape [{string.Join(", ", input.Shape.ToArray())}] "
                + $"it returns [{string.Join(", ", output.Shape.ToArray())}]. A language model has to return [batch, tokens, vocabulary], "
                + "a classifier [batch, classes], with at least two tokens or classes.";
            return null;
        }

        problem = null;
        int choices = output.Shape[rank - 1];
        return new AnswerModel<T>(network, isSequence, RowsAreProbabilities(output, choices), choices, maxLength);
    }

    /// <summary>The same reading of another copy of the network.</summary>
    public AnswerModel<T> With(NeuralNetworkBase<T> network) => new(network, _isSequence, _headIsProbability, Choices, _maxLength);

    /// <summary>Gets whether <paramref name="answer"/> is an answer this model can score, and not a target of another kind.</summary>
    public bool CanScore(Tensor<T> answer)
    {
        var values = answer.ToArray().Select(NumOps.ToDouble).ToArray();
        bool Whole(double value) => value >= 0 && value < Choices && value == Math.Floor(value);
        return _isSequence ? WithoutBatchAxis(answer).Shape.Length == 1 && values.All(Whole)
            : values.Length == Choices ? values.Count(value => value == 1) == 1 && values.Count(value => value == 0) == Choices - 1
            : values.Length == 1 && Whole(values[0]);
    }

    /// <summary>Puts questions and answers into one batch.</summary>
    public AnswerBatch<T> Prepare(IReadOnlyList<Tensor<T>> questions, IReadOnlyList<Tensor<T>> answers) =>
        _isSequence ? PrepareTokens(questions, answers) : PrepareClasses(questions, answers);

    /// <summary>
    /// Reads one number for each answer token from the output of a value network: its only output, or, for a network with the
    /// policy's shape, the first logit minus the second, which is linear in the last hidden state like a value head.
    /// </summary>
    public Tensor<T> Values(Tensor<T> output, AnswerBatch<T> batch)
    {
        int width = output.Shape[output.Shape.Length - 1];
        var values = width == 1 ? output : LogProbabilities(output, 1.0);
        var flat = Engine.Reshape(values, new[] { values.Length });
        Tensor<T> Column(int column) => Engine.TensorGather(flat, new Tensor<int>(
            batch.Positions.ToArray().Select(position => position / Choices * width + column).ToArray(), new[] { batch.Positions.Length }), 0);
        var picked = width == 1 ? Column(0) : Engine.TensorSubtract(Column(0), Column(1));
        return Engine.TensorMultiply(Engine.Reshape(picked, new[] { batch.Rows, batch.Columns }), batch.Mask);
    }

    /// <summary>Gets the entropy of the model's choice at each answer token.</summary>
    public Tensor<T> Entropy(Tensor<T> output, AnswerBatch<T> batch, double temperature = 1.0)
    {
        var logProbabilities = Engine.Reshape(LogProbabilities(output, temperature), new[] { output.Length / Choices, Choices });
        var entropy = Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorExp(logProbabilities), logProbabilities), new[] { 1 }, keepDims: false));
        var picked = Engine.TensorGather(entropy, new Tensor<int>(batch.Positions.ToArray().Select(position => position / Choices).ToArray(), new[] { batch.Positions.Length }), 0);
        return Engine.TensorMultiply(Engine.Reshape(picked, new[] { batch.Rows, batch.Columns }), batch.Mask);
    }

    /// <summary>Gets the log-probability of each answer token from the network's output, on the gradient tape if there is one.</summary>
    public AnswerScores<T> Score(Tensor<T> output, AnswerBatch<T> batch, double temperature = 1.0)
    {
        var logProbabilities = LogProbabilities(output, temperature);
        var flat = Engine.Reshape(logProbabilities, new[] { logProbabilities.Length });
        var picked = Engine.Reshape(Engine.TensorGather(flat, batch.Positions, 0), new[] { batch.Rows, batch.Columns });
        return new AnswerScores<T>(Engine.TensorMultiply(picked, batch.Mask), batch);
    }

    /// <summary>Scores a batch without a gradient, with dropout off.</summary>
    public AnswerScores<T> Evaluate(AnswerBatch<T> batch, double temperature = 1.0)
    {
        var output = Evaluate(Network, batch.Input);
        using (new NoGradScope<T>())
            return Score(output, batch, temperature);
    }

    /// <summary>Runs the network without a gradient, with dropout off.</summary>
    public Tensor<T> Output(AnswerBatch<T> batch) => Evaluate(Network, batch.Input);

    /// <summary>Draws <paramref name="count"/> answers to one question from the model's distribution.</summary>
    public Tensor<T>[] Sample(Tensor<T> question, int count, SamplingOptions sampling, int maxNewTokens, int? endToken, Random random)
    {
        if (!_isSequence)
        {
            var row = Engine.Reshape(LogProbabilities(Evaluate(Network, Stack(new[] { question })), 1.0), new[] { Choices }).ToVector();
            return Enumerable.Range(0, count).Select(_ => OneHot(TokenSampler<T>.Sample(row, sampling, random))).ToArray();
        }

        var prompt = TokensOf(question, "question");
        int keep = Math.Min(prompt.Length, Math.Max(1, _maxLength - maxNewTokens));
        prompt = prompt.Skip(prompt.Length - keep).ToArray();
        int limit = Math.Min(maxNewTokens, Math.Max(1, _maxLength - keep));
        var written = Enumerable.Range(0, count).Select(_ => new List<int>(limit)).ToArray();
        for (int step = 0; step < limit; step++)
        {
            var open = Enumerable.Range(0, count).Where(i => written[i].Count == step && (step == 0 || written[i][step - 1] != endToken)).ToArray();
            if (open.Length == 0) break;
            int length = PaddedLength(keep + step);
            var tokens = new T[open.Length * length];
            for (int row = 0; row < open.Length; row++)
            {
                int column = 0;
                foreach (int token in prompt.Concat(written[open[row]])) tokens[row * length + column++] = NumOps.FromDouble(token);
            }

            var output = Evaluate(Network, new Tensor<T>(tokens, new[] { open.Length, length }));
            var last = Engine.Reshape(Engine.TensorSlice(output, new[] { 0, keep + step - 1, 0 }, new[] { open.Length, 1, Choices }), new[] { open.Length, Choices });
            var next = LogProbabilities(last, 1.0);
            for (int row = 0; row < open.Length; row++)
            {
                var one = Engine.Reshape(Engine.TensorSlice(next, new[] { row, 0 }, new[] { 1, Choices }), new[] { Choices }).ToVector();
                written[open[row]].Add(TokenSampler<T>.Sample(one, sampling, random));
            }
        }

        return written.Select(tokens => new Tensor<T>(tokens.Select(token => NumOps.FromDouble(token)).ToArray(), new[] { tokens.Count })).ToArray();
    }

    /// <summary>Stacks samples of one shape along a new first axis. A sample may also be a batch of one row, as for Predict.</summary>
    internal static Tensor<T> Stack(IReadOnlyList<Tensor<T>> samples)
    {
        samples = samples.Select(WithoutBatchAxis).ToArray();
        var first = samples[0].Shape.ToArray();
        if (samples.Any(sample => !sample.Shape.ToArray().SequenceEqual(first)))
            throw new ArgumentException("All questions of a batch need the same shape.", nameof(samples));
        return new Tensor<T>(samples.SelectMany(sample => sample.ToArray()).ToArray(), new[] { samples.Count }.Concat(first).ToArray());
    }

    private static Tensor<T> WithoutBatchAxis(Tensor<T> sample) => sample.Shape.Length == 2 && sample.Shape[0] == 1
        ? new Tensor<T>(sample.ToArray(), new[] { sample.Length })
        : sample;

    private Tensor<T> LogProbabilities(Tensor<T> output, double temperature)
    {
        // Logits, or log-probabilities, which differ from logits by a constant per row that the softmax removes again.
        var logits = _headIsProbability ? Engine.TensorLog(Engine.TensorMax(output, NumOps.FromDouble(1e-30))) : output;
        if (temperature != 1.0) logits = Engine.TensorMultiplyScalar(logits, NumOps.FromDouble(1.0 / temperature));
        return Engine.TensorLogSoftmax(logits, -1);
    }

    private static Tensor<T> Evaluate(NeuralNetworkBase<T> network, Tensor<T> input)
    {
        bool wasTraining = network.IsTrainingMode;
        network.SetTrainingMode(false);
        try
        {
            using (new NoGradScope<T>())
                return network.ForwardForTraining(input);   // the output the training step sees: Predict may add a softmax
        }
        finally
        {
            network.SetTrainingMode(wasTraining);
        }
    }

    private static bool RowsAreProbabilities(Tensor<T> output, int choices)
    {
        var values = output.ToArray();
        for (int start = 0; start < values.Length; start += choices)
        {
            double sum = 0;
            for (int i = start; i < start + choices; i++)
            {
                double value = NumOps.ToDouble(values[i]);
                if (value < 0) return false;
                sum += value;
            }

            if (Math.Abs(sum - 1) > 1e-3) return false;
        }

        return true;
    }

    private AnswerBatch<T> PrepareClasses(IReadOnlyList<Tensor<T>> questions, IReadOnlyList<Tensor<T>> answers)
    {
        var positions = new int[answers.Count];
        for (int row = 0; row < answers.Count; row++)
            positions[row] = row * Choices + ClassOf(answers[row]);
        return new AnswerBatch<T>(Stack(questions), positions, Enumerable.Repeat(1, answers.Count).ToArray(), 1);
    }

    private int ClassOf(Tensor<T> answer)
    {
        var values = answer.ToArray().Select(NumOps.ToDouble).ToArray();
        if (values.Length == 1) return Token(values[0], "answer");
        int chosen = Array.IndexOf(values, values.Max());
        if (values.Length != Choices || values.Where((value, i) => value != (i == chosen ? 1.0 : 0.0)).Any())
            throw new ArgumentException($"An answer for a classifier is the number of a class, or a one-hot tensor of {Choices} values.", nameof(answer));
        return chosen;
    }

    private Tensor<T> OneHot(int chosen)
    {
        var answer = new Tensor<T>(new[] { Choices });
        answer[chosen] = NumOps.One;
        return answer;
    }

    private AnswerBatch<T> PrepareTokens(IReadOnlyList<Tensor<T>> questions, IReadOnlyList<Tensor<T>> answers)
    {
        int rows = answers.Count;
        var tokens = new int[rows][];
        var starts = new int[rows];
        var lengths = new int[rows];
        for (int row = 0; row < rows; row++)
        {
            var question = TokensOf(questions[row], "question");
            var answer = TokensOf(answers[row], "answer");
            // Too long together: the start of the question goes first, then the end of the answer.
            int asked = Math.Min(question.Length, Math.Max(1, _maxLength - answer.Length));
            int answered = Math.Min(answer.Length, _maxLength - asked);
            if (answered < 1) throw new ArgumentException($"MaxSequenceLength {_maxLength} leaves no room for an answer.", nameof(answers));
            tokens[row] = question.Skip(question.Length - asked).Concat(answer.Take(answered)).ToArray();
            (starts[row], lengths[row]) = (asked - 1, answered);
        }

        // The last token predicts nothing that counts, so it isn't fed.
        int length = PaddedLength(tokens.Max(row => row.Length) - 1), columns = PaddedLength(lengths.Max());
        var input = new T[rows * length];
        var positions = new int[rows * columns];
        for (int row = 0; row < rows; row++)
        {
            for (int i = 0; i < tokens[row].Length - 1; i++) input[row * length + i] = NumOps.FromDouble(tokens[row][i]);
            for (int k = 0; k < lengths[row]; k++)
                positions[row * columns + k] = (row * length + starts[row] + k) * Choices + tokens[row][starts[row] + 1 + k];
        }

        return new AnswerBatch<T>(new Tensor<T>(input, new[] { rows, length }), positions, lengths, columns);
    }

    private int PaddedLength(int length) => Math.Max(length, Math.Min(_maxLength, (length + LengthStep - 1) / LengthStep * LengthStep));

    private int[] TokensOf(Tensor<T> text, string what)
    {
        text = WithoutBatchAxis(text);
        if (text.Shape.Length != 1 || text.Length == 0)
            throw new ArgumentException($"Each {what} for a language model is a list of token ids: a tensor with one axis and at least one token.", nameof(text));
        return text.ToArray().Select(value => Token(NumOps.ToDouble(value), what)).ToArray();
    }

    private int Token(double value, string what) => value >= 0 && value < Choices && value == Math.Floor(value)
        ? (int)value
        : throw new ArgumentException($"The {what} holds {value}, which is not a whole number from 0 to {Choices - 1}.");
}

/// <summary>Questions and answers as one input, with the place of each answer token's log-probability in the output.</summary>
internal sealed class AnswerBatch<T>
{
    public AnswerBatch(Tensor<T> input, int[] positions, int[] lengths, int columns)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        (Input, Lengths, Columns) = (input, lengths, columns);
        Positions = new Tensor<int>(positions, new[] { positions.Length });
        var mask = new T[positions.Length];
        for (int row = 0; row < lengths.Length; row++)
            for (int k = 0; k < lengths[row]; k++) mask[row * columns + k] = numOps.One;
        Mask = new Tensor<T>(mask, new[] { lengths.Length, columns });
    }

    public Tensor<T> Input { get; }

    public Tensor<int> Positions { get; }

    /// <summary>Gets a tensor [answers, tokens] with one for each token of an answer and zero for padding.</summary>
    public Tensor<T> Mask { get; }

    public int[] Lengths { get; }

    public int Columns { get; }

    public int Rows => Lengths.Length;
}

/// <summary>The log-probabilities of a batch of answers.</summary>
internal sealed class AnswerScores<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    public AnswerScores(Tensor<T> tokens, AnswerBatch<T> batch)
    {
        (Tokens, Batch) = (tokens, batch);
        Sum = Engine.ReduceSum(tokens, new[] { 1 }, keepDims: false);
    }

    /// <summary>Gets the log-probability of each token, [answers, tokens], zero for padding.</summary>
    public Tensor<T> Tokens { get; }

    public AnswerBatch<T> Batch { get; }

    /// <summary>Gets log p(answer | question) for each answer.</summary>
    public Tensor<T> Sum { get; }

    /// <summary>Gets log p(answer | question) divided by the answer's length, for each answer.</summary>
    public Tensor<T> Mean => PerToken(Sum);

    /// <summary>Divides one value per answer by the answer's length.</summary>
    public Tensor<T> PerToken(Tensor<T> values) => Engine.TensorMultiply(values, FineTuningObjectives<T>.Values(Batch.Lengths.Select(length => 1.0 / length).ToArray()));

    /// <summary>Gets the mean negative log-likelihood over all tokens of the given answers.</summary>
    public Tensor<T> NegativeLogLikelihood(int[] rows)
    {
        // A tensor and not a scalar factor: it changes from batch to batch, and a compiled step reads only tensors again.
        double share = -1.0 / rows.Sum(row => Batch.Lengths[row]);
        return FineTuningObjectives<T>.Total(Engine.TensorMultiply(
            FineTuningObjectives<T>.Pick(Sum, rows), FineTuningObjectives<T>.Values(Enumerable.Repeat(share, rows.Length).ToArray())));
    }
}
