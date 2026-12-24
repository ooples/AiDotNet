using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Training;

namespace AiDotNet.FineTuning;

/// <summary>A question and its answers, best first where a method ranks them.</summary>
internal sealed class AnswerExample<T>
{
    public AnswerExample(Tensor<T> question, params Tensor<T>[] answers) => (Question, Answers) = (question, answers);

    public Tensor<T> Question { get; }

    public Tensor<T>[] Answers { get; }

    /// <summary>Gets or sets whether the first answer is a good one, for methods that learn from single answers.</summary>
    public bool Desirable { get; set; } = true;

    /// <summary>Gets or sets log p of each answer under the reference model.</summary>
    public double[]? Reference { get; set; }
}

/// <summary>The scored answers of several examples: what a method's loss is computed from.</summary>
internal sealed class ExampleScores<T>
{
    private readonly int[][] _rows;

    public ExampleScores(AnswerScores<T> scores, IReadOnlyList<AnswerExample<T>> examples)
    {
        (Scores, Examples, _rows) = (scores, examples, new int[examples.Count][]);
        int next = 0;
        for (int i = 0; i < examples.Count; i++)
        {
            _rows[i] = Enumerable.Range(next, examples[i].Answers.Length).ToArray();
            next += _rows[i].Length;
        }
    }

    public AnswerScores<T> Scores { get; }

    public IReadOnlyList<AnswerExample<T>> Examples { get; }

    /// <summary>Gets the places of one example's answers.</summary>
    public int[] RowsOf(int example) => _rows[example];

    /// <summary>Gets the places of the answers with this number, one for each example.</summary>
    public int[] Rows(int answer) => _rows.Select(rows => rows[answer]).ToArray();

    /// <summary>Gets log p of the answers with this number.</summary>
    public Tensor<T> Sum(int answer) => FineTuningObjectives<T>.Pick(Scores.Sum, Rows(answer));

    /// <summary>Gets log p per token of the answers with this number.</summary>
    public Tensor<T> Mean(int answer) => FineTuningObjectives<T>.Pick(Scores.Mean, Rows(answer));

    /// <summary>Gets log p minus the reference model's log p of the answers with this number, per token if asked.</summary>
    public Tensor<T> LogRatio(int answer, bool perToken = false)
    {
        var rows = Rows(answer);
        var reference = Examples.Select((example, i) => (example.Reference ?? throw new InvalidOperationException("The reference model has not scored the answers."))[answer]
            / (perToken ? Scores.Batch.Lengths[rows[i]] : 1)).ToArray();
        return AiDotNetEngine.Current.TensorSubtract(perToken ? Mean(answer) : Sum(answer), FineTuningObjectives<T>.Values(reference));
    }

    /// <summary>Gets the log-ratio of the first answer minus that of the second.</summary>
    public Tensor<T> LogRatioDifference(bool perToken = false) => AiDotNetEngine.Current.TensorSubtract(LogRatio(0, perToken), LogRatio(1, perToken));

    /// <summary>Averages a loss over the examples, each computed from the places of its answers.</summary>
    public Tensor<T> Average(Func<int[], Tensor<T>> loss) => FineTuningObjectives<T>.Scale(
        _rows.Select(loss).Aggregate(FineTuningObjectives<T>.Add), 1.0 / _rows.Length);
}

/// <summary>Updates a network from answers with AdamW under the fine-tuning options.</summary>
internal sealed class AnswerTrainer<T>
{
    private readonly AdamWOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly bool _dropout;

    /// <param name="updates">How many updates the run makes: the rate rises over the first <see cref="FineTuningOptions{T}.WarmupRatio"/>
    /// of them and then falls linearly to zero, as in Hugging Face's trainer, but the first update already has a rate above zero.</param>
    /// <param name="dropout">Whether the network's dropout layers are active.</param>
    public AnswerTrainer(NeuralNetworkBase<T> network, FineTuningOptions<T> options, double learningRate, int updates, bool dropout)
    {
        int warmup = (int)Math.Ceiling(updates * options.WarmupRatio);
        _optimizer = new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(network, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            WeightDecay = options.WeightDecay,
            EnableGradientClipping = options.MaxGradientNorm > 0,
            MaxGradientNorm = options.MaxGradientNorm > 0 ? options.MaxGradientNorm : 1.0,
            LearningRateScheduler = new LinearWarmupScheduler(learningRate, warmup, updates, learningRate / Math.Max(1, warmup)),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });
        (Network, _dropout) = (network, dropout);
    }

    public NeuralNetworkBase<T> Network { get; }

    public object Optimizer => _optimizer;

    /// <summary>One update from one or more batches, whose losses are averaged.</summary>
    public double Update(IReadOnlyList<(Tensor<T> Input, Func<Tensor<T>, Tensor<T>> Loss)> batches)
    {
        var shares = batches.Count == 1 ? batches : batches.Select(batch =>
            (batch.Input, (Func<Tensor<T>, Tensor<T>>)(output => FineTuningObjectives<T>.Scale(batch.Loss(output), 1.0 / batches.Count)))).ToArray();
        using var off = _dropout ? null : DropoutSwitch.Off();
        return MathHelper.GetNumericOperations<T>().ToDouble(Network.TrainWithCustomLosses(shares, _optimizer));
    }
}
