using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>
/// Trains the word vector networks with any optimizer and any loss. Without either, they use the official programs' own
/// updates (<see cref="WordVectorTrainer"/>, <see cref="GloVeTrainer"/>).
/// </summary>
internal static class WordVectorGradientTraining
{
    /// <summary>One yes-or-no question: does the word (or inner node) <c>Output</c> belong to the mean of the rows <c>Inputs</c>?</summary>
    public readonly struct Example(int[] inputs, int output, bool label, bool isNode)
    {
        public int[] Inputs { get; } = inputs;
        public int Output { get; } = output;
        public bool Label { get; } = label;
        public bool IsNode { get; } = isNode;
    }

    /// <summary>The constructor's loss, checked as <see cref="NeuralNetworkBase{T}.SetLossFunction"/> checks a configured one.</summary>
    public static ILossFunction<T> RequireTapeLoss<T>(ILossFunction<T> loss)
        => loss is LossFunctionBase<T>
            ? loss
            : throw new ArgumentException(
                $"{loss.GetType().Name} must derive from LossFunctionBase<T> to train a network.", "lossFunction");

    /// <summary>Whether the caller chose an optimizer, in the constructor or the builder.</summary>
    public static bool HasOptimizer<T>(NeuralNetworkBase<T> network) => ((IOwnTrainingSetup<T>)network).DeclaresTrainingOptimizer;

    /// <summary>
    /// Draws one epoch of examples with the windows, subsampling and negative words of <see cref="WordVectorTrainer"/>.
    /// Rows are positions in the corpus's own tables.
    /// </summary>
    public static IEnumerable<Example> Draw(WordVectorSettings settings, IReadOnlyList<double> counts, int[][]? features,
        IReadOnlyList<int[]> sentences, Random random)
    {
        var sampling = new WordSampling(counts, settings.NoisePower, settings.SubsamplingThreshold);
        var tree = settings.HierarchicalSoftmax ? new HuffmanTree(counts) : null;
        int[] Rows(int word) => features is null ? new[] { word } : features[word];

        IEnumerable<Example> Questions(int[] inputs, int target)
        {
            if (tree is not null)
            {
                for (int i = 0; i < tree.Points[target].Length; i++)
                    yield return new Example(inputs, tree.Points[target][i], !tree.Codes[target][i], isNode: true);
            }

            if (settings.NegativeSamples <= 0)
                yield break;
            yield return new Example(inputs, target, true, isNode: false);
            for (int n = 0; n < settings.NegativeSamples; n++)
            {
                int negative = sampling.Negative(target, settings.FastTextConvention, random);
                if (negative >= 0)
                    yield return new Example(inputs, negative, false, isNode: false);
            }
        }

        foreach (int[] whole in sentences)
        {
            int[] sentence = sampling.Subsample(whole, random);
            for (int position = 0; position < sentence.Length; position++)
            {
                int window = WordSampling.Window(settings.Window, settings.DynamicWindow, random);
                int first = Math.Max(0, position - window), last = Math.Min(sentence.Length - 1, position + window);
                var neighbours = Enumerable.Range(first, last - first + 1).Where(c => c != position).Select(c => sentence[c]).ToArray();
                if (neighbours.Length == 0)
                    continue;

                int center = sentence[position];
                if (settings.Objective == WordVectorObjective.ContinuousBagOfWords)
                {
                    foreach (var question in Questions(neighbours.SelectMany(Rows).ToArray(), center)) yield return question;
                    continue;
                }

                foreach (int neighbour in neighbours)
                {
                    var questions = settings.FastTextConvention
                        ? Questions(Rows(center), neighbour)
                        : Questions(Rows(neighbour), center);
                    foreach (var question in questions) yield return question;
                }
            }
        }
    }

    /// <summary>
    /// Groups examples into full batches of one output table each, so a compiled step sees the same shapes every time; what is
    /// left over makes one smaller batch per table.
    /// </summary>
    /// <param name="examples">The examples.</param>
    /// <param name="batchSize">Examples per batch.</param>
    /// <param name="width">The most input rows an example can have.</param>
    /// <param name="inputRows">The table row of each input position.</param>
    /// <param name="outputRows">The table row of each output word; nodes are their own rows.</param>
    public static IEnumerable<Tensor<T>[]> Batches<T>(IEnumerable<Example> examples, int batchSize, int width,
        int[] inputRows, int[] outputRows)
    {
        var words = new List<Example>(batchSize);
        var nodes = new List<Example>(batchSize);
        foreach (var example in examples)
        {
            var waiting = example.IsNode ? nodes : words;
            waiting.Add(example);
            if (waiting.Count < batchSize)
                continue;
            yield return Pack(waiting);
            waiting.Clear();
        }

        if (words.Count > 0) yield return Pack(words);
        if (nodes.Count > 0) yield return Pack(nodes);

        Tensor<T>[] Pack(List<Example> batch)
        {
            int count = batch.Count;
            var rows = new double[count * width];
            var weights = new double[count * width];
            var outputs = new double[count];
            var labels = new double[count];
            for (int i = 0; i < count; i++)
            {
                var example = batch[i];
                for (int k = 0; k < width; k++)
                {
                    bool used = k < example.Inputs.Length;
                    rows[i * width + k] = inputRows[used ? example.Inputs[k] : 0];
                    weights[i * width + k] = used ? 1.0 / example.Inputs.Length : 0.0;
                }

                outputs[i] = example.IsNode ? example.Output : outputRows[example.Output];
                labels[i] = example.Label ? 1.0 : 0.0;
            }

            var data = new List<Tensor<T>>
            {
                Part(rows, count, width), Part(weights, count, width, 1), Part(outputs, count), Part(labels, count, 1),
            };
            // Compiled steps are told apart by the shapes of their data: the extra number keeps node batches from running the
            // step compiled for word batches, which reads another table.
            if (batch[0].IsNode) data.Add(Part(new double[1], 1));
            return data.ToArray();
        }

        static Tensor<T> Part(double[] values, params int[] shape) => new(ConversionsHelper.FromDoubles<T>(values), shape);
    }

    /// <summary>The loss of a batch: the probability of each example, <c>sigmoid(mean input · output)</c>, against its label.</summary>
    public static Tensor<T> Loss<T>(EmbeddingLayer<T> input, EmbeddingLayer<T> output, ILossFunction<T> loss,
        IReadOnlyList<Tensor<T>> data)
    {
        var engine = AiDotNetEngine.Current;
        var vectors = input.Forward(data[0]);
        var hidden = engine.ReduceSum(
            engine.TensorMultiply(vectors, engine.TensorBroadcastTo(data[1], vectors.Shape.ToArray())), new[] { 1 }, false);
        var scores = engine.ReduceSum(engine.TensorMultiply(hidden, output.Forward(data[2])), new[] { 1 }, true);
        return TapeLoss(loss, engine.Sigmoid(scores), data[3]);
    }

    public static Tensor<T> TapeLoss<T>(ILossFunction<T> loss, Tensor<T> predicted, Tensor<T> target)
        => ((LossFunctionBase<T>)RequireTapeLoss(loss)).ComputeTapeLoss(predicted, target);

    /// <summary>Steps the network's optimizer on every batch of every epoch.</summary>
    /// <param name="network">The network; its configured optimizer steps, or Adam when only a loss was chosen.</param>
    /// <param name="epochs">How often <paramref name="batches"/> is drawn.</param>
    /// <param name="batches">Draws the batches of one epoch, given the batch size.</param>
    /// <param name="loss">The loss of a batch.</param>
    /// <param name="onEpoch">Told the number and mean loss of every finished epoch; false stops the training.</param>
    /// <returns>The mean loss per example of the last epoch.</returns>
    public static double Train<T>(NeuralNetworkBase<T> network, int epochs, Func<int, IEnumerable<Tensor<T>[]>> batches,
        Func<IReadOnlyList<Tensor<T>>, Tensor<T>> loss, Func<int, double, bool>? onEpoch)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int batchSize = BatchSize(network.ResolveTrainingOptimizer().GetOptions());
        double mean = 0;
        bool wasTraining = network.IsTrainingMode;
        network.SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                mean = Mean(batches(batchSize),
                    data => numOps.ToDouble(network.TrainDeclaredObjective(new TrainingObjective<T>(data, loss))));
                network.EndTrainingEpoch(numOps.FromDouble(mean));
                if (onEpoch is not null && !onEpoch(epoch, mean))
                    break;
            }
        }
        finally
        {
            network.SetTrainingMode(wasTraining);
        }

        return mean;
    }

    /// <summary>The mean loss per example without changing a weight.</summary>
    public static double Evaluate<T>(IEnumerable<Tensor<T>[]> batches, Func<IReadOnlyList<Tensor<T>>, Tensor<T>> loss)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return Mean(batches, data => numOps.ToDouble(loss(data).Contiguous().Data.Span[0]));
    }

    private static double Mean<T>(IEnumerable<Tensor<T>[]> batches, Func<Tensor<T>[], double> loss)
    {
        double sum = 0;
        long count = 0;
        foreach (var data in batches)
        {
            int size = data[0].Shape[0];
            sum += loss(data) * size;
            count += size;
        }

        return count == 0 ? 0 : sum / count;
    }

    // Only some optimizers' options declare a batch size, so it is read by name, as the builder does.
    private static int BatchSize<T>(OptimizationAlgorithmOptions<T, Tensor<T>, Tensor<T>> options)
        => options.GetType().GetProperty("BatchSize")?.GetValue(options) is int size && size > 0 ? size : 32;
}
