using AiDotNet.ActivationFunctions;
using AiDotNet.Initialization;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// The parts of SAINT that its network, its classifier, its regressor and the financial variant share, as in the authors'
/// code (github.com/somepago/saint, train.py and models/).
/// </summary>
internal static class SaintArchitecture
{
    // model.py: dim_head is 16 between columns and 64 between rows.
    private const int ColumnHeadDimension = 16;
    private const int RowHeadDimension = 64;

    /// <summary>The embedding and the attention blocks: [rows, columns] to [rows, columns + 1, embedding], [CLS] first.</summary>
    internal static List<LayerBase<T>> Backbone<T>(int columns, SAINTOptions<T> options)
    {
        options.Validate();
        int tokens = columns + 1;
        var layers = new List<LayerBase<T>>
        {
            new SaintTokenizerLayer<T>(columns, options.EmbeddingDimension, options.HiddenDimension,
                options.CategoricalCardinalities, options.EmbeddingInitScale),
        };
        for (int i = 0; i < options.NumLayers; i++)
        {
            layers.Add(Block(false, ColumnHeadDimension));
            if (options.UseIntersampleAttention) layers.Add(Block(true, RowHeadDimension));
        }
        foreach (var layer in layers) layer.MaterializeParameters();
        return layers;

        SaintBlockLayer<T> Block(bool betweenRows, int headDimension)
            => new(tokens, options.EmbeddingDimension, betweenRows, options.NumHeads, headDimension,
                options.FeedForwardMultiplier, options.DropoutRate, options.UseLayerNorm, options.UsePreNorm);
    }

    /// <summary>
    /// The prediction head on the [CLS] token (<c>mlpfory</c>: one hidden layer of 1000 units), with its weights already
    /// drawn. The last layer is the output.
    /// </summary>
    internal static List<DenseLayer<T>> Head<T>(int outputs, SAINTOptions<T> options, IActivationFunction<T> activation)
    {
        var layers = options.MLPHiddenDimensions.Select(size => options.HiddenVectorActivation is { } vector
            ? new DenseLayer<T>(size, vector, new TorchDefaultInitializationStrategy<T>())
            : new DenseLayer<T>(size, options.HiddenActivation ?? new ReLUActivation<T>(), new TorchDefaultInitializationStrategy<T>())).ToList();
        layers.Add(new DenseLayer<T>(outputs, activation, new TorchDefaultInitializationStrategy<T>()));
        int width = options.EmbeddingDimension;
        foreach (var layer in layers)
        {
            layer.ResolveShapesOnly([1, width]);
            layer.MaterializeParameters();
            width = layer.GetOutputShape()[^1];
        }
        return layers;
    }

    /// <summary>
    /// Predicts a table in blocks of <paramref name="batchSize"/> rows, as the authors evaluate, because rows attend only to
    /// the rows they are predicted with.
    /// </summary>
    internal static Tensor<T> InBlocks<T>(Tensor<T> rows, int batchSize, Func<Tensor<T>, Tensor<T>> predict)
    {
        // The options can change after the model was built.
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "The number of rows predicted together must be positive.");
        if (rows.Rank != 2 || rows.Shape[0] <= batchSize) return predict(rows);
        var engine = AiDotNetEngine.Current;
        // A copy has no gradient. While one is recorded or a graph is traced, a prediction uses no buffer a second time.
        bool connected = AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>()
            || AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive;
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < rows.Shape[0]; start += batchSize)
        {
            int count = Math.Min(batchSize, rows.Shape[0] - start);
            var predicted = predict(engine.TensorSlice(rows, [start, 0], [count, rows.Shape[1]]));
            // A copy: a prediction can hand out a buffer that the next one writes to.
            parts.Add(connected ? predicted : TabularMetrics.KeptCopy(predicted));
        }
        return engine.TensorConcatenate(parts.ToArray(), axis: 0);
    }
}
