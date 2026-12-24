using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech;

/// <summary>Gives layers the starting weights a PyTorch reference trains from.</summary>
internal static class TorchStart<T>
{
    /// <summary>PyTorch's default for <c>nn.Linear</c> and <c>nn.Conv1d</c>: uniform in ±1/√fan_in, weights and biases.</summary>
    internal static IInitializationStrategy<T> Default => new TorchDefaultInitializationStrategy<T>();

    /// <summary>Weights from N(0, <paramref name="deviation"/>²), biases 0.</summary>
    internal static IInitializationStrategy<T> Normal(double deviation) => new NormalInitializationStrategy<T>(0.0, deviation);

    /// <summary>Draws an embedding or position table from N(0, <paramref name="deviation"/>²).</summary>
    internal static TLayer Table<TLayer>(TLayer layer, double deviation) where TLayer : LayerBase<T>
    {
        if (layer is LearnedPositionalEmbeddingLayer<T> positions)
        {
            positions.PositionTable.TableStart = Normal(deviation);
            return layer;
        }
        if (layer is EmbeddingLayer<T> embedding)
        {
            embedding.TableStart = Normal(deviation);                                      // drawn at its first use
            return layer;
        }
        var strategy = Seeded(new NormalInitializationStrategy<T>(0.0, deviation), layer);
        foreach (var table in layer.GetTrainableParameters())
            strategy.InitializeWeights(table, table.Shape[0], table.Shape[table.Rank - 1]);
        return layer;
    }

    /// <summary>An embedding table drawn from N(0, <paramref name="deviation"/>²): 1 is PyTorch's <c>nn.Embedding</c>.</summary>
    internal static EmbeddingLayer<T> Embedding(int vocabulary, int width, double deviation = 1.0, double scale = 1.0)
        => Table(new EmbeddingLayer<T>(vocabulary, width, scale), deviation);

    /// <summary><paramref name="strategy"/> drawing from the layer's seed when it has one.</summary>
    internal static IInitializationStrategy<T> Seeded(InitializationStrategyBase<T> strategy, LayerBase<T> layer)
        => layer.RandomSeed is int seed ? strategy.WithSeededRandom(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed)) : strategy;

    /// <summary>Draws a bias-free linear layer's weight, or a convolution's kernel and bias, again from
    /// <paramref name="start"/>.</summary>
    internal static TLayer Redraw<TLayer>(TLayer layer, InitializationStrategyBase<T> start) where TLayer : LayerBase<T>
    {
        var strategy = Seeded(start, layer);
        foreach (var parameter in layer.GetTrainableParameters())
        {
            if (parameter.Rank == 1) strategy.InitializeBiases(parameter);
            else if (layer is Conv1DLayer<T>)                                              // [out, in/groups, 1, kernel]
                strategy.InitializeWeights(parameter, parameter.Shape[1] * parameter.Shape[^1], parameter.Shape[0] * parameter.Shape[^1]);
            else strategy.InitializeWeights(parameter, parameter.Shape[0], parameter.Shape[1]);
        }
        return layer;
    }

    /// <summary>Starts a recurrent layer, or the cells and children inside one, from <paramref name="start"/>, or from
    /// PyTorch's <c>nn.LSTM</c> and <c>nn.GRU</c> default when it is null.</summary>
    internal static TLayer Recurrent<TLayer>(TLayer layer, InitializationStrategyBase<T>? start = null) where TLayer : LayerBase<T>
    {
        switch (layer)
        {
            case LSTMLayer<T> lstm: lstm.CellStart = start ?? new TorchRecurrentInitializationStrategy<T>(lstm.GetOutputShape()[^1]); break;
            case GRULayer<T> gru: gru.CellStart = start ?? new TorchRecurrentInitializationStrategy<T>(gru.GetOutputShape()[^1]); break;
            case LSTMCellLayer<T> cell: Gates(cell, start ?? new TorchRecurrentInitializationStrategy<T>(cell.HiddenSize)); break;
            case BidirectionalRecurrentLayer<T> pair:
                foreach (var direction in pair.GetSubLayers().OfType<LayerBase<T>>())
                    Recurrent(direction, start ?? new TorchRecurrentInitializationStrategy<T>(pair.OutputSize / 2));
                break;
            default: throw new ArgumentException($"{layer.GetType().Name} is not a recurrent layer.", nameof(layer));
        }
        return layer;

        static void Gates(LayerBase<T> cell, InitializationStrategyBase<T> start)
        {
            foreach (var part in cell.GetSubLayers().OfType<LayerBase<T>>())
            {
                if (part is DenseLayer<T> dense) dense.InitializationStrategy = start;     // drawn at its first use
                else Redraw(part, start);
            }
        }
    }

    /// <summary>Starts every parameter of <paramref name="layer"/> at zero.</summary>
    internal static void Zero(LayerBase<T> layer)
    {
        foreach (var parameter in layer.GetTrainableParameters())
            parameter.AsWritableSpan().Fill(MathHelper.GetNumericOperations<T>().Zero);
    }

    /// <summary>An embedding as NATSpeech's <c>Embedding</c> starts it: N(0, 1/width), row 0 (the padding) zero. Its readers scale
    /// it by √width, to a deviation of 1.</summary>
    internal static TiedEmbeddingLayer<T> ScaledEmbedding(int vocabulary, int width)
    {
        var layer = Table(new TiedEmbeddingLayer<T>(vocabulary, width), 1.0 / Math.Sqrt(width));
        layer.Table.AsWritableSpan().Slice(0, width).Fill(MathHelper.GetNumericOperations<T>().Zero);
        return layer;
    }

    /// <summary>Draws the convolutions among <paramref name="layers"/> from PyTorch's default. One that starts at zero (the
    /// output of a residual block) keeps its zeros.</summary>
    internal static void Convolutions(IEnumerable<LayerBase<T>> layers)
    {
        var zero = MathHelper.GetNumericOperations<T>().Zero;
        foreach (var layer in layers.OfType<Conv1DLayer<T>>())
        {
            var parameters = layer.GetTrainableParameters();
            var kernel = parameters[0];                                                    // [out, in, 1, kernel]
            if (kernel.ToArray().All(v => EqualityComparer<T>.Default.Equals(v, zero))) continue;
            var strategy = Seeded(new TorchDefaultInitializationStrategy<T>(), layer);
            strategy.InitializeWeights(kernel, kernel.Length / kernel.Shape[0], kernel.Shape[0]);
            if (parameters.Count > 1) strategy.InitializeBiases(parameters[1]);
        }
    }
}
