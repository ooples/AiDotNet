using System.IO;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>Everything of DETR after the backbone: projection, positions, encoder, decoder and prediction heads.</summary>
internal sealed class DetrNetwork<T> : CvParameterModule<T>
{
    // The rows and columns PositionEmbeddingLearned has.
    private const int LearnedPositions = 50;

    private readonly DetrSettings _settings;
    private readonly DetrLinear<T> _projection; // the 1x1 convolution input_proj, applied to flattened features
    private readonly List<DetrLayer<T>> _encoder = new(), _decoder = new();
    private readonly LayerNorm<T>? _encoderNorm;
    private readonly LayerNorm<T> _decoderNorm;
    private readonly DetrLinear<T> _classes;
    private readonly DetrMlp<T> _boxes;
    private readonly Tensor<T> _queries;
    private readonly Tensor<T>? _rows, _columns;
    private (int Height, int Width, Tensor<T> Values)? _sine;

    internal DetrNetwork(DetrSettings settings, int featureChannels, int numClasses)
    {
        _settings = settings;
        int width = settings.HiddenDimension;
        _projection = new DetrLinear<T>(featureChannels, width);
        for (int i = 0; i < settings.EncoderLayers; i++) _encoder.Add(new DetrLayer<T>(settings, decoder: false));
        for (int i = 0; i < settings.DecoderLayers; i++) _decoder.Add(new DetrLayer<T>(settings, decoder: true));
        _encoderNorm = settings.PreNorm ? new LayerNorm<T>(width, 1e-5) : null;
        _decoderNorm = new LayerNorm<T>(width, 1e-5);
        _classes = new DetrLinear<T>(width, numClasses + 1);
        _boxes = new DetrMlp<T>(width, width, 4, 3);
        // nn.Embedding starts from N(0, 1); PositionEmbeddingLearned from U(0, 1).
        var random = LayerInitializationSeedScope.NextRandom();
        _queries = Create(settings.Queries, width, () => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble()));
        if (settings.LearnedPositionEmbedding)
        {
            _rows = Create(LearnedPositions, width / 2, random.NextDouble);
            _columns = Create(LearnedPositions, width / 2, random.NextDouble);
        }

        // A new detector predicts; layers start in training mode, where dropout is random.
        SetTrainingMode(false);
    }

    private static Tensor<T> Create(int rows, int columns, Func<double> value)
    {
        var values = new double[rows * columns];
        for (int i = 0; i < values.Length; i++) values[i] = value();
        return new Tensor<double>(values, new[] { rows, columns }).Cast<T>();
    }

    internal void SetTrainingMode(bool training)
    {
        foreach (var dropout in _encoder.Concat(_decoder).SelectMany(layer => layer.Dropouts())) dropout.SetTrainingMode(training);
    }

    /// <summary>
    /// The class logits and raw boxes for a <c>[batch, channels, height, width]</c> feature map: of the last decoder layer, and
    /// with <paramref name="everyLayer"/> then those of the layers before it, first to last.
    /// </summary>
    internal List<Tensor<T>> Forward(Tensor<T> features, bool everyLayer)
    {
        var engine = AiDotNetEngine.Current;
        int batch = features.Shape[0], height = features.Shape[2], width = features.Shape[3];
        var position = Expand(Positions(height, width), batch);
        var memory = _projection.Forward(CvTensorOps<T>.FlattenSpatial(features));
        foreach (var layer in _encoder) memory = layer.Forward(memory, position);
        if (_encoderNorm is not null) memory = _encoderNorm.Forward(memory);

        var queries = Expand(_queries, batch);
        var state = new Tensor<T>(new[] { batch, _settings.Queries, _settings.HiddenDimension });
        var states = new List<Tensor<T>>();
        foreach (var layer in _decoder)
        {
            state = layer.Forward(state, queries, memory, position);
            if (everyLayer) states.Add(state);
        }
        if (everyLayer) states.RemoveAt(states.Count - 1);
        states.Insert(0, state);
        return states.SelectMany(s =>
        {
            var normalized = _decoderNorm.Forward(s);
            return new[] { _classes.Forward(normalized), _boxes.Forward(normalized) };
        }).ToList();
    }

    private static Tensor<T> Expand(Tensor<T> rows, int batch)
        => AiDotNetEngine.Current.TensorBroadcastTo(
            AiDotNetEngine.Current.Reshape(rows, new[] { 1, rows.Shape[0], rows.Shape[1] }), new[] { batch, rows.Shape[0], rows.Shape[1] });

    /// <summary>The position code <c>[height * width, hidden]</c> of a feature map, row by row.</summary>
    private Tensor<T> Positions(int height, int width)
    {
        if (_rows is not null && _columns is not null)
        {
            if (height > LearnedPositions || width > LearnedPositions)
                throw new ArgumentException($"Learned positions cover {LearnedPositions}x{LearnedPositions} features; the image gives {height}x{width}.");
            var column = Enumerable.Range(0, height * width).Select(i => i % width).ToArray();
            var row = Enumerable.Range(0, height * width).Select(i => i / width).ToArray();
            return AiDotNetEngine.Current.TensorConcatenate(new[] { CvTensorOps<T>.Select(_columns, column, 0), CvTensorOps<T>.Select(_rows, row, 0) }, 1);
        }

        if (_sine is { } cached && cached.Height == height && cached.Width == width) return cached.Values;
        // PositionEmbeddingSine: the row's code fills the first half of the channels, the column's the second.
        int half = _settings.HiddenDimension / 2;
        var values = new double[height * width * 2 * half];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int i = 0; i < half; i++)
                {
                    double period = Math.Pow(10000.0, 2.0 * (i / 2) / half);
                    double down = (y + 1) / (height + 1e-6) * 2 * Math.PI / period, across = (x + 1) / (width + 1e-6) * 2 * Math.PI / period;
                    int at = (((y * width) + x) * 2 * half) + i;
                    values[at] = i % 2 == 0 ? Math.Sin(down) : Math.Cos(down);
                    values[at + half] = i % 2 == 0 ? Math.Sin(across) : Math.Cos(across);
                }
        var code = new Tensor<double>(values, new[] { height * width, 2 * half }).Cast<T>();
        _sine = (height, width, code);
        return code;
    }

    internal void LoadTorchWeights(TorchTensorSource source)
    {
        _projection.LoadTorchWeights(source, "input_proj", convolution: true);
        for (int i = 0; i < _encoder.Count; i++) _encoder[i].LoadTorchWeights(source, $"transformer.encoder.layers.{i}");
        for (int i = 0; i < _decoder.Count; i++) _decoder[i].LoadTorchWeights(source, $"transformer.decoder.layers.{i}");
        _encoderNorm?.LoadTorchWeights(source, "transformer.encoder.norm");
        _decoderNorm.LoadTorchWeights(source, "transformer.decoder.norm");
        _classes.LoadTorchWeights(source, "class_embed");
        for (int i = 0; i < _boxes.Layers.Count; i++) _boxes.Layers[i].LoadTorchWeights(source, $"bbox_embed.layers.{i}");
        source.CopyTo("query_embed.weight", _queries.Shape.ToArray(), _queries);
        if (_rows is not null) source.CopyTo("backbone.1.row_embed.weight", _rows.Shape.ToArray(), _rows);
        if (_columns is not null) source.CopyTo("backbone.1.col_embed.weight", _columns.Shape.ToArray(), _columns);
    }

    internal void Write(BinaryWriter writer)
    {
        var values = GetParameters();
        writer.Write(values.Length);
        foreach (double value in ConversionsHelper.ToDoubles<T>(values.AsSpan())) writer.Write(value);
    }

    internal void Read(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        if (count != ParameterCount) throw new InvalidDataException($"The weight file holds {count} transformer weights; the model has {ParameterCount}.");
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = reader.ReadDouble();
        SetParameters(new Vector<T>(new Tensor<double>(values, new[] { count }).Cast<T>().ToArray()));
    }

    /// <inheritdoc/>
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => new IParameterSource<T>?[] { _projection }.Concat(_encoder).Concat(_decoder).Concat(new IParameterSource<T>?[] { _encoderNorm, _decoderNorm, _classes, _boxes });

    /// <inheritdoc/>
    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
        => new[] { _queries, _rows, _columns }.OfType<Tensor<T>>();
}
