using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// TimesNet's long-term forecasting network as its authors' thuml/Time-Series-Library builds it (models/TimesNet.py), as
/// one layer from a normalized window [B, SequenceLength, F] to the normalized forecast [B, PredictionHorizon, F].
/// </summary>
/// <remarks>
/// A circular convolution embeds the steps, a linear map over time lengthens the series by the horizon, and every
/// TimesBlock folds it into a two-dimensional grid for each of its strongest periods and convolves that grid. The blocks
/// share one layer norm. The calendar embedding (<c>x_mark</c>) has no counterpart, as this model reads the values alone.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class TimesNetwork<T> : ForecastNetworkLayer<T>, IShapeContract
{
    private readonly int _sequenceLength;
    private readonly int _predictionHorizon;
    private readonly int _features;
    private readonly int _modelDimension;
    private readonly int _feedForward;
    private readonly int _blocks;
    private readonly int _periods;
    private readonly int _kernels;
    private readonly double _dropout;

    internal TimesNetwork(
        [LayerState] int sequenceLength,
        [LayerState] int predictionHorizon,
        [LayerState] int features,
        [LayerState] int modelDimension,
        [LayerState] int feedForward,
        [LayerState] int blocks,
        [LayerState] int periods,
        [LayerState] int kernels,
        [LayerState] double dropout)
        : base(new[] { sequenceLength, features }, new[] { predictionHorizon, features })
    {
        _sequenceLength = sequenceLength;
        _predictionHorizon = predictionHorizon;
        _features = features;
        _modelDimension = modelDimension;
        _feedForward = feedForward;
        _blocks = blocks;
        _periods = periods;
        _kernels = kernels;
        _dropout = dropout;

        for (int i = 0; i < blocks; i++)
        {
            AddInception($"model.{i}.conv.0.", modelDimension, feedForward);
            AddInception($"model.{i}.conv.2.", feedForward, modelDimension);
        }

        // TokenEmbedding: kaiming_normal_, fan in, for a leaky ReLU of slope 0; no bias.
        AddNormal("enc_embedding.value_embedding.tokenConv.weight", new[] { modelDimension, features, 3 }, Math.Sqrt(2.0 / (3.0 * features)));
        AddLayerNorm("layer_norm", modelDimension);
        AddLinear("predict_linear", sequenceLength, sequenceLength + predictionHorizon);
        AddLinear("projection", modelDimension, features);
        CompleteConstruction();
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 3 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_predictionHorizon)),
        new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_features)),
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _sequenceLength || input.Shape[2] != _features)
            throw new ArgumentException(
                $"TimesNet expects [batch, {_sequenceLength}, {_features}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        int batch = input.Shape[0], length = _sequenceLength + _predictionHorizon;
        var embedded = Drop(Engine.TensorAdd(TokenEmbedding(input), Engine.TensorBroadcastTo(
            Positions(), new[] { batch, _sequenceLength, _modelDimension })), _dropout);
        // predict_linear runs over time: [B, L, d] -> [B, d, L] -> [B, d, L + H] -> [B, L + H, d].
        var x = Engine.TensorPermute(Linear(Engine.TensorPermute(embedded, new[] { 0, 2, 1 }), "predict_linear"), new[] { 0, 2, 1 });
        x = Engine.Reshape(x, new[] { batch, length, _modelDimension });
        for (int i = 0; i < _blocks; i++) x = Norm(TimesBlock(x, $"model.{i}.conv."), "layer_norm");
        return Engine.TensorSlice(
            Linear(x, "projection"), new[] { 0, _sequenceLength, 0 }, new[] { batch, _predictionHorizon, _features });
    }

    // Inception_Block_V1: kernels of 1, 3, 5, ...; kaiming_normal_, fan out, for a ReLU; biases 0.
    private void AddInception(string prefix, int inChannels, int outChannels)
    {
        for (int k = 0; k < _kernels; k++)
        {
            int size = (2 * k) + 1;
            AddNormal($"{prefix}kernels.{k}.weight", new[] { outChannels, inChannels, size, size }, Math.Sqrt(2.0 / ((double)outChannels * size * size)));
            AddConstant($"{prefix}kernels.{k}.bias", new[] { outChannels }, 0);
        }
    }

    // Conv1d of kernel 3 with circular padding: step t reads the steps t - 1, t and t + 1, wrapping around the window.
    private Tensor<T> TokenEmbedding(Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1], channels = x.Shape[2];
        Tensor<T> Steps(int start, int count) => Engine.TensorSlice(x, new[] { 0, start, 0 }, new[] { batch, count, channels });
        var previous = length == 1 ? x : Engine.TensorConcatenate(new[] { Steps(length - 1, 1), Steps(0, length - 1) }, 1);
        var next = length == 1 ? x : Engine.TensorConcatenate(new[] { Steps(1, length - 1), Steps(0, 1) }, 1);
        var taps = Engine.Reshape(Engine.TensorConcatenate(new[] { previous, x, next }, 2), new[] { batch * length, 3 * channels });
        // [d, C, 3] -> one row per (tap, channel).
        var kernel = Engine.Reshape(
            Engine.TensorPermute(Weight("enc_embedding.value_embedding.tokenConv.weight"), new[] { 2, 1, 0 }), new[] { 3 * channels, _modelDimension });
        return Engine.Reshape(Engine.TensorMatMul(taps, kernel), new[] { batch, length, _modelDimension });
    }

    // PositionalEmbedding: sines in the even and cosines in the odd columns, as [1, L, d].
    private Tensor<T> Positions()
    {
        var values = new double[_sequenceLength * _modelDimension];
        for (int t = 0; t < _sequenceLength; t++)
            for (int i = 0; i < _modelDimension; i++)
            {
                double angle = t * Math.Exp(-(i - (i % 2)) * Math.Log(10000.0) / _modelDimension);
                values[(t * _modelDimension) + i] = i % 2 == 0 ? Math.Sin(angle) : Math.Cos(angle);
            }

        return new Tensor<double>(values, new[] { 1, _sequenceLength, _modelDimension }).Cast<T>();
    }

    private Tensor<T> TimesBlock(Tensor<T> x, string prefix)
    {
        int batch = x.Shape[0], length = x.Shape[1], width = x.Shape[2];
        var seriesShape = new[] { batch, length, width };
        var values = new float[x.Length];
        NumOps.ToFloatSpan(x.Contiguous().AsSpan().Slice(0, x.Length), values);
        int[] frequencies = TimesNet<T>.TopFrequencies(values, batch, length, width, _periods);
        // Each sample weighs the periods by the softmax of its own amplitudes: [B, k].
        var weights = Engine.Softmax(Amplitudes(x, frequencies), 1);

        Tensor<T>? sum = null;
        for (int i = 0; i < frequencies.Length; i++)
        {
            int period = length / frequencies[i], rows = (length + period - 1) / period, padded = rows * period;
            var series = padded == length
                ? x
                : Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { batch, padded - length, width }) }, 1);
            // [B, rows * p, d] -> [B, d, rows, p].
            var grid = Engine.TensorPermute(Engine.Reshape(series, new[] { batch, rows, period, width }), new[] { 0, 3, 1, 2 }).Contiguous();
            var folded = Inception(Gelu(Inception(grid, prefix + "0.")), prefix + "2.");
            var unfolded = Engine.Reshape(Engine.TensorPermute(folded, new[] { 0, 2, 3, 1 }), new[] { batch, padded, width });
            if (padded != length) unfolded = Engine.TensorSlice(unfolded, new[] { 0, 0, 0 }, seriesShape);
            var weight = Engine.TensorBroadcastTo(
                Engine.Reshape(Engine.TensorSlice(weights, new[] { 0, i }, new[] { batch, 1 }), new[] { batch, 1, 1 }), seriesShape);
            var weighted = Engine.TensorMultiply(unfolded, weight);
            sum = sum is null ? weighted : Engine.TensorAdd(sum, weighted);
        }

        return sum is null ? x : Engine.TensorAdd(sum, x);
    }

    private Tensor<T> Inception(Tensor<T> grid, string prefix)
    {
        Tensor<T>? sum = null;
        for (int k = 0; k < _kernels; k++)
        {
            var convolved = Engine.Conv2D(grid, Weight($"{prefix}kernels.{k}.weight"), new[] { 1, 1 }, new[] { k, k }, new[] { 1, 1 });
            var bias = Weight($"{prefix}kernels.{k}.bias");
            convolved = Engine.TensorAdd(convolved, Engine.TensorBroadcastTo(
                Engine.Reshape(bias, new[] { 1, bias.Length, 1, 1 }), convolved.Shape.ToArray()));
            sum = sum is null ? convolved : Engine.TensorAdd(sum, convolved);
        }

        return Engine.TensorMultiplyScalar(
            sum ?? throw new InvalidOperationException("An Inception block needs a kernel."), NumOps.FromDouble(1.0 / _kernels));
    }

    // |rfft(x)| at the chosen frequencies, averaged over the channels: [B, k]. The gradient passes through it.
    private Tensor<T> Amplitudes(Tensor<T> x, int[] frequencies)
    {
        int batch = x.Shape[0], length = x.Shape[1], width = x.Shape[2], count = frequencies.Length;
        var cosine = new double[length * count];
        var sine = new double[length * count];
        for (int t = 0; t < length; t++)
            for (int j = 0; j < count; j++)
            {
                double angle = 2.0 * Math.PI * ((long)frequencies[j] * t % length) / length;
                cosine[(t * count) + j] = Math.Cos(angle);
                sine[(t * count) + j] = Math.Sin(angle);
            }

        var rows = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }), new[] { batch * width, length });
        var real = Engine.TensorMatMul(rows, new Tensor<double>(cosine, new[] { length, count }).Cast<T>());
        var imaginary = Engine.TensorMatMul(rows, new Tensor<double>(sine, new[] { length, count }).Cast<T>());
        // A tiny term keeps the root's gradient finite where a channel does not hold the frequency at all.
        T tiny = NumOps.FromDouble(1e-30);
        if (NumOps.Equals(tiny, NumOps.Zero)) tiny = NumOps.FromDouble(1e-6);
        var amplitude = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.TensorAdd(Engine.TensorMultiply(real, real), Engine.TensorMultiply(imaginary, imaginary)), tiny));
        return Engine.ReduceMean(Engine.Reshape(amplitude, new[] { batch, width, count }), new[] { 1 }, keepDims: false);
    }
}
