using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// PatchTST as the official yuqinie98/PatchTST code builds it (PatchTST_supervised/layers/PatchTST_backbone.py), as one
/// layer from a normalized window [B, SequenceLength, F] to the normalized forecast [B, PredictionHorizon, F].
/// </summary>
/// <remarks>
/// <para>
/// Every channel's series is a row of its own (channel independence), lengthened by repeating its last value
/// <c>stride</c> times (<c>padding_patch='end'</c>) and cut into patches. A linear map and a learned position give the
/// tokens; encoder layers with residual attention scores and batch normalization follow; one linear map of all tokens
/// together gives the horizon.
/// </para>
/// <para>
/// Channel mixing (the paper's Section 4.2 comparison) makes one row of the window: a token holds the patch of every
/// channel, one channel after the other, and the head forecasts every channel at once.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class PatchTransformerNetwork<T> : ForecastNetworkLayer<T>, IShapeContract
{
    private static string[] Projections => new[] { "W_Q", "W_K", "W_V", "to_out.0" };

    private readonly int _sequenceLength;
    private readonly int _predictionHorizon;
    private readonly int _features;
    private readonly int _patchSize;
    private readonly int _stride;
    private readonly int _modelDimension;
    private readonly int _heads;
    private readonly int _encoderLayers;
    private readonly int _feedForward;
    private readonly double _dropout;
    private readonly double _attentionDropout;
    private readonly bool _channelIndependent;
    private readonly bool _preNorm;

    // Two per encoder layer: after (or before) the attention, then the feed-forward.
    private readonly List<BatchNormalizationLayer<T>> _norms = new();

    internal PatchTransformerNetwork(
        [LayerState] int sequenceLength,
        [LayerState] int predictionHorizon,
        [LayerState] int features,
        [LayerState] int patchSize,
        [LayerState] int stride,
        [LayerState] int modelDimension,
        [LayerState] int heads,
        [LayerState] int encoderLayers,
        [LayerState] int feedForward,
        [LayerState] double dropout,
        [LayerState] double attentionDropout,
        [LayerState] bool channelIndependent,
        [LayerState] bool preNorm)
        : base(new[] { sequenceLength, features }, new[] { predictionHorizon, features })
    {
        _sequenceLength = sequenceLength;
        _predictionHorizon = predictionHorizon;
        _features = features;
        _patchSize = patchSize;
        _stride = stride;
        _modelDimension = modelDimension;
        _heads = heads;
        _encoderLayers = encoderLayers;
        _feedForward = feedForward;
        _dropout = dropout;
        _attentionDropout = attentionDropout;
        _channelIndependent = channelIndependent;
        _preNorm = preNorm;

        int channels = channelIndependent ? 1 : features;
        // positional_encoding('zeros'): uniform in [-0.02, 0.02], one row per patch.
        AddUniform("backbone.W_pos", new[] { Patches, modelDimension }, 0.02);
        AddLinear("backbone.W_P", patchSize * channels, modelDimension);
        for (int i = 0; i < encoderLayers; i++)
        {
            string layer = $"backbone.encoder.layers.{i}.";
            AddAttention(layer + "self_attn.", modelDimension, Projections);
            AddLinear(layer + "ff.0", modelDimension, feedForward);
            AddLinear(layer + "ff.3", feedForward, modelDimension);
        }

        AddLinear("head.linear", modelDimension * Patches, predictionHorizon * channels);
        CompleteConstruction();
        for (int i = 0; i < 2 * encoderLayers; i++)
        {
            // nn.BatchNorm1d(d_model): epsilon 1e-5, and 0.1 of the batch in the running statistics.
            var norm = new BatchNormalizationLayer<T>(modelDimension, 1e-5, 0.9);
            _norms.Add(norm);
            RegisterSubLayer(norm);
        }
    }

    /// <summary>The number of patches, the one of the repeated last value included.</summary>
    internal int Patches => (_sequenceLength - _patchSize) / _stride + 2;

    /// <inheritdoc />
    internal override IEnumerable<string> StateNames => base.StateNames.Concat(
        Enumerable.Range(0, 2 * _encoderLayers).SelectMany(i =>
            new[] { "weight", "bias", "running_mean", "running_var" }.Select(part =>
                $"backbone.encoder.layers.{i / 2}.{(i % 2 == 0 ? "norm_attn" : "norm_ffn")}.1.{part}")));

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
                $"PatchTST expects [batch, {_sequenceLength}, {_features}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        int batch = input.Shape[0];
        int channels = _channelIndependent ? 1 : _features;
        int rows = _channelIndependent ? batch * _features : batch;

        int patches = Patches, token = channels * _patchSize;
        Tensor<T> patchTokens;
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && input.IsContiguous)
        {
            patchTokens = ExtractPatchesCpu(input, batch, rows, channels, patches, token);
        }
        else
        {
            // [B, L, F] -> [rows, channels, L], then ReplicationPad1d((0, stride)).
            var series = Engine.Reshape(Engine.TensorPermute(input, new[] { 0, 2, 1 }), new[] { rows, channels, _sequenceLength });
            var last = Engine.TensorSlice(series, new[] { 0, 0, _sequenceLength - 1 }, new[] { rows, channels, 1 });
            var padded = new Tensor<T>[_stride + 1];
            padded[0] = series;
            for (int i = 1; i <= _stride; i++) padded[i] = last;
            series = Engine.TensorConcatenate(padded, 2);

            var cut = new Tensor<T>[patches];
            for (int p = 0; p < patches; p++)
                cut[p] = Engine.Reshape(
                    Engine.TensorSlice(series, new[] { 0, 0, p * _stride }, new[] { rows, channels, _patchSize }), new[] { rows, 1, token });

            patchTokens = Engine.TensorConcatenate(cut, 1);
        }

        var x = Linear(patchTokens, "backbone.W_P");
        x = Drop(Engine.TensorAdd(x, Engine.Reshape(Weight("backbone.W_pos"), new[] { 1, patches, _modelDimension })), _dropout);

        Tensor<T>? scores = null;
        for (int i = 0; i < _encoderLayers; i++) (x, scores) = EncoderLayer(x, scores, i);

        // Flatten_Head reads [d_model, patches] row by row.
        var flat = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }), new[] { rows, _modelDimension * patches });
        var forecast = Linear(flat, "head.linear");
        return _channelIndependent
            ? Engine.TensorPermute(Engine.Reshape(forecast, new[] { batch, _features, _predictionHorizon }), new[] { 0, 2, 1 })
            : Engine.Reshape(forecast, new[] { batch, _predictionHorizon, _features });
    }

    private Tensor<T> ExtractPatchesCpu(Tensor<T> input, int batch, int rows, int channels, int patches, int token)
    {
        var src = input.AsSpan();
        var dstTensor = new Tensor<T>(new[] { rows, patches, token });
        var dst = dstTensor.AsWritableSpan();
        int seqLen = _sequenceLength;
        int features = _features;
        int lastIdx = seqLen - 1;
        int patchSize = _patchSize;
        int stride = _stride;

        if (_channelIndependent)
        {
            for (int b = 0; b < batch; b++)
            {
                int bBase = b * seqLen * features;
                for (int f = 0; f < features; f++)
                {
                    int rowBase = (b * features + f) * patches * patchSize;
                    for (int p = 0; p < patches; p++)
                    {
                        int pBase = rowBase + p * patchSize;
                        int tStart = p * stride;
                        for (int k = 0; k < patchSize; k++)
                        {
                            int t = tStart + k;
                            if (t > lastIdx) t = lastIdx;
                            dst[pBase + k] = src[bBase + t * features + f];
                        }
                    }
                }
            }
        }
        else
        {
            for (int b = 0; b < batch; b++)
            {
                int bBase = b * seqLen * features;
                int rowBase = b * patches * token;
                for (int p = 0; p < patches; p++)
                {
                    int pBase = rowBase + p * token;
                    int tStart = p * stride;
                    for (int f = 0; f < features; f++)
                    {
                        int cBase = pBase + f * patchSize;
                        for (int k = 0; k < patchSize; k++)
                        {
                            int t = tStart + k;
                            if (t > lastIdx) t = lastIdx;
                            dst[cBase + k] = src[bBase + t * features + f];
                        }
                    }
                }
            }
        }

        return dstTensor;
    }

    // TSTEncoderLayer.forward. With pre_norm the reference normalizes the sublayer's input and its residual alike.
    private (Tensor<T> Output, Tensor<T> Scores) EncoderLayer(Tensor<T> x, Tensor<T>? previousScores, int index)
    {
        string layer = $"backbone.encoder.layers.{index}.";
        if (_preNorm) x = BatchNorm(x, 2 * index);
        // Dropped twice, by to_out and by dropout_attn.
        var (attended, scores) = Attend(x, x, layer + "self_attn.", Projections, _heads, _attentionDropout, previousScores);
        x = Engine.TensorAdd(x, Drop(Drop(attended, _dropout), _dropout));
        if (!_preNorm) x = BatchNorm(x, 2 * index);

        if (_preNorm) x = BatchNorm(x, 2 * index + 1);
        var y = Drop(Gelu(Linear(x, layer + "ff.0")), _dropout);
        x = Engine.TensorAdd(x, Drop(Linear(y, layer + "ff.3"), _dropout));
        if (!_preNorm) x = BatchNorm(x, 2 * index + 1);
        return (x, scores);
    }

    // nn.BatchNorm1d over [rows, d_model, patches]: the statistics of a feature run over the rows and the patches.
    private Tensor<T> BatchNorm(Tensor<T> x, int index)
    {
        int rows = x.Shape[0], patches = x.Shape[1];
        var y = _norms[index].Forward(Engine.Reshape(x, new[] { rows * patches, _modelDimension }));
        return Engine.Reshape(y, new[] { rows, patches, _modelDimension });
    }
}
