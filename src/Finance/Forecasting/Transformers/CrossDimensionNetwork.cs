using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// Crossformer as the official Thinklab-SJTU/Crossformer code builds it (cross_models/cross_former.py), as one layer from
/// a window [B, SequenceLength, F] to the forecast [B, PredictionHorizon, F].
/// </summary>
/// <remarks>
/// Every variable's window is cut into segments, each a token. An encoder block merges pairs of neighbouring segments
/// (all but the first block) and attends across time and then, through a few learned routers, across the variables. One
/// decoder layer per scale reads the encoder's output of that scale and predicts the forecast's segments; the
/// predictions are summed.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class CrossDimensionNetwork<T> : ForecastNetworkLayer<T>, IShapeContract
{
    // Segments merged into one at each coarser scale; "we set win_size = 2 in our paper" (cross_encoder.py).
    private const int MergedSegments = 2;

    private readonly int _sequenceLength;
    private readonly int _predictionHorizon;
    private readonly int _features;
    private readonly int _segmentLength;
    private readonly int _routers;
    private readonly int _modelDimension;
    private readonly int _heads;
    private readonly int _encoderBlocks;
    private readonly int _feedForward;
    private readonly double _dropout;
    private readonly double _attentionDropout;
    private readonly bool _normalizeEmbedding;

    internal CrossDimensionNetwork(
        [LayerState] int sequenceLength,
        [LayerState] int predictionHorizon,
        [LayerState] int features,
        [LayerState] int segmentLength,
        [LayerState] int routers,
        [LayerState] int modelDimension,
        [LayerState] int heads,
        [LayerState] int encoderBlocks,
        [LayerState] int feedForward,
        [LayerState] double dropout,
        [LayerState] double attentionDropout,
        [LayerState] bool normalizeEmbedding)
        : base(new[] { sequenceLength, features }, new[] { predictionHorizon, features })
    {
        _sequenceLength = sequenceLength;
        _predictionHorizon = predictionHorizon;
        _features = features;
        _segmentLength = segmentLength;
        _routers = routers;
        _modelDimension = modelDimension;
        _heads = heads;
        _encoderBlocks = encoderBlocks;
        _feedForward = feedForward;
        _dropout = dropout;
        _attentionDropout = attentionDropout;
        _normalizeEmbedding = normalizeEmbedding;

        int segments = InputSegments, forecastSegments = ForecastSegments;
        // Positions and routers are drawn by torch.randn.
        AddNormal("enc_pos_embedding", new[] { features, segments, modelDimension }, 1);
        AddNormal("dec_pos_embedding", new[] { features, forecastSegments, modelDimension }, 1);
        AddLinear("enc_value_embedding.linear", segmentLength, modelDimension);
        if (normalizeEmbedding) AddLayerNorm("pre_norm", modelDimension);
        for (int i = 0; i < encoderBlocks; i++)
        {
            string block = $"encoder.encode_blocks.{i}.";
            if (i > 0)
            {
                segments = CeilingDivide(segments, MergedSegments);
                AddLinear(block + "merge_layer.linear_trans", MergedSegments * modelDimension, modelDimension);
                AddLayerNorm(block + "merge_layer.norm", MergedSegments * modelDimension);
            }

            AddTwoStageAttention(block + "encode_layers.0.", segments);
        }

        for (int i = 0; i <= encoderBlocks; i++)
        {
            string layer = $"decoder.decode_layers.{i}.";
            AddTwoStageAttention(layer + "self_attention.", forecastSegments);
            AddAttention(layer + "cross_attention.", modelDimension, AttentionLayerProjections);
            AddLayerNorm(layer + "norm1", modelDimension);
            AddLayerNorm(layer + "norm2", modelDimension);
            AddLinear(layer + "MLP1.0", modelDimension, modelDimension);
            AddLinear(layer + "MLP1.2", modelDimension, modelDimension);
            AddLinear(layer + "linear_pred", modelDimension, segmentLength);
        }

        CompleteConstruction();
    }

    private int InputSegments => CeilingDivide(_sequenceLength, _segmentLength);

    private int ForecastSegments => CeilingDivide(_predictionHorizon, _segmentLength);

    private static int CeilingDivide(int value, int divisor) => (value + divisor - 1) / divisor;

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
                $"Crossformer expects [batch, {_sequenceLength}, {_features}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        int batch = input.Shape[0], width = _modelDimension, segments = InputSegments, forecastSegments = ForecastSegments;
        int missing = (segments * _segmentLength) - _sequenceLength;
        if (missing > 0)
            // A window that is no whole number of segments is lengthened in front by its first step.
            input = Engine.TensorConcatenate(new[]
            {
                Engine.TensorBroadcastTo(Engine.TensorSlice(input, new[] { 0, 0, 0 }, new[] { batch, 1, _features }), new[] { batch, missing, _features }),
                input,
            }, 1);

        // [B, L, F] -> [B, F, L] -> [B, F, segments, segment length] -> [B, F, segments, d].
        var x = Linear(
            Engine.Reshape(Engine.TensorPermute(input, new[] { 0, 2, 1 }), new[] { batch, _features, segments, _segmentLength }),
            "enc_value_embedding.linear");
        x = Engine.TensorAdd(x, Repeat("enc_pos_embedding", batch));
        if (_normalizeEmbedding) x = Norm(x, "pre_norm");

        var scales = new Tensor<T>[_encoderBlocks + 1];
        scales[0] = x;
        for (int i = 0; i < _encoderBlocks; i++)
        {
            string block = $"encoder.encode_blocks.{i}.";
            if (i > 0) x = Merge(x, block + "merge_layer.");
            scales[i + 1] = x = TwoStageAttention(x, block + "encode_layers.0.");
        }

        var y = Repeat("dec_pos_embedding", batch);
        Tensor<T>? forecast = null;
        for (int i = 0; i < scales.Length; i++)
        {
            string layer = $"decoder.decode_layers.{i}.";
            y = Engine.Reshape(TwoStageAttention(y, layer + "self_attention."), new[] { batch * _features, forecastSegments, width });
            var encoded = Engine.Reshape(scales[i], new[] { batch * _features, scales[i].Shape[2], width });
            var attended = Attend(y, encoded, layer + "cross_attention.", AttentionLayerProjections, _heads, _attentionDropout).Output;
            y = Norm(Engine.TensorAdd(y, Drop(attended, _dropout)), layer + "norm1");
            y = Norm(Engine.TensorAdd(y, Perceptron(y, layer + "MLP1.")), layer + "norm2");
            y = Engine.Reshape(y, new[] { batch, _features, forecastSegments, width });
            var predicted = Linear(y, layer + "linear_pred");
            forecast = forecast is null ? predicted : Engine.TensorAdd(forecast, predicted);
        }

        // [B, F, segments, segment length] -> [B, F, steps] -> [B, steps, F]; the last segment may reach too far.
        int steps = forecastSegments * _segmentLength;
        var output = Engine.TensorPermute(
            Engine.Reshape(forecast ?? throw new InvalidOperationException("Crossformer has no decoder layer."), new[] { batch, _features, steps }),
            new[] { 0, 2, 1 });
        return steps == _predictionHorizon
            ? output
            : Engine.TensorSlice(output, new[] { 0, 0, 0 }, new[] { batch, _predictionHorizon, _features });
    }

    private void AddTwoStageAttention(string prefix, int segments)
    {
        AddNormal(prefix + "router", new[] { segments, _routers, _modelDimension }, 1);
        foreach (string attention in new[] { "time_attention.", "dim_sender.", "dim_receiver." })
            AddAttention(prefix + attention, _modelDimension, AttentionLayerProjections);
        for (int i = 1; i <= 4; i++) AddLayerNorm(prefix + "norm" + i, _modelDimension);
        foreach (string perceptron in new[] { "MLP1.", "MLP2." })
        {
            AddLinear(prefix + perceptron + "0", _modelDimension, _feedForward);
            AddLinear(prefix + perceptron + "2", _feedForward, _modelDimension);
        }
    }

    // A learned [N, M, d] table for every sample of the batch: [B, N, M, d].
    private Tensor<T> Repeat(string name, int batch)
    {
        var table = Weight(name);
        return Engine.TensorBroadcastTo(
            Engine.Reshape(table, new[] { 1, table.Shape[0], table.Shape[1], table.Shape[2] }),
            new[] { batch, table.Shape[0], table.Shape[1], table.Shape[2] });
    }

    private Tensor<T> Perceptron(Tensor<T> x, string prefix) => Linear(Gelu(Linear(x, prefix + "0")), prefix + "2");

    // SegMerging: neighbouring segments side by side, normalized and mapped back to the model width. An odd last segment
    // is paired with itself.
    private Tensor<T> Merge(Tensor<T> x, string prefix)
    {
        int batch = x.Shape[0], segments = x.Shape[2], width = x.Shape[3];
        if (segments % MergedSegments != 0)
        {
            var last = Engine.TensorSlice(x, new[] { 0, 0, segments - 1, 0 }, new[] { batch, _features, 1, width });
            x = Engine.TensorConcatenate(new[] { x, last }, 2);
            segments++;
        }

        var pairs = Engine.Reshape(x, new[] { batch, _features, segments / MergedSegments, MergedSegments * width });
        return Linear(Norm(pairs, prefix + "norm"), prefix + "linear_trans");
    }

    // TwoStageAttentionLayer over [B, F, segments, d]: first across each variable's segments, then, for each segment,
    // from the variables to the routers and back.
    private Tensor<T> TwoStageAttention(Tensor<T> x, string prefix)
    {
        int batch = x.Shape[0], segments = x.Shape[2], width = x.Shape[3];
        var time = Engine.Reshape(x, new[] { batch * _features, segments, width });
        var attended = Attend(time, time, prefix + "time_attention.", AttentionLayerProjections, _heads, _attentionDropout).Output;
        time = Norm(Engine.TensorAdd(time, Drop(attended, _dropout)), prefix + "norm1");
        time = Norm(Engine.TensorAdd(time, Drop(Perceptron(time, prefix + "MLP1."), _dropout)), prefix + "norm2");

        var across = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(time, new[] { batch, _features, segments, width }), new[] { 0, 2, 1, 3 }),
            new[] { batch * segments, _features, width });
        var routers = Engine.Reshape(Repeat(prefix + "router", batch), new[] { batch * segments, _routers, width });
        var gathered = Attend(routers, across, prefix + "dim_sender.", AttentionLayerProjections, _heads, _attentionDropout).Output;
        var received = Attend(across, gathered, prefix + "dim_receiver.", AttentionLayerProjections, _heads, _attentionDropout).Output;
        across = Norm(Engine.TensorAdd(across, Drop(received, _dropout)), prefix + "norm3");
        across = Norm(Engine.TensorAdd(across, Drop(Perceptron(across, prefix + "MLP2."), _dropout)), prefix + "norm4");
        return Engine.TensorPermute(Engine.Reshape(across, new[] { batch, segments, _features, width }), new[] { 0, 2, 1, 3 });
    }
}
