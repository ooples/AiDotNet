using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// iTransformer as the official thuml/iTransformer code builds it (model/iTransformer.py, layers/Transformer_EncDec.py), as
/// one layer from a normalized window [B, SequenceLength, F] to the normalized forecast [B, PredictionHorizon, F].
/// </summary>
/// <remarks>
/// Each variable's whole history becomes one token through a linear map; encoder layers attend across the variables; a
/// layer norm and a linear map then turn each token into that variable's forecast. The reference's calendar tokens
/// (<c>x_mark</c>) have no counterpart, as this model reads the values alone.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class InvertedTransformerNetwork<T> : ForecastNetworkLayer<T>, IShapeContract
{
    private readonly int _sequenceLength;
    private readonly int _predictionHorizon;
    private readonly int _features;
    private readonly int _modelDimension;
    private readonly int _heads;
    private readonly int _encoderLayers;
    private readonly int _feedForward;
    private readonly double _dropout;
    private readonly double _attentionDropout;
    private readonly bool _variateAttention;
    private readonly bool _preNorm;

    internal InvertedTransformerNetwork(
        [LayerState] int sequenceLength,
        [LayerState] int predictionHorizon,
        [LayerState] int features,
        [LayerState] int modelDimension,
        [LayerState] int heads,
        [LayerState] int encoderLayers,
        [LayerState] int feedForward,
        [LayerState] double dropout,
        [LayerState] double attentionDropout,
        [LayerState] bool variateAttention,
        [LayerState] bool preNorm)
        : base(new[] { sequenceLength, features }, new[] { predictionHorizon, features })
    {
        _sequenceLength = sequenceLength;
        _predictionHorizon = predictionHorizon;
        _features = features;
        _modelDimension = modelDimension;
        _heads = heads;
        _encoderLayers = encoderLayers;
        _feedForward = feedForward;
        _dropout = dropout;
        _attentionDropout = attentionDropout;
        _variateAttention = variateAttention;
        _preNorm = preNorm;

        AddLinear("enc_embedding.value_embedding", sequenceLength, modelDimension);
        for (int i = 0; i < encoderLayers; i++)
        {
            string layer = $"encoder.attn_layers.{i}.";
            if (variateAttention) AddAttention(layer + "attention.", modelDimension, AttentionLayerProjections);
            AddLinear(layer + "conv1", modelDimension, feedForward);
            AddLinear(layer + "conv2", feedForward, modelDimension);
            if (variateAttention) AddLayerNorm(layer + "norm1", modelDimension);
            AddLayerNorm(layer + "norm2", modelDimension);
        }

        AddLayerNorm("encoder.norm", modelDimension);
        AddLinear("projector", modelDimension, predictionHorizon);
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
                $"iTransformer expects [batch, {_sequenceLength}, {_features}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        // DataEmbedding_inverted: [B, L, F] -> [B, F, L] -> [B, F, d].
        var tokens = Drop(Linear(Engine.TensorPermute(input, new[] { 0, 2, 1 }), "enc_embedding.value_embedding"), _dropout);
        for (int i = 0; i < _encoderLayers; i++) tokens = EncoderLayer(tokens, $"encoder.attn_layers.{i}.");
        var forecast = Linear(Norm(tokens, "encoder.norm"), "projector");
        return Engine.TensorPermute(forecast, new[] { 0, 2, 1 });
    }

    // EncoderLayer.forward: attention and feed-forward, each added to its input and then normalized. With pre-norm each
    // part normalizes its own input instead.
    private Tensor<T> EncoderLayer(Tensor<T> x, string layer)
    {
        if (_variateAttention)
        {
            var source = _preNorm ? Norm(x, layer + "norm1") : x;
            var attended = Attend(source, source, layer + "attention.", AttentionLayerProjections, _heads, _attentionDropout).Output;
            x = Engine.TensorAdd(x, Drop(attended, _dropout));
            if (!_preNorm) x = Norm(x, layer + "norm1");
        }

        var y = Drop(Gelu(Linear(_preNorm ? Norm(x, layer + "norm2") : x, layer + "conv1")), _dropout);
        x = Engine.TensorAdd(x, Drop(Linear(y, layer + "conv2"), _dropout));
        return _preNorm ? x : Norm(x, layer + "norm2");
    }
}
