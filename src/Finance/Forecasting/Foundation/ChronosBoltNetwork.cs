using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The network of <c>ChronosBoltModelForForecasting</c> (amazon-science/chronos-forecasting,
/// <c>src/chronos/chronos_bolt.py</c>) as one layer: an instance-normalized context [B, L] to normalized quantiles
/// [B, horizon, quantiles].
/// </summary>
/// <remarks>
/// The context is cut into patches; each patch and its mask of observed values pass a residual block, a learned [REG]
/// embedding is appended, and T5's encoder reads the sequence. T5's decoder reads one start embedding and attends to the
/// encoder; a second residual block maps its single output to every quantile of every step. A context whose length is no
/// multiple of the patch length is padded on the left with unobserved zeros, as in the reference. T5 itself is Hugging
/// Face's: pre-RMSNorm, no bias, ReLU, unscaled attention, one relative position table per stack.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class ChronosBoltNetwork<T> : PublishedForecastNetwork<T>, IShapeContract
{
    // The published configurations (amazon/chronos-bolt-*, config.json).
    private const double InitializerFactor = 0.05;
    private const double NormEpsilon = 1e-6;
    private const int Buckets = 32;
    private const int MaxDistance = 128;

    private readonly int _contextLength;
    private readonly int _horizon;
    private readonly int _quantiles;
    private readonly int _patchLength;
    private readonly int _width;
    private readonly int _feedForward;
    private readonly int _heads;
    private readonly int _encoderLayers;
    private readonly int _decoderLayers;
    private readonly double _dropout;

    public ChronosBoltNetwork([LayerState] int contextLength, [LayerState] int horizon, [LayerState] int quantiles,
        [LayerState] int patchLength, [LayerState] int width, [LayerState] int feedForward, [LayerState] int heads,
        [LayerState] int encoderLayers, [LayerState] int decoderLayers, [LayerState] double dropout)
        : base(new[] { contextLength }, new[] { horizon, quantiles })
    {
        if (heads < 1 || width % heads != 0)
            throw new ArgumentException($"Chronos-Bolt splits its width into heads; {width} does not divide into {heads}.", nameof(heads));
        _contextLength = contextLength;
        _horizon = horizon;
        _quantiles = quantiles;
        _patchLength = patchLength;
        _width = width;
        _feedForward = feedForward;
        _heads = heads;
        _encoderLayers = encoderLayers;
        _decoderLayers = decoderLayers;
        _dropout = dropout;

        // The start (row 0) and [REG] (row 1) embeddings.
        Register("shared.weight", Normal(InitializerFactor, 2, width));
        RegisterResidualBlock("input_patch_embedding", 2 * patchLength, width);
        RegisterStack("encoder", encoderLayers, crossAttention: false);
        RegisterStack("decoder", decoderLayers, crossAttention: true);
        RegisterResidualBlock("output_patch_embedding", width, horizon * quantiles);
        CompleteConstruction();
    }

    // ChronosBoltModelForForecasting._init_weights uses the input block's fan-in for both blocks.
    private void RegisterResidualBlock(string name, int inputs, int outputs)
    {
        double std = InitializerFactor * Math.Pow(2 * _patchLength, -0.5);
        Register(name + ".hidden_layer.weight", Normal(std, _feedForward, inputs));
        Register(name + ".hidden_layer.bias", new Tensor<T>(new[] { _feedForward }));
        Register(name + ".output_layer.weight", Normal(InitializerFactor * Math.Pow(_feedForward, -0.5), outputs, _feedForward));
        Register(name + ".output_layer.bias", new Tensor<T>(new[] { outputs }));
        Register(name + ".residual_layer.weight", Normal(std, outputs, inputs));
        Register(name + ".residual_layer.bias", new Tensor<T>(new[] { outputs }));
    }

    // T5PreTrainedModel._init_weights; the norms start at the initializer factor too.
    private void RegisterStack(string stack, int layers, bool crossAttention)
    {
        double std = InitializerFactor * Math.Pow(_width, -0.5);
        int headWidth = _width / _heads;
        Tensor<T> Gain()
        {
            var gain = Ones(_width);
            gain.Fill(Number(InitializerFactor));
            return gain;
        }

        void Attention(string name, bool relative)
        {
            Register(name + ".q.weight", Normal(InitializerFactor * Math.Pow((double)_width * headWidth, -0.5), _width, _width));
            Register(name + ".k.weight", Normal(std, _width, _width));
            Register(name + ".v.weight", Normal(std, _width, _width));
            Register(name + ".o.weight", Normal(std, _width, _width));
            // Kept as a vector [buckets * heads]: Hugging Face's Trainer exempts every weight named "bias" from weight
            // decay, and the optimizer here exempts vectors.
            if (relative) Register(name + ".relative_attention_bias.weight", Normal(std, Buckets * _heads));
        }

        for (int i = 0; i < layers; i++)
        {
            string block = $"{stack}.block.{i}.layer.";
            Attention(block + "0.SelfAttention", relative: i == 0);
            Register(block + "0.layer_norm.weight", Gain());
            if (crossAttention)
            {
                Attention(block + "1.EncDecAttention", relative: false);
                Register(block + "1.layer_norm.weight", Gain());
            }

            string last = block + (crossAttention ? "2" : "1");
            Register(last + ".DenseReluDense.wi.weight", Normal(std, _feedForward, _width));
            Register(last + ".DenseReluDense.wo.weight", Normal(InitializerFactor * Math.Pow(_feedForward, -0.5), _width, _feedForward));
            Register(last + ".layer_norm.weight", Gain());
        }

        Register(stack + ".final_layer_norm.weight", Gain());
    }

    private protected override PublishedForecastNetwork<T> Rebuild() => new ChronosBoltNetwork<T>(_contextLength, _horizon,
        _quantiles, _patchLength, _width, _feedForward, _heads, _encoderLayers, _decoderLayers, _dropout);

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 2 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_horizon)),
        new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_quantiles)),
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] < 1)
            throw new ArgumentException(
                $"Chronos-Bolt's network reads a batch of contexts [batch, length]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0], length = input.Shape[1];
        int padding = (_patchLength - length % _patchLength) % _patchLength;
        int patches = (length + padding) / _patchLength;

        // Patch: unobserved values are zero in the patch and in the mask beside it.
        var padded = padding == 0
            ? input
            : Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { batch, padding }), input }, 1);
        var seen = new Tensor<T>(new[] { batch, length });
        seen.Fill(NumOps.One);
        var observed = Engine.Reshape(
            padding == 0 ? seen : Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { batch, padding }), seen }, 1),
            new[] { batch, patches, _patchLength });
        var patched = Engine.TensorConcatenate(
            new[] { Engine.Reshape(padded, new[] { batch, patches, _patchLength }), observed }, 2);

        var embedded = Engine.TensorConcatenate(
            new[] { ResidualBlock(patched, "input_patch_embedding"), Embedding(1, batch) }, 1);
        var encoded = Stack(embedded, "encoder", _encoderLayers, null);
        var decoded = Stack(Embedding(0, batch), "decoder", _decoderLayers, encoded);

        // [B, quantiles * horizon], quantile-major in the reference.
        var output = Engine.Reshape(ResidualBlock(decoded, "output_patch_embedding"), new[] { batch, _quantiles, _horizon });
        return Engine.TensorPermute(output, new[] { 0, 2, 1 });
    }

    // One row of the shared table for every series: [B, 1, width].
    private Tensor<T> Embedding(int row, int batch) => Engine.TensorBroadcastTo(
        Engine.Reshape(Engine.TensorSlice(Weight("shared.weight"), new[] { row, 0 }, new[] { 1, _width }), new[] { 1, 1, _width }),
        new[] { batch, 1, _width });

    private Tensor<T> ResidualBlock(Tensor<T> x, string name) => Engine.TensorAdd(
        Drop(Linear(Engine.ReLU(Linear(x, name + ".hidden_layer")), name + ".output_layer"), _dropout),
        Linear(x, name + ".residual_layer"));

    // T5Stack: a decoder when it is given the encoder's output.
    private Tensor<T> Stack(Tensor<T> x, string stack, int layers, Tensor<T>? encoded)
    {
        int length = x.Shape[1];
        var bias = PositionBias(stack, length, bidirectional: encoded is null);
        x = Drop(x, _dropout);
        for (int i = 0; i < layers; i++)
        {
            string block = $"{stack}.block.{i}.layer.";
            var normed = RmsNorm(x, block + "0.layer_norm.weight", NormEpsilon);
            x = Engine.TensorAdd(x, Drop(Attention(normed, normed, block + "0.SelfAttention", bias), _dropout));
            if (encoded is not null)
            {
                normed = RmsNorm(x, block + "1.layer_norm.weight", NormEpsilon);
                x = Engine.TensorAdd(x, Drop(Attention(normed, encoded, block + "1.EncDecAttention", null), _dropout));
            }

            string last = block + (encoded is null ? "1" : "2");
            var hidden = Engine.ReLU(Linear(RmsNorm(x, last + ".layer_norm.weight", NormEpsilon), last + ".DenseReluDense.wi"));
            x = Engine.TensorAdd(x, Drop(Linear(Drop(hidden, _dropout), last + ".DenseReluDense.wo"), _dropout));
        }

        return Drop(RmsNorm(x, stack + ".final_layer_norm.weight", NormEpsilon), _dropout);
    }

    // T5 has no 1 / sqrt(d_kv): the query's initialization carries it.
    private Tensor<T> Attention(Tensor<T> x, Tensor<T> source, string name, Tensor<T>? bias)
    {
        int batch = x.Shape[0], headWidth = _width / _heads;
        return Linear(Attend(
            Heads(Linear(x, name + ".q"), batch, x.Shape[1], _heads, headWidth),
            Heads(Linear(source, name + ".k"), batch, source.Shape[1], _heads, headWidth),
            Heads(Linear(source, name + ".v"), batch, source.Shape[1], _heads, headWidth),
            1.0, bias, _dropout), name + ".o");
    }

    // The first block's table, read by every block of the stack: [1, heads, S, S]. The decoder's one step hides nothing.
    private Tensor<T> PositionBias(string stack, int length, bool bidirectional)
    {
        var buckets = new int[length * length];
        for (int i = 0; i < length; i++)
            for (int j = 0; j < length; j++)
                buckets[i * length + j] = T5RelativePosition.Bucket(j - i, bidirectional, Buckets, MaxDistance);
        var table = Engine.Reshape(Weight(stack + ".block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
            new[] { Buckets, _heads });
        var rows = Engine.TensorIndexSelect(table,
            new Tensor<int>(new[] { buckets.Length }, new Vector<int>(buckets)), 0);
        return Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(rows, new[] { length, length, _heads }), new[] { 2, 0, 1 }),
            new[] { 1, _heads, length, length });
    }
}
