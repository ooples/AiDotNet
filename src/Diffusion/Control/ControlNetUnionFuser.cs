using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// The control-mixing layers ControlNet-Union adds to an SDXL ControlNet (diffusers' ControlNetUnionModel): a learned
/// embedding per control type, one transformer block over the control and latent features, a zero-initialized
/// projection that turns each control's token into a per-channel shift, and the control-type embedding added to the
/// time embedding.
/// </summary>
/// <remarks>
/// <para>
/// Parameters, in diffusers' order: task_embedding [types, C]; transformer_layes (a CLIP ResidualAttentionBlock:
/// in-projection [3C, C] + [3C], out-projection [C, C] + [C], two LayerNorms, MLP C -> 4C -> C with QuickGELU);
/// spatial_ch_projs [C, C] + [C]; control_add_embedding (Linear types*256 -> E, SiLU, Linear E -> E).
/// </para>
/// <para>
/// The forward follows diffusers: each control image's embedding is averaged over space and shifted by its type's
/// embedding; with the latent features' spatial mean these form the transformer's tokens; the control features plus
/// the projected tokens are summed into the addition to the copy's input features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ControlNetUnionFuser<T> : IParameterSource<T>
{
    /// <summary>The sinusoidal width per control-type flag (diffusers' addition_time_embed_dim).</summary>
    internal const int ControlTypeFourierWidth = 256;

    private readonly int _channels;
    private readonly int _heads;
    private readonly int _types;
    private readonly int _timeEmbeddingDim;

    private readonly Tensor<T> _taskEmbedding;
    private readonly Tensor<T> _inProjWeight;
    private readonly Tensor<T> _inProjBias;
    private readonly Tensor<T> _outProjWeight;
    private readonly Tensor<T> _outProjBias;
    private readonly Tensor<T> _norm1Gamma;
    private readonly Tensor<T> _norm1Beta;
    private readonly Tensor<T> _fcWeight;
    private readonly Tensor<T> _fcBias;
    private readonly Tensor<T> _projWeight;
    private readonly Tensor<T> _projBias;
    private readonly Tensor<T> _norm2Gamma;
    private readonly Tensor<T> _norm2Beta;
    private readonly Tensor<T> _spatialWeight;
    private readonly Tensor<T> _spatialBias;
    private readonly Tensor<T> _controlEmbedWeight1;
    private readonly Tensor<T> _controlEmbedBias1;
    private readonly Tensor<T> _controlEmbedWeight2;
    private readonly Tensor<T> _controlEmbedBias2;

    /// <summary>Creates the layers.</summary>
    /// <param name="channels">The copy's input-feature width C (diffusers' num_trans_channel and num_proj_channel).</param>
    /// <param name="heads">The transformer's attention heads (num_trans_head).</param>
    /// <param name="controlTypes">The number of control types (num_control_type).</param>
    /// <param name="timeEmbeddingDim">The U-Net's time-embedding width.</param>
    /// <param name="seed">The initialization seed.</param>
    public ControlNetUnionFuser(int channels, int heads, int controlTypes, int timeEmbeddingDim, int? seed = null)
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0 || channels % heads != 0) throw new ArgumentOutOfRangeException(nameof(heads));
        if (controlTypes <= 0) throw new ArgumentOutOfRangeException(nameof(controlTypes));
        if (timeEmbeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(timeEmbeddingDim));
        _channels = channels;
        _heads = heads;
        _types = controlTypes;
        _timeEmbeddingDim = timeEmbeddingDim;

        var rng = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        int hidden = 4 * channels;
        int controlInput = controlTypes * ControlTypeFourierWidth;
        _taskEmbedding = Normal(new[] { controlTypes, channels }, rng);
        // nn.MultiheadAttention: xavier-uniform in-projection, zero biases; out-projection as nn.Linear, zero bias.
        _inProjWeight = Uniform(new[] { 3 * channels, channels }, Math.Sqrt(6.0 / (4.0 * channels)), rng);
        _inProjBias = new Tensor<T>(new[] { 3 * channels });
        _outProjWeight = Uniform(new[] { channels, channels }, 1.0 / Math.Sqrt(channels), rng);
        _outProjBias = new Tensor<T>(new[] { channels });
        _norm1Gamma = Ones(channels);
        _norm1Beta = new Tensor<T>(new[] { channels });
        _fcWeight = Uniform(new[] { hidden, channels }, 1.0 / Math.Sqrt(channels), rng);
        _fcBias = Uniform(new[] { hidden }, 1.0 / Math.Sqrt(channels), rng);
        _projWeight = Uniform(new[] { channels, hidden }, 1.0 / Math.Sqrt(hidden), rng);
        _projBias = Uniform(new[] { channels }, 1.0 / Math.Sqrt(hidden), rng);
        _norm2Gamma = Ones(channels);
        _norm2Beta = new Tensor<T>(new[] { channels });
        // zero_module(nn.Linear): the projection starts at zero, so a new union model adds only the control features.
        _spatialWeight = new Tensor<T>(new[] { channels, channels });
        _spatialBias = new Tensor<T>(new[] { channels });
        _controlEmbedWeight1 = Uniform(new[] { timeEmbeddingDim, controlInput }, 1.0 / Math.Sqrt(controlInput), rng);
        _controlEmbedBias1 = Uniform(new[] { timeEmbeddingDim }, 1.0 / Math.Sqrt(controlInput), rng);
        _controlEmbedWeight2 = Uniform(new[] { timeEmbeddingDim, timeEmbeddingDim }, 1.0 / Math.Sqrt(timeEmbeddingDim), rng);
        _controlEmbedBias2 = Uniform(new[] { timeEmbeddingDim }, 1.0 / Math.Sqrt(timeEmbeddingDim), rng);
    }

    /// <summary>The number of control types.</summary>
    public int ControlTypeCount => _types;

    private IEnumerable<Tensor<T>> Tensors()
    {
        yield return _taskEmbedding;
        yield return _inProjWeight;
        yield return _inProjBias;
        yield return _outProjWeight;
        yield return _outProjBias;
        yield return _norm1Gamma;
        yield return _norm1Beta;
        yield return _fcWeight;
        yield return _fcBias;
        yield return _projWeight;
        yield return _projBias;
        yield return _norm2Gamma;
        yield return _norm2Beta;
        yield return _spatialWeight;
        yield return _spatialBias;
        yield return _controlEmbedWeight1;
        yield return _controlEmbedBias1;
        yield return _controlEmbedWeight2;
        yield return _controlEmbedBias2;
    }

    /// <summary>
    /// The control-type embedding [1, E] added to the copy's time embedding: the sinusoidal features of the
    /// active-type flags through Linear, SiLU, Linear.
    /// </summary>
    /// <param name="activeTypes">One flag per control type, 1 for each type in use.</param>
    public Tensor<T> ControlTypeEmbedding(Tensor<T> activeTypes)
    {
        if (activeTypes is null) throw new ArgumentNullException(nameof(activeTypes));
        if (activeTypes.Length != _types)
            throw new ArgumentException($"Expected {_types} control-type flags; got {activeTypes.Length}.", nameof(activeTypes));
        var engine = AiDotNetEngine.Current;
        var features = SdxlAddConditions<T>.FourierEmbed(activeTypes, ControlTypeFourierWidth);
        var hidden = engine.Swish(Linear(features, _controlEmbedWeight1, _controlEmbedBias1));
        return Linear(hidden, _controlEmbedWeight2, _controlEmbedBias2);
    }

    /// <summary>
    /// The addition to the copy's input features: the sum over controls of each control's features plus its
    /// projected token.
    /// </summary>
    /// <param name="inputFeatures">The copy's input-convolution features [B, C, H, W].</param>
    /// <param name="controls">Each control's embedded image [B, C, H, W] and its type index.</param>
    public Tensor<T> Fuse(Tensor<T> inputFeatures, IReadOnlyList<(Tensor<T> Features, int Type)> controls)
    {
        if (inputFeatures is null) throw new ArgumentNullException(nameof(inputFeatures));
        if (controls is null || controls.Count == 0) throw new ArgumentException("Give at least one control.", nameof(controls));
        if (inputFeatures.Rank != 4 || inputFeatures.Shape[1] != _channels)
            throw new ArgumentException($"Expected input features [batch, {_channels}, height, width].", nameof(inputFeatures));
        var engine = AiDotNetEngine.Current;
        int batch = inputFeatures.Shape[0];

        var tokens = new List<Tensor<T>>(controls.Count + 1);
        foreach (var (features, type) in controls)
        {
            if (type < 0 || type >= _types) throw new ArgumentOutOfRangeException(nameof(controls));
            var mean = engine.ReduceMean(features, new[] { 2, 3 }, keepDims: false);
            var task = engine.TensorBroadcastTo(
                engine.TensorNarrow(_taskEmbedding, 0, type, 1), new[] { mean.Shape[0], _channels });
            tokens.Add(engine.TensorAdd(mean, task).Reshape(new[] { mean.Shape[0], 1, _channels }));
        }
        tokens.Add(engine.ReduceMean(inputFeatures, new[] { 2, 3 }, keepDims: false).Reshape(new[] { batch, 1, _channels }));
        var x = Transformer(engine.TensorConcatenate(tokens.ToArray(), 1));

        Tensor<T>? sum = null;
        for (int i = 0; i < controls.Count; i++)
        {
            var token = engine.Reshape(engine.TensorNarrow(x, 1, i, 1), new[] { batch, _channels });
            var alpha = Linear(token, _spatialWeight, _spatialBias).Reshape(new[] { batch, _channels, 1, 1 });
            var features = controls[i].Features;
            var shifted = engine.TensorAdd(features, engine.TensorBroadcastTo(alpha, features.Shape.ToArray()));
            sum = sum is null ? shifted : engine.TensorAdd(sum, shifted);
        }
        return sum ?? throw new InvalidOperationException("No control was fused.");
    }

    private Tensor<T> Transformer(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        int batch = x.Shape[0];
        int length = x.Shape[1];
        int headDim = _channels / _heads;

        var h = engine.LayerNorm(x, _norm1Gamma, _norm1Beta, 1e-5, out _, out _);
        var qkv = Linear(h, _inProjWeight, _inProjBias);
        Tensor<T> Head(int index) => engine.TensorPermute(
            engine.Reshape(engine.TensorNarrow(qkv, 2, index * _channels, _channels), new[] { batch, length, _heads, headDim }),
            new[] { 0, 2, 1, 3 });
        var attended = engine.ScaledDotProductAttention(Head(0), Head(1), Head(2), mask: null, scale: null, out _);
        attended = engine.Reshape(engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, length, _channels });
        x = engine.TensorAdd(x, Linear(attended, _outProjWeight, _outProjBias));

        h = engine.LayerNorm(x, _norm2Gamma, _norm2Beta, 1e-5, out _, out _);
        h = Linear(h, _fcWeight, _fcBias);
        // QuickGELU: x * sigmoid(1.702 x).
        h = engine.TensorMultiply(h, engine.Sigmoid(engine.TensorMultiplyScalar(h, MathHelper.GetNumericOperations<T>().FromDouble(1.702))));
        return engine.TensorAdd(x, Linear(h, _projWeight, _projBias));
    }

    /// <summary>nn.Linear over the last axis: input @ weight^T + bias, weight [out, in].</summary>
    private static Tensor<T> Linear(Tensor<T> input, Tensor<T> weight, Tensor<T> bias)
    {
        var engine = AiDotNetEngine.Current;
        int outDim = weight.Shape[0];
        int inDim = weight.Shape[1];
        int rows = input.Length / inDim;
        var flat = engine.Reshape(input, new[] { rows, inDim });
        var output = engine.TensorAdd(
            engine.TensorMatMul(flat, engine.TensorTranspose(weight)),
            engine.TensorBroadcastTo(bias.Reshape(new[] { 1, outDim }), new[] { rows, outDim }));
        var shape = input.Shape.ToArray();
        shape[shape.Length - 1] = outDim;
        return engine.Reshape(output, shape);
    }

    private static Tensor<T> Ones(int length)
    {
        var tensor = new Tensor<T>(new[] { length });
        tensor.Fill(MathHelper.GetNumericOperations<T>().One);
        return tensor;
    }

    private static Tensor<T> Uniform(int[] shape, double bound, Random rng)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return AiDotNetEngine.Current.TensorRandomUniformRange(
            shape, numOps.FromDouble(-bound), numOps.FromDouble(bound), rng.Next());
    }

    private static Tensor<T> Normal(int[] shape, Random rng)
    {
        // torch.randn via Box-Muller on two seeded uniform draws: sqrt(-2 ln u1) cos(2 pi u2), u1 in (0, 1].
        var engine = AiDotNetEngine.Current;
        var u1 = engine.TensorRandomUniformRange(shape, 1e-12, 1.0, rng.Next());
        var u2 = engine.TensorRandomUniformRange(shape, 0.0, 2.0 * Math.PI, rng.Next());
        var radius = engine.TensorSqrt(engine.TensorMultiplyScalar(engine.TensorLog(u1), -2.0));
        return engine.TensorMultiply(radius, engine.TensorCos(u2)).Cast<T>();
    }

    /// <inheritdoc />
    public long ParameterCount => Tensors().Sum(tensor => (long)tensor.Length);

    /// <inheritdoc />
    public Vector<T> GetParameters() => Vector<T>.Concatenate(Tensors().Select(tensor => new Vector<T>(tensor.AsSpan().ToArray())).ToArray());

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException($"Expected {ParameterCount} parameters, got {parameters.Length}.", nameof(parameters));
        int offset = 0;
        foreach (var tensor in Tensors())
        {
            parameters.AsSpan().Slice(offset, tensor.Length).CopyTo(tensor.AsWritableSpan());
            offset += tensor.Length;
        }
    }
}
