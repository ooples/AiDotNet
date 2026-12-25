using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

using AiDotNet.Helpers;

namespace AiDotNet.TextToSpeech.FlowDiffusion;

/// <summary>Kaiming-normal initialization and the layer-level SGD step shared by Matcha-TTS's decoder layers.</summary>
internal static class KaimingInit
{
    /// <summary><c>kaiming_normal_(nonlinearity='relu')</c>: N(0, 2 / fan_in).</summary>
    public static Tensor<T> Normal<T>(int[] shape, int fanIn, int? seed)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var random = seed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        double std = Math.Sqrt(2.0 / fanIn);
        var tensor = SeededNoiseTensors.StandardNormal<T>(shape, random, std);
        return tensor;
    }

    /// <summary>Plain SGD on the weight then the bias, for the layer-level <c>UpdateParameters</c> contract.</summary>
    public static void Step<T>(LayerBase<T> layer, T learningRate, Tensor<T> weight, Tensor<T> bias)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var gradients = layer.GetParameterGradients();
        if (gradients.Length != weight.Length + bias.Length) return;
        var gradientValues = gradients.ToArray();
        int k = 0;
        foreach (var tensor in new[] { weight, bias })
        {
            // θ ← θ − lr · g, element by element in T, written into the parameter tensor itself.
            if (!tensor.IsContiguous) throw new InvalidOperationException("The parameters are contiguous tensors.");
            var values = tensor.AsWritableSpan();
            var step = new T[tensor.Length];
            ops.MultiplyScalar(gradientValues.AsSpan(k, tensor.Length), learningRate, step);
            ops.Subtract(values, step, values);
            k += tensor.Length;
            AiDotNetEngine.Current.InvalidatePersistentTensor(tensor);
        }
    }
}

/// <summary>A linear layer <c>y = x W + b</c> with Kaiming-normal (ReLU) weights and zero bias, as Matcha-TTS's decoder
/// initializes every <c>nn.Linear</c>.</summary>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "2, 4", TestConstructorArgs = "4, 3, true")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class KaimingLinearLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _in;
    private readonly int _out;
    private readonly bool _useBias;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weight;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    public override bool SupportsTraining => true;

    public KaimingLinearLayer([LayerState] int inFeatures, [LayerState] int outFeatures, [LayerState] bool useBias)
        : base(new[] { inFeatures }, new[] { outFeatures })
    {
        _in = inFeatures;
        _out = outFeatures;
        _useBias = useBias;
        _weight = KaimingInit.Normal<T>(new[] { inFeatures, outFeatures }, inFeatures, RandomSeed);
        _bias = new Tensor<T>(new[] { outFeatures });
        RegisterTrainableParameter(_weight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_out)),
            }
            : null;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var y = Engine.TensorMatMul(input, _weight);
        if (!_useBias) return y;
        return Engine.TensorAdd(y, Engine.TensorTile(Engine.Reshape(_bias, new[] { 1, _out }), new[] { y.Shape[0], 1 }));
    }

    public override void UpdateParameters(T learningRate) => KaimingInit.Step(this, learningRate, _weight, _bias);

    /// <summary>Loads a PyTorch <c>nn.Linear</c>'s weight <c>[out, in]</c> and bias (left at zero when null).</summary>
    internal void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, string? biasName)
    {
        source.CopyTransposedTo(weightName, _out, _in, _weight);
        if (biasName is not null) source.CopyTo(biasName, new[] { _out }, _bias);
        Engine.InvalidatePersistentTensor(_weight);
        Engine.InvalidatePersistentTensor(_bias);
    }

    internal void LoadTorch(double[] weight, double[]? bias)
    {
        int inputs = _weight.Shape[0], outputs = _weight.Shape[1];
        if (weight.Length != inputs * outputs) throw new ArgumentException($"Expected {inputs * outputs} weights, got {weight.Length}.", nameof(weight));
        // The torch weight is [out, in]; ours is [in, out]. Both are written into the layer's own tensors.
        if (!_weight.IsContiguous || !_bias.IsContiguous) throw new InvalidOperationException("The parameters are contiguous tensors.");
        var transposed = new double[inputs * outputs];
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) transposed[i * outputs + o] = weight[o * inputs + i];
        ConversionsHelper.FromDoubles<T>(transposed, _weight.AsWritableSpan());
        if (bias is not null)
        {
            if (bias.Length != outputs) throw new ArgumentException($"Expected {outputs} biases, got {bias.Length}.", nameof(bias));
            ConversionsHelper.FromDoubles<T>(bias, _bias.AsWritableSpan().Slice(0, outputs));
        }
        Engine.InvalidatePersistentTensor(_weight);
        Engine.InvalidatePersistentTensor(_bias);
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["InFeatures"] = _in.ToString(inv);
        metadata["OutFeatures"] = _out.ToString(inv);
        metadata["UseBias"] = _useBias.ToString(inv);
        return metadata;
    }
}

/// <summary>A 1-D convolution with PyTorch <c>Conv1d</c>/<c>ConvTranspose1d</c> semantics, Kaiming-normal (ReLU) weights
/// and zero bias, as Matcha-TTS's decoder initializes its convolutions.</summary>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 2, 6", TestConstructorArgs = "2, 3, 3, 1, 1, false")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class KaimingConv1DLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _in;
    private readonly int _out;
    private readonly int _kernel;
    private readonly int _stride;
    private readonly int _padding;
    private readonly bool _transposed;
    private readonly int _dilation;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weight;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    public override bool SupportsTraining => true;

    public KaimingConv1DLayer([LayerState] int inChannels, [LayerState] int outChannels, [LayerState] int kernelSize,
        [LayerState] int stride, [LayerState] int padding, [LayerState] bool transposed, [LayerState] int dilation = 1)
        : base(new[] { inChannels }, new[] { outChannels })
    {
        if (dilation <= 0 || (transposed && dilation != 1)) throw new ArgumentOutOfRangeException(nameof(dilation));
        _dilation = dilation;
        _in = inChannels;
        _out = outChannels;
        _kernel = kernelSize;
        _stride = stride;
        _padding = padding;
        _transposed = transposed;
        // PyTorch's fan_in is weight.size(1) · k, which is out_channels for a transposed convolution.
        _weight = KaimingInit.Normal<T>(
            transposed ? new[] { inChannels, outChannels, 1, kernelSize } : new[] { outChannels, inChannels, 1, kernelSize },
            (transposed ? outChannels : inChannels) * kernelSize, RandomSeed);
        _bias = new Tensor<T>(new[] { outChannels });
        RegisterTrainableParameter(_weight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int batch = input.Shape[0], time = input.Shape[2];
        var x4 = Engine.Reshape(input, new[] { batch, _in, 1, time });
        var y = _transposed
            ? Engine.ConvTranspose2D(x4, _weight, new[] { 1, _stride }, new[] { 0, _padding }, new[] { 0, 0 })
            : Engine.Conv2D(x4, _weight, new[] { 1, _stride }, new[] { 0, _padding }, new[] { 1, _dilation });
        int outTime = y.Shape[3];
        var bias = Engine.TensorTile(Engine.Reshape(_bias, new[] { 1, _out, 1, 1 }), new[] { batch, 1, 1, outTime });
        return Engine.Reshape(Engine.TensorAdd(y, bias), new[] { batch, _out, outTime });
    }

    public override void UpdateParameters(T learningRate) => KaimingInit.Step(this, learningRate, _weight, _bias);

    /// <summary>Loads a PyTorch <c>Conv1d</c> (<c>[out, in, k]</c>) or <c>ConvTranspose1d</c> (<c>[in, out, k]</c>)
    /// weight, which is this layer's in the same order, and its bias.</summary>
    internal void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, string biasName)
    {
        source.CopyTo(weightName, Array.Empty<int>(), _weight);
        source.CopyTo(biasName, new[] { _out }, _bias);
        Engine.InvalidatePersistentTensor(_weight);
        Engine.InvalidatePersistentTensor(_bias);
    }

    internal void LoadTorch(double[] weight, double[] bias)
    {
        if (weight.Length != _weight.Length) throw new ArgumentException($"Expected {_weight.Length} weights, got {weight.Length}.", nameof(weight));
        if (bias.Length != _out) throw new ArgumentException($"Expected {_out} biases, got {bias.Length}.", nameof(bias));
        if (!_weight.IsContiguous || !_bias.IsContiguous) throw new InvalidOperationException("The parameters are contiguous tensors.");
        ConversionsHelper.FromDoubles<T>(weight, _weight.AsWritableSpan());
        ConversionsHelper.FromDoubles<T>(bias, _bias.AsWritableSpan().Slice(0, _out));
        Engine.InvalidatePersistentTensor(_weight);
        Engine.InvalidatePersistentTensor(_bias);
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["InChannels"] = _in.ToString(inv);
        metadata["OutChannels"] = _out.ToString(inv);
        metadata["KernelSize"] = _kernel.ToString(inv);
        metadata["Stride"] = _stride.ToString(inv);
        metadata["Padding"] = _padding.ToString(inv);
        metadata["Transposed"] = _transposed.ToString(inv);
        metadata["Dilation"] = _dilation.ToString(inv);
        return metadata;
    }
}

/// <summary>SnakeBeta (Ziyin et al. 2020, as Matcha-TTS uses it): a linear projection, then
/// <c>x + 1/(e^β + 1e-9) · sin²(e^α x)</c> with per-channel log-scale α and β initialized to 0.</summary>
[LayerCategory(LayerCategory.Activation)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4", TestConstructorArgs = "4, 8")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SnakeBetaLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inFeatures;
    private readonly int _outFeatures;
    private readonly KaimingLinearLayer<T> _projection;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _logAlpha;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _logBeta;

    public override bool SupportsTraining => true;

    public SnakeBetaLayer([LayerState] int inFeatures, [LayerState] int outFeatures)
        : base(new[] { inFeatures }, new[] { outFeatures })
    {
        _inFeatures = inFeatures;
        _outFeatures = outFeatures;
        _projection = new KaimingLinearLayer<T>(inFeatures, outFeatures, true);
        _logAlpha = new Tensor<T>(new[] { outFeatures });
        _logBeta = new Tensor<T>(new[] { outFeatures });
        RegisterSubLayer(_projection);
        RegisterTrainableParameter(_logAlpha, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_logBeta, PersistentTensorRole.Weights);
    }

    internal KaimingLinearLayer<T> Projection => _projection;

    /// <summary>Loads Matcha's SnakeBeta: the projection and the log-scale <c>alpha</c> and <c>beta</c>.</summary>
    internal void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        _projection.LoadTorch(source, prefix + "proj.weight", prefix + "proj.bias");
        source.CopyTo(prefix + "alpha", new[] { _outFeatures }, _logAlpha);
        source.CopyTo(prefix + "beta", new[] { _outFeatures }, _logBeta);
        Engine.InvalidatePersistentTensor(_logAlpha);
        Engine.InvalidatePersistentTensor(_logBeta);
    }

    internal void LoadTorch(double[] weight, double[] bias, double[] alpha, double[] beta)
    {
        _projection.LoadTorch(weight, bias);
        if (!_logAlpha.IsContiguous || !_logBeta.IsContiguous) throw new InvalidOperationException("The Snake parameters are contiguous tensors.");
        ConversionsHelper.FromDoubles<T>(alpha.AsSpan(0, _outFeatures), _logAlpha.AsWritableSpan().Slice(0, _outFeatures));
        ConversionsHelper.FromDoubles<T>(beta.AsSpan(0, _outFeatures), _logBeta.AsWritableSpan().Slice(0, _outFeatures));
        Engine.InvalidatePersistentTensor(_logAlpha);
        Engine.InvalidatePersistentTensor(_logBeta);
    }

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outFeatures)),
            }
            : null;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var x = _projection.Forward(input);
        int rows = x.Shape[0];
        var alpha = Engine.TensorTile(Engine.Reshape(Engine.TensorExp(_logAlpha), new[] { 1, _outFeatures }), new[] { rows, 1 });
        var beta = Engine.TensorTile(Engine.Reshape(Engine.TensorExp(_logBeta), new[] { 1, _outFeatures }), new[] { rows, 1 });
        var sine = Engine.TensorSin(Engine.TensorMultiply(x, alpha));
        var periodic = Engine.TensorDivide(Engine.TensorMultiply(sine, sine), Engine.TensorAddScalar(beta, NumOps.FromDouble(1e-9)));
        return Engine.TensorAdd(x, periodic);
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["InFeatures"] = _inFeatures.ToString(inv);
        metadata["OutFeatures"] = _outFeatures.ToString(inv);
        return metadata;
    }
}

/// <summary>The feed-forward activation of the decoder's Transformer blocks.</summary>
internal enum MatchaFeedForward
{
    /// <summary>Matcha-TTS's SnakeBeta (a linear map to 4·dim, then SnakeBeta).</summary>
    SnakeBeta,

    /// <summary>diffusers' GELU (a linear map to 4·dim, then the exact GELU), as CosyVoice's decoder uses.</summary>
    Gelu,
}

/// <summary>
/// Matcha-TTS's flow-matching vector field estimator v_θ(x_t, μ, t) (reference <c>matcha/models/components/decoder.py</c>):
/// a 1-D U-Net over <c>[x; μ]</c> with a sinusoidal time embedding (scale 1000) and a SiLU MLP, ResNet blocks
/// (conv–GroupNorm(8)–Mish with a Mish–Linear time shift), one pre-norm Transformer block per level (SnakeBeta
/// feed-forward ×4, dropout), a strided-convolution down path, mid blocks, and a transposed-convolution up path with
/// skip connections. Every convolution and linear layer is Kaiming-normal initialized with zero bias.
/// </summary>
/// <remarks>The reference passes the 0/1 frame mask to diffusers' <c>Attention</c>, which ADDS it to the attention
/// logits rather than masking with −∞; that behaviour is reproduced.</remarks>
/// <remarks>CosyVoice's <c>ConditionalDecoder</c> is the same network with several Transformer blocks per level, a GELU
/// feed-forward and a proper key mask (<c>mask_to_bias</c>: −1e10 on padding); <see cref="MatchaDecoder{T}(IEngine, int, int, int[], double, int, int, int, int, MatchaFeedForward, bool)"/>
/// selects those.</remarks>
/// <remarks>CosyVoice 2's <c>CausalConditionalDecoder</c> (<c>causal</c>) makes every 3-tap convolution of the blocks,
/// the last down and up levels and the final block causal (left-padded by 2), normalizes the blocks with LayerNorm over
/// channels instead of GroupNorm, and in streaming attends within chunks (<see cref="EstimateChannels"/>'s
/// <c>chunk</c>) and every earlier chunk.</remarks>
internal sealed class MatchaDecoder<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly int _inChannels;
    private readonly KaimingLinearLayer<T> _time1;
    private readonly KaimingLinearLayer<T> _time2;
    // Chatterbox Turbo's IntMeanFlow time mixer (Linear(2·time, time), no bias): mixes the start and end times' embeddings.
    private readonly KaimingLinearLayer<T>? _timeMixer;
    private readonly List<(ResnetBlock Resnet, List<TransformerBlock> Transformers, KaimingConv1DLayer<T> Down)> _downs = new();
    private readonly List<(ResnetBlock Resnet, List<TransformerBlock> Transformers)> _mids = new();
    private readonly List<(ResnetBlock Resnet, List<TransformerBlock> Transformers, KaimingConv1DLayer<T> Up)> _ups = new();
    private readonly MatchaFeedForward _feedForward;
    private readonly bool _biasMask;
    private readonly Block _finalBlock;
    private readonly KaimingConv1DLayer<T> _finalProjection;
    private readonly bool _causal;
    // The causal convolutions (left-padded by kernel − 1 before running).
    private readonly HashSet<KaimingConv1DLayer<T>> _causalConvs = new();

    /// <param name="blocksPerLevel">Transformer blocks after each ResNet block (Matcha: 1).</param>
    /// <param name="feedForward">The Transformer blocks' feed-forward activation (Matcha: SnakeBeta).</param>
    /// <param name="biasMask">Mask padded keys with −1e10 (CosyVoice's <c>mask_to_bias</c>) instead of adding the 0/1
    /// frame mask to the logits as Matcha does.</param>
    /// <param name="causal">CosyVoice 2's <c>CausalConditionalDecoder</c> (needs <paramref name="biasMask"/>).</param>
    /// <param name="meanFlow">Chatterbox Turbo's mean-flow estimator (IntMeanFlow, arXiv 2510.07979): it also reads the
    /// step's end time r, whose embedding a time mixer combines with t's (initialized to pass t's through, §3.3).</param>
    public MatchaDecoder(IEngine engine, int inChannels, int outChannels, int[] channels, double dropout, int headDim,
        int heads, int midBlocks, int blocksPerLevel = 1, MatchaFeedForward feedForward = MatchaFeedForward.SnakeBeta,
        bool biasMask = false, bool causal = false, bool meanFlow = false)
    {
        if (blocksPerLevel < 1) throw new ArgumentOutOfRangeException(nameof(blocksPerLevel), "Each level has at least one Transformer block.");
        if (causal && !biasMask) throw new ArgumentException("The causal decoder masks with mask_to_bias.", nameof(causal));
        _constructionEngine = engine;
        _inChannels = inChannels;
        _feedForward = feedForward;
        _biasMask = biasMask;
        _causal = causal;
        KaimingConv1DLayer<T> LastConv(int dim)
        {
            if (!causal) return Add(new KaimingConv1DLayer<T>(dim, dim, 3, 1, 1, false));
            var conv = Add(new KaimingConv1DLayer<T>(dim, dim, 3, 1, 0, false));
            _causalConvs.Add(conv);
            return conv;
        }
        List<TransformerBlock> Transformers(int dim) =>
            Enumerable.Range(0, blocksPerLevel).Select(_ => new TransformerBlock(this, dim, heads, headDim, dropout)).ToList();
        int timeDim = channels[0] * 4;
        _time1 = Add(new KaimingLinearLayer<T>(inChannels, timeDim, true));
        _time2 = Add(new KaimingLinearLayer<T>(timeDim, timeDim, true));
        if (meanFlow)
        {
            _timeMixer = Add(new KaimingLinearLayer<T>(2 * timeDim, timeDim, false));
            var identity = new double[timeDim * 2 * timeDim];                                    // torch [out, in]
            for (int i = 0; i < timeDim; i++) identity[i * 2 * timeDim + i] = 1;
            _timeMixer.LoadTorch(identity, null);
        }
        int output = inChannels;
        for (int i = 0; i < channels.Length; i++)
        {
            int input = output;
            output = channels[i];
            bool last = i == channels.Length - 1;
            _downs.Add((new ResnetBlock(this, input, output, timeDim), Transformers(output),
                last ? LastConv(output) : Add(new KaimingConv1DLayer<T>(output, output, 3, 2, 1, false))));
        }
        for (int i = 0; i < midBlocks; i++)
            _mids.Add((new ResnetBlock(this, channels[^1], output, timeDim), Transformers(output)));
        // Enumerable.Reverse explicitly: on net471 an array's .Reverse() binds to the in-place MemoryExtensions.Reverse.
        var up = Enumerable.Reverse(channels).Append(channels[0]).ToArray();
        for (int i = 0; i < up.Length - 1; i++)
        {
            bool last = i == up.Length - 2;
            _ups.Add((new ResnetBlock(this, 2 * up[i], up[i + 1], timeDim), Transformers(up[i + 1]),
                last
                    ? LastConv(up[i + 1])
                    : Add(new KaimingConv1DLayer<T>(up[i + 1], up[i + 1], 4, 2, 1, true))));
        }
        _finalBlock = new Block(this, up[^1], up[^1]);
        _finalProjection = Add(new KaimingConv1DLayer<T>(up[^1], outChannels, 1, 1, 0, false));
    }

    /// <summary>Every trainable layer, for registration with the owning model.</summary>
    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    /// <summary>The vector field at <paramref name="x"/> <c>[frames, mel]</c> given the aligned encoder output
    /// <paramref name="mu"/> <c>[frames, mel]</c> and time <paramref name="t"/>; <paramref name="mask"/> <c>[frames]</c>
    /// is 1 on real frames. <c>frames</c> must be divisible by 4.</summary>
    public Tensor<T> Estimate(Tensor<T> x, Tensor<T> mu, double t, Tensor<T> mask)
    {
        int frames = x.Shape[0];
        return EstimateChannels(_engine.Reshape(_engine.TensorTranspose(_engine.TensorConcatenate(new[] { x, mu }, 1)), new[] { 1, _inChannels, frames }),
            t, mask);
    }

    /// <summary>The vector field <c>[frames, out]</c> of an input already stacked on channels, <c>[1, in, frames]</c>
    /// (CosyVoice stacks x, μ, the speaker embedding repeated over frames, and the prompt condition).</summary>
    /// <param name="chunk">Streaming attention chunk (CosyVoice 2's <c>static_chunk_size</c>); 0 attends everywhere.</param>
    /// <param name="r">A mean-flow estimator's step end time (required for one, refused otherwise).</param>
    public Tensor<T> EstimateChannels(Tensor<T> h, double t, Tensor<T> mask, int chunk = 0, double? r = null)
    {
        if (chunk > 0 && !_biasMask) throw new ArgumentException("Chunked attention needs mask_to_bias masking.", nameof(chunk));
        if ((_timeMixer is null) != (r is null))
            throw new ArgumentException(_timeMixer is null ? "Only a mean-flow estimator reads an end time." : "A mean-flow estimator needs the step's end time.", nameof(r));
        int frames = h.Shape[2];
        if (h.Shape[1] != _inChannels) throw new ArgumentException($"Expected {_inChannels} input channels.", nameof(h));
        var time = _time2.Forward(_engine.Swish(_time1.Forward(TimeEmbedding(t))));
        if (_timeMixer is not null)
        {
            var end = _time2.Forward(_engine.Swish(_time1.Forward(TimeEmbedding(r!.Value))));
            time = _timeMixer.Forward(_engine.TensorConcatenate(new[] { time, end }, 1));
        }

        var masks = new List<Tensor<T>> { mask };
        var hiddens = new List<Tensor<T>>();
        foreach (var (resnet, transformers, down) in _downs)
        {
            var m = masks[^1];
            h = resnet.Forward(h, m, time);
            foreach (var transformer in transformers) h = transformer.Forward(h, m, chunk);
            hiddens.Add(h);
            h = Convolve(down, Mask(h, m));
            masks.Add(Every2nd(m));
        }
        masks.RemoveAt(masks.Count - 1);
        var midMask = masks[^1];
        foreach (var (resnet, transformers) in _mids)
        {
            h = resnet.Forward(h, midMask, time);
            foreach (var transformer in transformers) h = transformer.Forward(h, midMask, chunk);
        }
        var upMask = mask;
        foreach (var (resnet, transformers, up) in _ups)
        {
            upMask = masks[^1];
            masks.RemoveAt(masks.Count - 1);
            var skip = hiddens[^1];
            hiddens.RemoveAt(hiddens.Count - 1);
            // CosyVoice's decoder crops the up path to the skip connection (x[:, :, :skip.shape[-1]]): an odd frame count
            // upsamples one frame long. Matcha's frames are a multiple of 4, where this changes nothing.
            if (h.Shape[2] != skip.Shape[2]) h = _engine.TensorSlice(h, new[] { 0, 0, 0 }, new[] { h.Shape[0], h.Shape[1], skip.Shape[2] });
            h = resnet.Forward(_engine.TensorConcatenate(new[] { h, skip }, 1), upMask, time);
            foreach (var transformer in transformers) h = transformer.Forward(h, upMask, chunk);
            h = Convolve(up, Mask(h, upMask));
        }
        h = _finalBlock.Forward(h, upMask);
        var output = Mask(_finalProjection.Forward(Mask(h, upMask)), mask);           // [1, mel, frames]
        return _engine.TensorTranspose(_engine.Reshape(output, new[] { output.Shape[1], frames }));
    }

    /// <summary>
    /// Loads a Matcha-style estimator's state (Matcha's <c>Decoder</c>, CosyVoice's <c>ConditionalDecoder</c>):
    /// <c>{prefix}time_mlp.linear_1/2</c>, <c>down_blocks</c>, <c>mid_blocks</c>, <c>up_blocks</c> (ResNet block,
    /// Transformer blocks, then the resampling convolution, nested as <c>.conv</c> except on the last level),
    /// <c>final_block</c> and <c>final_proj</c>. <paramref name="read"/> returns a tensor's values in PyTorch order;
    /// the shape it is given is empty (each layer checks its own size).
    /// </summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read, string prefix) =>
        LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read), prefix);

    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource read, string prefix)
    {
        _time1.LoadTorch(read, prefix + "time_mlp.linear_1.weight", prefix + "time_mlp.linear_1.bias");
        _time2.LoadTorch(read, prefix + "time_mlp.linear_2.weight", prefix + "time_mlp.linear_2.bias");
        _timeMixer?.LoadTorch(read, prefix + "time_embed_mixer.weight", null);
        void Resample(KaimingConv1DLayer<T> conv, string p, bool nested) =>
            conv.LoadTorch(read, p + (nested ? ".conv" : "") + ".weight", p + (nested ? ".conv" : "") + ".bias");
        for (int i = 0; i < _downs.Count; i++)
        {
            var (resnet, transformers, down) = _downs[i];
            string p = $"{prefix}down_blocks.{i}.";
            resnet.LoadTorch(read, p + "0.");
            for (int j = 0; j < transformers.Count; j++) transformers[j].LoadTorch(read, $"{p}1.{j}.");
            Resample(down, p + "2", i < _downs.Count - 1);
        }
        for (int i = 0; i < _mids.Count; i++)
        {
            var (resnet, transformers) = _mids[i];
            string p = $"{prefix}mid_blocks.{i}.";
            resnet.LoadTorch(read, p + "0.");
            for (int j = 0; j < transformers.Count; j++) transformers[j].LoadTorch(read, $"{p}1.{j}.");
        }
        for (int i = 0; i < _ups.Count; i++)
        {
            var (resnet, transformers, up) = _ups[i];
            string p = $"{prefix}up_blocks.{i}.";
            resnet.LoadTorch(read, p + "0.");
            for (int j = 0; j < transformers.Count; j++) transformers[j].LoadTorch(read, $"{p}1.{j}.");
            Resample(up, p + "2", i < _ups.Count - 1);
        }
        _finalBlock.LoadTorch(read, prefix + "final_block.");
        _finalProjection.LoadTorch(read, prefix + "final_proj.weight", prefix + "final_proj.bias");
    }

    // SinusoidalPosEmb(in_channels) of 1000·t: [sin, cos] over in_channels / 2 log-spaced frequencies.
    private Tensor<T> TimeEmbedding(double t)
    {
        int half = _inChannels / 2;
        double step = Math.Log(10000) / (half - 1);
        var embedding = new double[_inChannels];
        for (int i = 0; i < half; i++)
        {
            double angle = 1000.0 * t * Math.Exp(-step * i);
            embedding[i] = Math.Sin(angle);
            embedding[half + i] = Math.Cos(angle);
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(embedding), new[] { 1, _inChannels });
    }

    // A convolution, left-padded by kernel − 1 first when it is causal (CausalConv1d).
    private Tensor<T> Convolve(KaimingConv1DLayer<T> conv, Tensor<T> x) =>
        _causalConvs.Contains(conv) ? conv.Forward(PadLeft(x, 2)) : conv.Forward(x);

    private Tensor<T> PadLeft(Tensor<T> x, int count) =>
        _engine.TensorConcatenate(new[] { new Tensor<T>(new[] { x.Shape[0], x.Shape[1], count }), x }, 2);

    // mask [frames] broadcast over [1, channels, frames].
    private Tensor<T> Mask(Tensor<T> x, Tensor<T> mask)
        => _engine.TensorMultiply(x, _engine.TensorTile(_engine.Reshape(mask, new[] { 1, 1, mask.Length }), new[] { x.Shape[0], x.Shape[1], 1 }));

    private static Tensor<T> Every2nd(Tensor<T> mask)
    {
        int half = (mask.Length + 1) / 2;
        var source = mask.ToArray();
        var result = new T[half];
        for (int i = 0; i < half; i++) result[i] = source[2 * i];
        return new Tensor<T>(result, new[] { half });
    }

    /// <summary>Conv(3) → GroupNorm(8) → Mish, with the input and output masked; causal (<c>CausalBlock1D</c>), a
    /// left-padded convolution and LayerNorm over the channels.</summary>
    private sealed class Block
    {
        private readonly MatchaDecoder<T> _owner;
        private readonly KaimingConv1DLayer<T> _conv;
        private readonly GroupNormalizationLayer<T>? _groupNorm;
        private readonly LayerNormalizationLayer<T>? _layerNorm;

        public Block(MatchaDecoder<T> owner, int dim, int dimOut)
        {
            _owner = owner;
            _conv = owner.Add(new KaimingConv1DLayer<T>(dim, dimOut, 3, 1, owner._causal ? 0 : 1, false));
            if (owner._causal)
            {
                owner._causalConvs.Add(_conv);
                _layerNorm = owner.Add(new LayerNormalizationLayer<T>(dimOut, 1e-5));
            }
            else
            {
                _groupNorm = owner.Add(new GroupNormalizationLayer<T>(8, dimOut, 1e-5));
            }
        }

        public Tensor<T> Forward(Tensor<T> x, Tensor<T> mask)
        {
            var engine = _owner._engine;
            var h = _owner.Convolve(_conv, _owner.Mask(x, mask));
            int channels = h.Shape[1], frames = h.Shape[2];
            h = _layerNorm is not null
                ? engine.Reshape(engine.TensorTranspose(_layerNorm.Forward(engine.TensorTranspose(engine.Reshape(h, new[] { channels, frames })))),
                    new[] { 1, channels, frames })
                : engine.Reshape((_groupNorm ?? throw new InvalidOperationException("A block has a norm.")).Forward(
                    engine.Reshape(h, new[] { 1, channels, 1, frames })), new[] { 1, channels, frames });
            return _owner.Mask(engine.Mish(h), mask);
        }

        /// <summary>Loads <c>{p}block.0</c> (the convolution) and <c>{p}block.1</c> (the GroupNorm), or the causal
        /// block's <c>{p}block.2</c> (the LayerNorm, after a transpose).</summary>
        public void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource read, string p)
        {
            _conv.LoadTorch(read, p + "block.0.weight", p + "block.0.bias");
            if (_layerNorm is not null)
                CodecBased.TorchParameters.LayerNorm(_owner._engine, _layerNorm, read, p + "block.2.weight", p + "block.2.bias");
            else
                (_groupNorm ?? throw new InvalidOperationException("A block has a norm.")).LoadAffine(read, p + "block.1.weight", p + "block.1.bias");
        }
    }

    /// <summary>Block → + Linear(Mish(time)) → Block, plus a 1×1 convolution of the masked input.</summary>
    private sealed class ResnetBlock
    {
        private readonly MatchaDecoder<T> _owner;
        private readonly KaimingLinearLayer<T> _timeProjection;
        private readonly Block _block1;
        private readonly Block _block2;
        private readonly KaimingConv1DLayer<T> _residual;
        private readonly int _dimOut;

        public ResnetBlock(MatchaDecoder<T> owner, int dim, int dimOut, int timeDim)
        {
            _owner = owner;
            _dimOut = dimOut;
            _timeProjection = owner.Add(new KaimingLinearLayer<T>(timeDim, dimOut, true));
            _block1 = new Block(owner, dim, dimOut);
            _block2 = new Block(owner, dimOut, dimOut);
            _residual = owner.Add(new KaimingConv1DLayer<T>(dim, dimOut, 1, 1, 0, false));
        }

        public Tensor<T> Forward(Tensor<T> x, Tensor<T> mask, Tensor<T> time)
        {
            var engine = _owner._engine;
            var h = _block1.Forward(x, mask);
            var shift = engine.Reshape(_timeProjection.Forward(engine.Mish(time)), new[] { 1, _dimOut, 1 });
            h = engine.TensorAdd(h, engine.TensorTile(shift, new[] { 1, 1, h.Shape[2] }));
            h = _block2.Forward(h, mask);
            return engine.TensorAdd(h, _residual.Forward(_owner.Mask(x, mask)));
        }

        /// <summary>Loads Matcha's <c>ResnetBlock1D</c>: <c>mlp.1</c>, <c>block1</c>, <c>block2</c>, <c>res_conv</c>.</summary>
        public void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource read, string p)
        {
            _timeProjection.LoadTorch(read, p + "mlp.1.weight", p + "mlp.1.bias");
            _block1.LoadTorch(read, p + "block1.");
            _block2.LoadTorch(read, p + "block2.");
            _residual.LoadTorch(read, p + "res_conv.weight", p + "res_conv.bias");
        }
    }

    /// <summary>diffusers' BasicTransformerBlock as Matcha configures it: pre-norm self-attention (no QKV bias, an
    /// output projection then dropout) and a pre-norm feed-forward (SnakeBeta to 4·dim, dropout, linear), each residual.</summary>
    private sealed class TransformerBlock
    {
        private readonly MatchaDecoder<T> _owner;
        private readonly int _dim;
        private readonly int _heads;
        private readonly int _headDim;
        private readonly LayerNormalizationLayer<T> _norm1;
        private readonly KaimingLinearLayer<T> _query;
        private readonly KaimingLinearLayer<T> _key;
        private readonly KaimingLinearLayer<T> _value;
        private readonly KaimingLinearLayer<T> _out;
        private readonly LayerNormalizationLayer<T> _norm3;
        private readonly SnakeBetaLayer<T>? _ffSnake;
        private readonly KaimingLinearLayer<T>? _ffGelu;
        private readonly KaimingLinearLayer<T> _ffOut;
        private readonly DropoutLayer<T>? _dropout;

        public TransformerBlock(MatchaDecoder<T> owner, int dim, int heads, int headDim, double dropout)
        {
            _owner = owner;
            _dim = dim;
            _heads = heads;
            _headDim = headDim;
            int inner = heads * headDim;
            _norm1 = owner.Add(new LayerNormalizationLayer<T>(dim, 1e-5));
            _query = owner.Add(new KaimingLinearLayer<T>(dim, inner, false));
            _key = owner.Add(new KaimingLinearLayer<T>(dim, inner, false));
            _value = owner.Add(new KaimingLinearLayer<T>(dim, inner, false));
            _out = owner.Add(new KaimingLinearLayer<T>(inner, dim, true));
            _norm3 = owner.Add(new LayerNormalizationLayer<T>(dim, 1e-5));
            if (owner._feedForward == MatchaFeedForward.SnakeBeta) _ffSnake = owner.Add(new SnakeBetaLayer<T>(dim, 4 * dim));
            else _ffGelu = owner.Add(new KaimingLinearLayer<T>(dim, 4 * dim, true));
            _ffOut = owner.Add(new KaimingLinearLayer<T>(4 * dim, dim, true));
            _dropout = dropout > 0 ? owner.Add(new DropoutLayer<T>(dropout)) : null;
        }

        // x [1, dim, frames] channels-first; returns the same layout.
        public Tensor<T> Forward(Tensor<T> x, Tensor<T> mask, int chunk = 0)
        {
            var engine = _owner._engine;
            int frames = x.Shape[2];
            var h = engine.TensorTranspose(engine.Reshape(x, new[] { _dim, frames }));           // [frames, dim]

            var normed = _norm1.Forward(h);
            var q = _query.Forward(normed);
            var k = _key.Forward(normed);
            var v = _value.Forward(normed);
            // Matcha: diffusers adds the float 0/1 key mask to the logits. CosyVoice: mask_to_bias, (1 − mask) · −1e10.
            var keyMask = _owner._biasMask
                ? engine.TensorMultiplyScalar(engine.TensorAddScalar(engine.TensorNegate(mask), NumOps.One), NumOps.FromDouble(-1e10))
                : mask;
            var additiveMask = engine.TensorTile(engine.Reshape(keyMask, new[] { 1, frames }), new[] { frames, 1 });
            if (chunk > 0)
            {
                // add_optional_chunk_mask: key j is visible to query i when it is a real frame and j < (i / chunk + 1)·chunk;
                // mask_to_bias then puts −1e10 on every hidden key.
                var real = ConversionsHelper.ToDoubles<T>(mask.ToArray().AsSpan(0, frames));
                var biasValues = new T[frames * frames];
                var hidden = NumOps.FromDouble(-1e10);
                for (int i = 0; i < frames; i++)
                {
                    int end = Math.Min(frames, (i / chunk + 1) * chunk);
                    for (int j = 0; j < frames; j++)
                        if (j >= end || real[j] == 0) biasValues[i * frames + j] = hidden;
                }
                additiveMask = new Tensor<T>(biasValues, new[] { frames, frames });
            }
            var heads = new Tensor<T>[_heads];
            for (int i = 0; i < _heads; i++)
            {
                var qh = engine.TensorSlice(q, new[] { 0, i * _headDim }, new[] { frames, _headDim });
                var kh = engine.TensorSlice(k, new[] { 0, i * _headDim }, new[] { frames, _headDim });
                var vh = engine.TensorSlice(v, new[] { 0, i * _headDim }, new[] { frames, _headDim });
                var logits = engine.TensorAdd(engine.TensorMultiplyScalar(engine.TensorMatMul(qh, engine.TensorTranspose(kh)),
                    NumOps.FromDouble(1.0 / Math.Sqrt(_headDim))), additiveMask);
                heads[i] = engine.TensorMatMul(engine.TensorSoftmax(logits, axis: 1), vh);
            }
            var attended = _out.Forward(_heads == 1 ? heads[0] : engine.TensorConcatenate(heads, 1));
            if (_dropout is not null) attended = _dropout.Forward(attended);
            h = engine.TensorAdd(h, attended);

            var normedFeed = _norm3.Forward(h);
            // diffusers GELU (approximate="none"): a linear map, then the exact GELU.
            var ff = _ffSnake is not null ? _ffSnake.Forward(normedFeed) : ActivationHelper.ExactGelu((_ffGelu ?? throw new InvalidOperationException("A GELU block has its linear map.")).Forward(normedFeed), engine);
            if (_dropout is not null) ff = _dropout.Forward(ff);
            h = engine.TensorAdd(h, _ffOut.Forward(ff));
            return engine.Reshape(engine.TensorTranspose(h), new[] { 1, _dim, frames });
        }

        /// <summary>Loads diffusers' <c>BasicTransformerBlock</c> names: <c>norm1</c>, <c>attn1.to_q/k/v</c>,
        /// <c>attn1.to_out.0</c>, <c>norm3</c>, <c>ff.net.0</c> (the GELU's <c>proj</c>, or SnakeBeta) and
        /// <c>ff.net.2</c>.</summary>
        public void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource read, string p)
        {
            var engine = _owner._engine;
            CodecBased.TorchParameters.LayerNorm(engine, _norm1, read, p + "norm1.weight", p + "norm1.bias");
            _query.LoadTorch(read, p + "attn1.to_q.weight", null);
            _key.LoadTorch(read, p + "attn1.to_k.weight", null);
            _value.LoadTorch(read, p + "attn1.to_v.weight", null);
            _out.LoadTorch(read, p + "attn1.to_out.0.weight", p + "attn1.to_out.0.bias");
            CodecBased.TorchParameters.LayerNorm(engine, _norm3, read, p + "norm3.weight", p + "norm3.bias");
            if (_ffGelu is not null)
                _ffGelu.LoadTorch(read, p + "ff.net.0.proj.weight", p + "ff.net.0.proj.bias");
            else
                (_ffSnake ?? throw new InvalidOperationException("The block has a feed-forward input.")).LoadTorch(read, p + "ff.net.0.");
            _ffOut.LoadTorch(read, p + "ff.net.2.weight", p + "ff.net.2.bias");
        }
    }
}
