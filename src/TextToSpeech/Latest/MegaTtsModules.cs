using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.TextToSpeech.Latest;

/// <summary>
/// fairseq's multi-head attention as NATSpeech builds it without biases (<c>MultiheadAttention(bias=False)</c>): one packed
/// input projection <c>[3h, h]</c>, queries scaled by the head width's inverse square root, padded keys and (for a decoder)
/// future positions masked out, and an output projection.
/// </summary>
internal sealed class MegaTtsAttention<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public MegaTtsAttention(IEngine engine, List<LayerBase<T>> layers, int width, int heads)
    {
        if (width % heads != 0) throw new ArgumentException("The width must divide by the heads.", nameof(heads));
        _constructionEngine = engine;
        Width = width;
        Heads = heads;
        InProjection = new BiasFreeLinearLayer<T>(width, 3 * width);
        OutProjection = new BiasFreeLinearLayer<T>(width, width);
        layers.Add(InProjection);
        layers.Add(OutProjection);
    }

    public int Width { get; }
    public int Heads { get; }
    public BiasFreeLinearLayer<T> InProjection { get; }
    public BiasFreeLinearLayer<T> OutProjection { get; }

    /// <summary>Self-attention over <c>[B, T, h]</c>; <paramref name="keyPadding"/> <c>[B, T]</c> true marks padding.</summary>
    public Tensor<T> Forward(Tensor<T> x, bool[,]? keyPadding, bool causal)
    {
        int b = x.Shape[0], t = x.Shape[1], h = Width, hd = h / Heads;
        var qkv = _engine.Reshape(InProjection.Forward(_engine.Reshape(x, new[] { b * t, h })), new[] { b, t, 3 * h });
        Tensor<T> Part(int p) => _engine.Reshape(_engine.TensorPermute(_engine.Reshape(_engine.TensorSlice(qkv, new[] { 0, 0, p * h }, new[] { b, t, h }),
            new[] { b, t, Heads, hd }), new[] { 0, 2, 1, 3 }), new[] { b * Heads, t, hd });
        var q = _engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(Math.Pow(hd, -0.5)));
        var scores = _engine.BatchMatMul(q, _engine.TensorPermute(Part(1), new[] { 0, 2, 1 }));
        if (causal || keyPadding is not null)
        {
            var biasValues = new T[b * Heads * t * t];
            var negative = NumOps.FromDouble(double.NegativeInfinity);
            for (int i = 0; i < b; i++)
                for (int n = 0; n < Heads; n++)
                    for (int r = 0; r < t; r++)
                        for (int c = 0; c < t; c++)
                            if ((causal && c > r) || (keyPadding is not null && keyPadding[i, c])) biasValues[((i * Heads + n) * t + r) * t + c] = negative;
            var bias = new Tensor<T>(biasValues, new[] { b * Heads, t, t });
            scores = _engine.TensorAdd(scores, bias);
        }
        var context = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), Part(2));
        var merged = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { b, Heads, t, hd }), new[] { 0, 2, 1, 3 }), new[] { b * t, h });
        return _engine.Reshape(OutProjection.Forward(merged), new[] { b, t, h });
    }

    public void LoadTorch(Func<string, double[]> read, string prefix) => LoadTorch(TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorch(TorchTensorSource source, string prefix)
    {
        TorchParameters.Linear(InProjection, Width, 3 * Width, source, $"{prefix}.in_proj_weight");
        TorchParameters.Linear(OutProjection, Width, Width, source, $"{prefix}.out_proj.weight");
    }
}

/// <summary>
/// NATSpeech's pre-norm Transformer layer: layer norm, self-attention and a residual, then layer norm, a feed-forward
/// convolution of kernel k to the filter width (4h unless given; scaled by k^−½, GELU) and a linear layer back, and a residual. An encoder layer
/// (<c>EncSALayer</c>) pads its convolution on both sides and zeroes padded positions; a decoder layer (<c>DecSALayer</c>
/// without encoder attention) attends causally and pads its convolution on the left.
/// </summary>
internal sealed class MegaTtsTransformerLayer<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public MegaTtsTransformerLayer(IEngine engine, List<LayerBase<T>> layers, int width, int heads, int kernel, bool decoder, int? filter = null)
    {
        _constructionEngine = engine;
        Width = width;
        Filter = filter ?? 4 * width;
        Kernel = kernel;
        Decoder = decoder;
        Norm1 = new LayerNormalizationLayer<T>(width, 1e-5);
        layers.Add(Norm1);
        Attention = new MegaTtsAttention<T>(engine, layers, width, heads);
        Norm2 = new LayerNormalizationLayer<T>(width, 1e-5);
        layers.Add(Norm2);
        Ffn1 = MegaTts3Ops.Conv(layers, width, Filter, kernel, padding: decoder ? 0 : kernel / 2);
        Ffn2 = MegaTts3Ops.Linear(layers, width);
    }

    public int Width { get; }
    public int Filter { get; }
    public int Kernel { get; }
    public bool Decoder { get; }
    public LayerNormalizationLayer<T> Norm1 { get; }
    public MegaTtsAttention<T> Attention { get; }
    public LayerNormalizationLayer<T> Norm2 { get; }
    public NormedConv1DLayer<T> Ffn1 { get; }
    public DenseLayer<T> Ffn2 { get; }

    /// <summary>The layer on <c>[B, T, h]</c>; <paramref name="nonPadding"/> <c>[B, T, 1]</c> (encoder only).</summary>
    public Tensor<T> Forward(Tensor<T> x, bool[,]? keyPadding, Tensor<T>? nonPadding)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int b = x.Shape[0], t = x.Shape[1];
        Tensor<T> Mask(Tensor<T> v) => nonPadding is null ? v : _engine.TensorMultiply(v, _engine.TensorBroadcastTo(nonPadding, v.Shape.ToArray()));
        x = Mask(_engine.TensorAdd(x, Attention.Forward(Norm1.Forward(x), keyPadding, Decoder)));
        var y = Norm2.Forward(x);
        if (Decoder)
            y = _engine.TensorConcatenate(new[] { new Tensor<T>(new[] { b, Kernel - 1, Width }), y }, 1);
        y = _engine.TensorMultiplyScalar(MegaTts3Ops.OverTime(_engine, Ffn1, y), ops.FromDouble(Math.Pow(Kernel, -0.5)));
        y = MegaTts3Ops.Rows(_engine, Ffn2, ActivationHelper.ExactGelu(y, _engine));
        return Mask(_engine.TensorAdd(x, y));
    }

    public void LoadTorch(IEngine engine, Func<string, double[]> read, string prefix) => LoadTorch(engine, TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorch(IEngine engine, TorchTensorSource source, string prefix)
    {
        TorchParameters.LayerNorm(engine, Norm1, source, $"{prefix}.layer_norm1.weight", $"{prefix}.layer_norm1.bias");
        Attention.LoadTorch(source, $"{prefix}.self_attn");
        string norm2 = Decoder ? "layer_norm3" : "layer_norm2";
        TorchParameters.LayerNorm(engine, Norm2, source, $"{prefix}.{norm2}.weight", $"{prefix}.{norm2}.bias");
        MegaTts3Ops.LoadConv(source, Ffn1, Decoder ? $"{prefix}.ffn.ffn_1.1" : $"{prefix}.ffn.ffn_1");
        MegaTts3Ops.LoadDense(engine, source, Ffn2, $"{prefix}.ffn.ffn_2", Filter, Width);
    }
}

/// <summary>NATSpeech's sinusoidal positions (<c>SinusoidalPositionalEmbedding</c>, padding index 0): position p ≥ 1 of
/// the non-padding tokens (padding takes zeros), sines then cosines.</summary>
internal static class MegaTtsPositions
{
    public static Tensor<T> Of<T>(bool[,] padding, int width)
    {
        int b = padding.GetLength(0), t = padding.GetLength(1);
        var positions = new double[b * t * width];                               // padded positions stay zero
        for (int i = 0; i < b; i++)
        {
            int p = 0;
            for (int j = 0; j < t; j++)
            {
                if (padding[i, j]) continue;
                Array.Copy(MegaTts3Ops.Sinusoid(++p, width), 0, positions, (i * t + j) * width, width);
            }
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(positions), new[] { b, t, width });
    }
}

/// <summary>NATSpeech's <c>FastSpeechEncoder</c>: token embeddings scaled by √h plus sinusoidal positions, encoder layers
/// with padding masked, and a final layer norm.</summary>
internal sealed class MegaTtsContentEncoder<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly DropoutLayer<T>? _embeddingDropout;

    public MegaTtsContentEncoder(IEngine engine, List<LayerBase<T>> layers, int vocabulary, int width, int layerCount, int heads, int kernel,
        int? filter = null, double dropout = 0)
    {
        _constructionEngine = engine;
        Width = width;
        if (!(dropout >= 0 && dropout < 1))
            throw new ArgumentOutOfRangeException(nameof(dropout), "Content dropout must be in [0, 1).");
        Embedding = TorchStart<T>.ScaledEmbedding(vocabulary, width);
        layers.Add(Embedding);
        if (dropout > 0)
        {
            _embeddingDropout = new DropoutLayer<T>(dropout);
            layers.Add(_embeddingDropout);
        }
        for (int i = 0; i < layerCount; i++) Layers.Add(new MegaTtsTransformerLayer<T>(engine, layers, width, heads, kernel, decoder: false, filter));
        FinalNorm = new LayerNormalizationLayer<T>(width, 1e-5);
        layers.Add(FinalNorm);
    }

    public int Width { get; }
    public TiedEmbeddingLayer<T> Embedding { get; }
    public List<MegaTtsTransformerLayer<T>> Layers { get; } = new();
    public LayerNormalizationLayer<T> FinalNorm { get; }

    /// <summary>The encoding <c>[B, L, h]</c> of tokens <c>[B, L]</c> (0 is padding).</summary>
    public Tensor<T> Forward(int[,] tokens)
    {
        int b = tokens.GetLength(0), l = tokens.GetLength(1);
        var ids = _engine.Reshape(TtsIdTensors.FromGrid<T>(tokens), new[] { b * l });
        var padding = new bool[b, l];
        var kept = new int[b * l];
        for (int i = 0; i < b; i++)
            for (int j = 0; j < l; j++)
            {
                padding[i, j] = tokens[i, j] == 0;
                kept[i * l + j] = padding[i, j] ? 0 : 1;
            }
        var nonPadding = TtsIdTensors.From<T>(kept, new[] { b, l, 1 });
        var x = _engine.TensorMultiplyScalar(_engine.Reshape(Embedding.Forward(ids), new[] { b, l, Width }), NumOps.FromDouble(Math.Sqrt(Width)));
        x = _engine.TensorAdd(x, MegaTtsPositions.Of<T>(padding, Width));
        if (_embeddingDropout is not null) x = _embeddingDropout.Forward(x);
        var mask = _engine.TensorBroadcastTo(nonPadding, new[] { b, l, Width });
        x = _engine.TensorMultiply(x, mask);
        foreach (var layer in Layers) x = _engine.TensorMultiply(layer.Forward(x, padding, nonPadding), mask);
        return _engine.TensorMultiply(FinalNorm.Forward(x), mask);
    }

    public void LoadTorch(IEngine engine, Func<string, double[]> read, string prefix) => LoadTorch(engine, TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorch(IEngine engine, TorchTensorSource source, string prefix)
    {
        Embedding.LoadTable(source, $"{prefix}.embed_tokens.weight");
        for (int i = 0; i < Layers.Count; i++) Layers[i].LoadTorch(engine, source, $"{prefix}.layers.{i}.op");
        TorchParameters.LayerNorm(engine, FinalNorm, source, $"{prefix}.layer_norm.weight", $"{prefix}.layer_norm.bias");
    }
}

/// <summary>NATSpeech's <c>DurationPredictor</c>: convolutions with ReLU and layer norm (padding zeroed after each), then a
/// linear layer and softplus: each token's duration in frames.</summary>
internal sealed class MegaTtsDurationPredictor<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public MegaTtsDurationPredictor(IEngine engine, List<LayerBase<T>> layers, int input, int channels, int layerCount, int kernel)
    {
        _constructionEngine = engine;
        for (int i = 0; i < layerCount; i++)
        {
            var conv = MegaTts3Ops.Conv(layers, i == 0 ? input : channels, channels, kernel, padding: kernel / 2);
            var norm = new LayerNormalizationLayer<T>(channels, 1e-5);
            layers.Add(norm);
            Layers.Add((conv, norm));
        }
        Output = MegaTts3Ops.Linear(layers, 1);
        Channels = channels;
    }

    public int Channels { get; }
    public List<(NormedConv1DLayer<T> Conv, LayerNormalizationLayer<T> Norm)> Layers { get; } = new();
    public DenseLayer<T> Output { get; }

    /// <summary>Durations <c>[B, L]</c> of encodings <c>[B, L, input]</c> (padding true where masked).</summary>
    public Tensor<T> Forward(Tensor<T> x, bool[,] padding)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int b = x.Shape[0], l = x.Shape[1];
        var keepValues = new T[b * l];
        T one = ops.One;
        for (int i = 0; i < b; i++)
            for (int j = 0; j < l; j++)
                if (!padding[i, j]) keepValues[i * l + j] = one;
        var keep = new Tensor<T>(keepValues, new[] { b, l, 1 });
        foreach (var (conv, norm) in Layers)
            x = _engine.TensorMultiply(norm.Forward(_engine.ReLU(MegaTts3Ops.OverTime(_engine, conv, x))), _engine.TensorBroadcastTo(keep, new[] { b, l, Channels }));
        var y = _engine.TensorMultiply(_engine.Softplus(MegaTts3Ops.Rows(_engine, Output, x)), keep);
        return _engine.Reshape(y, new[] { b, l });
    }

    public void LoadTorch(IEngine engine, Func<string, double[]> read, string prefix) => LoadTorch(engine, TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorch(IEngine engine, TorchTensorSource source, string prefix)
    {
        for (int i = 0; i < Layers.Count; i++)
        {
            MegaTts3Ops.LoadConv(source, Layers[i].Conv, $"{prefix}.conv.{i}.0");
            TorchParameters.LayerNorm(engine, Layers[i].Norm, source, $"{prefix}.conv.{i}.2.weight", $"{prefix}.conv.{i}.2.bias");
        }
        MegaTts3Ops.LoadDense(engine, source, Output, $"{prefix}.linear.0", Channels, 1);
    }
}

/// <summary>
/// NATSpeech's <c>ConvBlocks</c> with layer norm: residual blocks of n layers (layer norm, a kernel-k convolution to 2h
/// scaled by k^−½, GELU, a 1×1 convolution back, added; padded frames zeroed), a final layer norm and a post-net
/// convolution to the output width. Padding is where an input frame is all zeros.
/// </summary>
internal sealed class MegaTtsConvBlocks<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public MegaTtsConvBlocks(IEngine engine, List<LayerBase<T>> layers, int width, int outputs, int kernel, int blocks, int layersInBlock = 2,
        int postKernel = 3)
    {
        _constructionEngine = engine;
        Width = width;
        Kernel = kernel;
        for (int i = 0; i < blocks; i++)
        {
            var block = new List<(LayerNormalizationLayer<T>, NormedConv1DLayer<T>, NormedConv1DLayer<T>)>();
            for (int j = 0; j < layersInBlock; j++)
            {
                var norm = new LayerNormalizationLayer<T>(width, 1e-5);
                layers.Add(norm);
                block.Add((norm, MegaTts3Ops.Conv(layers, width, 2 * width, kernel, padding: (kernel - 1) / 2), MegaTts3Ops.Conv(layers, 2 * width, width, 1)));
            }
            Blocks.Add(block);
        }
        LastNorm = new LayerNormalizationLayer<T>(width, 1e-5);
        layers.Add(LastNorm);
        PostNet = MegaTts3Ops.Conv(layers, width, outputs, postKernel, padding: postKernel / 2);
        // NATSpeech's init_weights_func: Xavier-uniform weights beside PyTorch's bias.
        foreach (var conv in Blocks.SelectMany(b => b).SelectMany(l => new[] { l.Conv, l.Pointwise }).Append(PostNet))
        {
            var random = conv.RandomSeed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
            double bound = Math.Sqrt(6.0 / ((conv.InputChannels + conv.OutputChannels) * conv.TorchWeightShape[2]));
            conv.Reinitialize(() => bound * (2 * random.NextDouble() - 1), keepBias: true);
        }
    }

    public int Width { get; }
    public int Kernel { get; }
    public List<List<(LayerNormalizationLayer<T> Norm, NormedConv1DLayer<T> Conv, NormedConv1DLayer<T> Pointwise)>> Blocks { get; } = new();
    public LayerNormalizationLayer<T> LastNorm { get; }
    public NormedConv1DLayer<T> PostNet { get; }

    // 1 where a frame of [B, T, C] has any non-zero value.
    private Tensor<T> NonPadding(Tensor<T> x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var l1 = _engine.ReduceSum(_engine.TensorAbs(x), new[] { 2 }, keepDims: true);
        return _engine.StopGradient(_engine.TensorGreaterThan(l1, ops.Zero));
    }

    /// <summary>The stack on <c>[B, T, h]</c>: <c>[B, T, outputs]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> x, Tensor<T>? nonPadding = null)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        Tensor<T> Mask(Tensor<T> v, Tensor<T> m) => _engine.TensorMultiply(v, _engine.TensorBroadcastTo(m, v.Shape.ToArray()));
        var outer = nonPadding ?? NonPadding(x);
        foreach (var block in Blocks)
        {
            var inner = NonPadding(x);
            foreach (var (norm, conv, pointwise) in block)
            {
                var y = _engine.TensorMultiplyScalar(MegaTts3Ops.OverTime(_engine, conv, norm.Forward(x)), ops.FromDouble(Math.Pow(Kernel, -0.5)));
                y = MegaTts3Ops.OverTime(_engine, pointwise, ActivationHelper.ExactGelu(y, _engine));
                x = Mask(_engine.TensorAdd(x, y), inner);
            }
        }
        x = Mask(x, outer);
        x = Mask(LastNorm.Forward(x), outer);
        return Mask(MegaTts3Ops.OverTime(_engine, PostNet, x), outer);
    }

    public void LoadTorch(IEngine engine, Func<string, double[]> read, string prefix) => LoadTorch(engine, TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorch(IEngine engine, TorchTensorSource source, string prefix)
    {
        for (int i = 0; i < Blocks.Count; i++)
            for (int j = 0; j < Blocks[i].Count; j++)
            {
                var (norm, conv, pointwise) = Blocks[i][j];
                string p = $"{prefix}.res_blocks.{i}.blocks.{j}";
                TorchParameters.LayerNorm(engine, norm, source, $"{p}.0.weight", $"{p}.0.bias");
                MegaTts3Ops.LoadConv(source, conv, $"{p}.1");
                MegaTts3Ops.LoadConv(source, pointwise, $"{p}.4");
            }
        TorchParameters.LayerNorm(engine, LastNorm, source, $"{prefix}.last_norm.weight", $"{prefix}.last_norm.bias");
        MegaTts3Ops.LoadConv(source, PostNet, $"{prefix}.post_net1");
    }
}

/// <summary>
/// SyntaSpeech's multi-window mel discriminator (<c>MultiWindowDiscriminator</c>): for each window length, a window of the
/// mel spectrogram through three stride-2 3×3 convolutions (LeakyReLU 0.2, batch norm after the first two, with its eps
/// of 0.8) and a linear layer to one score; the scores summed.
/// </summary>
internal sealed class MegaTtsMelDiscriminator<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal sealed class Window
    {
        public int Length;
        public Conv2DLayer<T>[] Convs = new Conv2DLayer<T>[3];
        public BatchNormalizationLayer<T>[] Norms = new BatchNormalizationLayer<T>[2];
        public DenseLayer<T> Output = null!;
    }

    public MegaTtsMelDiscriminator(IEngine engine, List<LayerBase<T>> layers, int[] windows, int bins, int hidden)
    {
        _constructionEngine = engine;
        Bins = bins;
        Hidden = hidden;
        foreach (int length in windows)
        {
            if (length <= 0) throw new ArgumentOutOfRangeException(nameof(windows), "Each discriminator window must have a positive length.");
            var w = new Window { Length = length };
            int frames = length, frequencies = bins;
            for (int i = 0; i < 3; i++)
            {
                w.Convs[i] = new Conv2DLayer<T>(i == 0 ? 1 : hidden, hidden, 3, 3, 2, 2, 1, 1, true);
                layers.Add(w.Convs[i]);
                // A stride-two 3x3 convolution with padding one rounds each spatial dimension up.
                frames = 1 + (frames - 1) / 2;
                frequencies = 1 + (frequencies - 1) / 2;
            }
            for (int i = 0; i < 2; i++)
            {
                w.Norms[i] = new BatchNormalizationLayer<T>(hidden, epsilon: 0.8);
                layers.Add(w.Norms[i]);
            }
            w.Output = MegaTts3Ops.Linear(layers, 1);
            // SyntaSpeech flattens the entire window before its score projection. Reading parameters
            // before the first mel must see the same width as that projection's first forward.
            w.Output.ResolveFromShape(new[] { 1, checked(hidden * frames * frequencies) });
            Windows.Add(w);
        }
    }

    public int Bins { get; }
    public int Hidden { get; }
    public List<Window> Windows { get; } = new();

    /// <summary>
    /// The acoustic plan reads the discriminator weights before the discriminator optimizer writes them.
    /// Detach any copy shared with a snapshot before the acoustic trace captures its storage. Waiting
    /// until the discriminator update would leave the acoustic plan pointing at the snapshot on replay.
    /// </summary>
    internal static void PrepareForAlternatingUpdates(List<LayerBase<T>> layers)
    {
        foreach (var layer in layers)
        {
            var parameters = layer.GetTrainableParameters();
            for (int i = 0; i < parameters.Count; i++)
                if (parameters[i].HasPendingCopyOnWritePeer)
                    parameters[i].PrepareForInPlaceWrite();
        }
    }

    /// <summary>The summed score <c>[B]</c> of mels <c>[B, T, bins]</c> at the given window starts; null when the mel is
    /// shorter than a window (SyntaSpeech then skips the loss).</summary>
    public Tensor<T>? Forward(Tensor<T> mel, IReadOnlyList<int> starts)
    {
        int b = mel.Shape[0], t = mel.Shape[1];
        Tensor<T>? total = null;
        for (int k = 0; k < Windows.Count; k++)
        {
            var w = Windows[k];
            if (t - w.Length < 0) return null;
            var x = _engine.Reshape(_engine.TensorSlice(mel, new[] { 0, starts[k], 0 }, new[] { b, w.Length, Bins }), new[] { b, 1, w.Length, Bins });
            for (int i = 0; i < 3; i++)
            {
                x = w.Convs[i].Forward(x);
                x = _engine.LeakyReLU(x, NumOps.FromDouble(0.2));
                if (i < 2) x = w.Norms[i].Forward(x);
            }
            var score = w.Output.Forward(_engine.Reshape(x, new[] { b, x.Length / b }));
            total = total is null ? score : _engine.TensorAdd(total, score);
        }
        return total is null ? null : _engine.Reshape(total, new[] { b });
    }

    private void Copy(Tensor<T> target, TorchTensorSource source, string name)
    {
        source.CopyTo(name, Array.Empty<int>(), target);
        _engine.InvalidatePersistentTensor(target);
    }

    public void LoadTorch(Func<string, double[]> read, string prefix) => LoadTorch(TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorch(TorchTensorSource source, string prefix)
    {
        for (int k = 0; k < Windows.Count; k++)
        {
            var w = Windows[k];
            string p = $"{prefix}.discriminators.{k}";
            for (int i = 0; i < 3; i++)
            {
                Copy(w.Convs[i].Kernel, source, $"{p}.model.{i}.0.weight");
                Copy(w.Convs[i].Bias, source, $"{p}.model.{i}.0.bias");
            }
            for (int i = 0; i < 2; i++)
                TorchParameters.BatchNorm(w.Norms[i], source, $"{p}.model.{i}.3.", w.Convs[i].Bias.Length);
            var weight = source.Read($"{p}.adv_layer.weight", Array.Empty<int>());
            TorchParameters.Linear(_engine, w.Output, weight.Length, 1, weight, source.Read($"{p}.adv_layer.bias", new[] { 1 }));
        }
    }
}
