using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// The reference <c>ConvNormLayer</c>: a convolution without bias and with padding <c>(k - 1) / 2</c>, then BatchNorm
/// (PyTorch defaults: eps 1e-5, momentum 0.1), then an optional SiLU.
/// </summary>
internal sealed class RtdetrConvNorm<T> : CvParameterModule<T>
{
    private readonly int _outChannels;
    private readonly Conv2D<T> _conv;
    private readonly BatchNorm2D<T> _norm;
    private readonly SiLUActivation<T>? _activation;

    public RtdetrConvNorm(int inChannels, int outChannels, int kernelSize, int stride = 1, bool silu = false)
    {
        _outChannels = outChannels;
        _conv = new Conv2D<T>(inChannels, outChannels, kernelSize, stride, (kernelSize - 1) / 2, bias: false);
        _norm = new BatchNorm2D<T>(outChannels);
        _activation = silu ? new SiLUActivation<T>() : null;
    }

    public Tensor<T> Forward(Tensor<T> input)
    {
        var y = _norm.Forward(_conv.Forward(input));
        return _activation is null ? y : _activation.Activate(y);
    }

    public void SetTrainingMode(bool training) => _norm.SetTrainingMode(training);

    /// <summary>The live BatchNorm scale.</summary>
    internal Tensor<T> NormGamma => _norm.Gamma;

    /// <summary>The live BatchNorm shift (test access for controlled-weight fixtures).</summary>
    internal Tensor<T> NormBeta => _norm.Beta;

    /// <summary>Loads the convolution <paramref name="conv"/> and the batch norm <paramref name="norm"/>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string conv, string norm)
    {
        YoloTorchWeights.Copy(source, conv + ".weight", _conv.Layer.GetFilters());
        TorchParameters.BatchNorm(_norm.Layer, source, norm + ".", _outChannels);
    }

    /// <summary>Loads a reference <c>ConvNormLayer</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix) => LoadTorchWeights(source, prefix + ".conv", prefix + ".norm");

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() { yield return _conv; yield return _norm; }
}

/// <summary>The reference <c>RepVggBlock</c> in training form: <c>SiLU(ConvNorm3x3(x) + ConvNorm1x1(x))</c>.</summary>
internal sealed class RtdetrRepVggBlock<T> : CvParameterModule<T>
{
    private readonly RtdetrConvNorm<T> _conv3;
    private readonly RtdetrConvNorm<T> _conv1;
    private readonly SiLUActivation<T> _activation = new();

    public RtdetrRepVggBlock(int channels)
    {
        _conv3 = new RtdetrConvNorm<T>(channels, channels, 3);
        _conv1 = new RtdetrConvNorm<T>(channels, channels, 1);
    }

    public Tensor<T> Forward(Tensor<T> input)
        => _activation.Activate(AiDotNetEngine.Current.TensorAdd(_conv3.Forward(input), _conv1.Forward(input)));

    public void SetTrainingMode(bool training) { _conv3.SetTrainingMode(training); _conv1.SetTrainingMode(training); }

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _conv3.LoadTorchWeights(source, prefix + ".conv1");
        _conv1.LoadTorchWeights(source, prefix + ".conv2");
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() { yield return _conv3; yield return _conv1; }
}

/// <summary>
/// The reference <c>CSPRepLayer</c>: two 1x1 ConvNorm+SiLU branches of width <c>out * expansion</c>, one
/// through <c>numBlocks</c> RepVGG blocks. Their SUM goes through a final 1x1 ConvNorm+SiLU, which is the
/// identity when the hidden width equals the output width.
/// </summary>
internal sealed class RtdetrCspRepLayer<T> : CvParameterModule<T>
{
    private readonly RtdetrConvNorm<T> _conv1;
    private readonly RtdetrConvNorm<T> _conv2;
    private readonly List<RtdetrRepVggBlock<T>> _bottlenecks = new();
    private readonly RtdetrConvNorm<T>? _conv3;

    public RtdetrCspRepLayer(int inChannels, int outChannels, int numBlocks, double expansion)
    {
        int hidden = (int)(outChannels * expansion);
        _conv1 = new RtdetrConvNorm<T>(inChannels, hidden, 1, silu: true);
        _conv2 = new RtdetrConvNorm<T>(inChannels, hidden, 1, silu: true);
        for (int i = 0; i < numBlocks; i++) _bottlenecks.Add(new RtdetrRepVggBlock<T>(hidden));
        _conv3 = hidden != outChannels ? new RtdetrConvNorm<T>(hidden, outChannels, 1, silu: true) : null;
    }

    public Tensor<T> Forward(Tensor<T> input)
    {
        var x1 = _conv1.Forward(input);
        foreach (var block in _bottlenecks) x1 = block.Forward(x1);
        var sum = AiDotNetEngine.Current.TensorAdd(x1, _conv2.Forward(input));
        return _conv3 is null ? sum : _conv3.Forward(sum);
    }

    public void SetTrainingMode(bool training)
    {
        _conv1.SetTrainingMode(training);
        _conv2.SetTrainingMode(training);
        foreach (var block in _bottlenecks) block.SetTrainingMode(training);
        _conv3?.SetTrainingMode(training);
    }

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _conv1.LoadTorchWeights(source, prefix + ".conv1");
        _conv2.LoadTorchWeights(source, prefix + ".conv2");
        for (int i = 0; i < _bottlenecks.Count; i++) _bottlenecks[i].LoadTorchWeights(source, $"{prefix}.bottlenecks.{i}");
        _conv3?.LoadTorchWeights(source, prefix + ".conv3");
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        yield return _conv1;
        yield return _conv2;
        foreach (var block in _bottlenecks) yield return block;
        yield return _conv3;
    }
}

/// <summary>
/// AIFI, the reference <c>TransformerEncoderLayer</c>: post-norm with GELU. Self-attention uses
/// <c>q = k = src + pos</c> and <c>v = src</c>. Initialization is <c>nn.MultiheadAttention</c>'s: one Xavier matrix for the
/// in-projections with zero bias, and an out-projection with zero bias.
/// </summary>
internal sealed class RtdetrAifiLayer<T> : CvParameterModule<T>
{
    private readonly int _dModel;
    private readonly int _numHeads;
    private readonly DetrLinear<T> _query;
    private readonly DetrLinear<T> _key;
    private readonly DetrLinear<T> _value;
    private readonly DetrLinear<T> _output;
    private readonly LayerNorm<T> _norm1;
    private readonly DetrLinear<T> _linear1;
    private readonly DetrLinear<T> _linear2;
    private readonly LayerNorm<T> _norm2;

    // After the attention, inside and after the feed-forward block, and on the attention weights.
    private readonly List<LayerBase<T>> _dropouts = new();

    public RtdetrAifiLayer(int dModel, int numHeads, int feedForward, double dropout)
    {
        if (dModel % numHeads != 0) throw new ArgumentException($"{dModel} is not divisible by {numHeads} heads.", nameof(numHeads));
        _dModel = dModel;
        _numHeads = numHeads;
        _query = new DetrLinear<T>(dModel, dModel);
        _key = new DetrLinear<T>(dModel, dModel);
        _value = new DetrLinear<T>(dModel, dModel);
        foreach (var projection in new[] { _query, _key, _value }) projection.XavierUniformZeroBias(fanOut: 3 * dModel);
        _output = new DetrLinear<T>(dModel, dModel);
        _output.Bias.Fill(MathHelper.GetNumericOperations<T>().Zero);
        _norm1 = new LayerNorm<T>(dModel, 1e-5);
        _linear1 = new DetrLinear<T>(dModel, feedForward);
        _linear2 = new DetrLinear<T>(feedForward, dModel);
        _norm2 = new LayerNorm<T>(dModel, 1e-5);
        if (dropout > 0)
            for (int i = 0; i < 4; i++) _dropouts.Add(new DropoutLayer<T>(dropout));
    }

    internal IEnumerable<LayerBase<T>> Dropouts() => _dropouts;

    private Tensor<T> Drop(int index, Tensor<T> x) => _dropouts.Count == 0 ? x : _dropouts[index].Forward(x);

    public Tensor<T> Forward(Tensor<T> source, Tensor<T> position)
    {
        var engine = AiDotNetEngine.Current;
        var withPosition = engine.TensorAdd(source, position);
        var attended = Attend(_query.Forward(withPosition), _key.Forward(withPosition), _value.Forward(source));
        var x = _norm1.Forward(engine.TensorAdd(source, Drop(0, _output.Forward(attended))));
        // Exact (erf) GELU: the reference TransformerEncoderLayer uses nn.GELU(), not the tanh approximation.
        var hidden = Drop(1, ActivationHelper.ExactGelu(_linear1.Forward(x), engine));
        return _norm2.Forward(engine.TensorAdd(x, Drop(2, _linear2.Forward(hidden))));
    }

    private Tensor<T> Attend(Tensor<T> query, Tensor<T> key, Tensor<T> value)
    {
        int headDim = _dModel / _numHeads;
        double scale = 1.0 / Math.Sqrt(headDim);
        if (_dropouts.Count > 0)
            return CvTensorOps<T>.MultiHeadAttention(query, key, value, _numHeads, scale, weightTransform: weights => Drop(3, weights));

        var engine = AiDotNetEngine.Current;
        int batch = query.Shape[0], tokens = query.Shape[1];
        Tensor<T> Heads(Tensor<T> x) => engine.TensorPermute(engine.Reshape(x, new[] { batch, tokens, _numHeads, headDim }), new[] { 0, 2, 1, 3 });
        // #2312: the attention weights are discarded here, so the fused tape-aware kernel
        // computes the same attention without materializing the [B, heads, tokens, tokens]
        // score matrix that dominates encoder memory at detection token counts.
        var context = AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            ? engine.ScaledDotProductAttention(Heads(query), Heads(key), Heads(value), mask: null, scale: scale, out _)
            : engine.FlashAttention(Heads(query), Heads(key), Heads(value), scale, isCausal: false, out _, attentionBias: null);
        return engine.Reshape(engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { batch, tokens, _dModel });
    }

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        DetrAttention<T>.LoadTorchWeights(source, prefix + ".self_attn", _query, _key, _value, _output);
        _norm1.LoadTorchWeights(source, prefix + ".norm1");
        _linear1.LoadTorchWeights(source, prefix + ".linear1");
        _linear2.LoadTorchWeights(source, prefix + ".linear2");
        _norm2.LoadTorchWeights(source, prefix + ".norm2");
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        yield return _query; yield return _key; yield return _value; yield return _output;
        yield return _norm1; yield return _linear1; yield return _linear2; yield return _norm2;
    }

    /// <summary>
    /// <c>build_2d_sincos_position_embedding(w, h, dim, temperature)</c>: <c>[h * w, dim]</c> row by row, as the features are
    /// flattened, with the sines and cosines of the row and then those of the column.
    /// </summary>
    public static double[] SinCosPositionalEncoding(int width, int height, int dim, double temperature)
    {
        if (dim % 4 != 0) throw new ArgumentException("The 2-D sin-cos encoding needs a dimension divisible by 4.", nameof(dim));
        int quarter = dim / 4;
        var result = new double[width * height * dim];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int i = 0; i < quarter; i++)
                {
                    double omega = 1.0 / Math.Pow(temperature, (double)i / quarter);
                    int at = (((y * width) + x) * dim) + i;
                    result[at] = Math.Sin(y * omega);
                    result[at + quarter] = Math.Cos(y * omega);
                    result[at + (2 * quarter)] = Math.Sin(x * omega);
                    result[at + (3 * quarter)] = Math.Cos(x * omega);
                }
        return result;
    }
}

/// <summary>
/// The reference <c>HybridEncoder</c>:
/// <list type="bullet">
/// <item>A 1x1 ConvNorm projection of S3-S5.</item>
/// <item>AIFI (intra-scale transformer layers) on S5 only.</item>
/// <item>CCFM: a top-down FPN (1x1 lateral ConvNorm+SiLU, 2x nearest upsample, concat, CSPRepLayer),
/// then a bottom-up PAN (3x3 stride-2 ConvNorm+SiLU, concat, CSPRepLayer).</item>
/// </list>
/// </summary>
internal sealed class RtdetrHybridEncoder<T> : CvParameterModule<T>
{
    private readonly int _hidden;
    private readonly double _temperature;
    private readonly List<RtdetrConvNorm<T>> _inputProjections = new();
    private readonly List<RtdetrAifiLayer<T>> _aifi = new();
    private readonly List<RtdetrConvNorm<T>> _lateral = new();
    private readonly List<RtdetrCspRepLayer<T>> _fpn = new();
    private readonly List<RtdetrConvNorm<T>> _downsample = new();
    private readonly List<RtdetrCspRepLayer<T>> _pan = new();
    private (int Height, int Width, Tensor<T> Values)? _positions;

    public RtdetrHybridEncoder(IReadOnlyList<int> inChannels, RtdetrSettings settings)
    {
        if (inChannels.Count != 3) throw new ArgumentException("The hybrid encoder takes S3, S4 and S5.", nameof(inChannels));
        _hidden = settings.EncoderHidden;
        _temperature = settings.PositionalTemperature;
        foreach (int channels in inChannels) _inputProjections.Add(new RtdetrConvNorm<T>(channels, _hidden, 1));
        for (int i = 0; i < settings.EncoderLayers; i++)
            _aifi.Add(new RtdetrAifiLayer<T>(_hidden, settings.Heads, settings.EncoderFeedForward, settings.EncoderDropout));
        for (int i = 0; i < 2; i++)
        {
            _lateral.Add(new RtdetrConvNorm<T>(_hidden, _hidden, 1, silu: true));
            _fpn.Add(new RtdetrCspRepLayer<T>(2 * _hidden, _hidden, settings.EncoderBlocks, settings.EncoderExpansion));
            _downsample.Add(new RtdetrConvNorm<T>(_hidden, _hidden, 3, 2, silu: true));
            _pan.Add(new RtdetrCspRepLayer<T>(2 * _hidden, _hidden, settings.EncoderBlocks, settings.EncoderExpansion));
        }
    }

    /// <summary>
    /// The scales of the input projections' batch norms. The authors' weight-decay rules exempt norms by the word "norm" in
    /// their name, which these lack.
    /// </summary>
    internal IEnumerable<Tensor<T>> UnnamedNormScales() => _inputProjections.Select(projection => projection.NormGamma);

    public List<Tensor<T>> Forward(IReadOnlyList<Tensor<T>> features)
    {
        var engine = AiDotNetEngine.Current;
        var projected = features.Select((feature, i) => _inputProjections[i].Forward(feature)).ToList();

        if (_aifi.Count > 0)
        {
            int height = projected[2].Shape[2], width = projected[2].Shape[3];
            var tokens = CvTensorOps<T>.FlattenSpatial(projected[2]);
            var position = engine.TensorBroadcastTo(Positions(height, width), tokens.Shape.ToArray());
            foreach (var layer in _aifi) tokens = layer.Forward(tokens, position);
            projected[2] = CvTensorOps<T>.UnflattenSpatial(tokens, height, width);
        }

        // Top-down: inner = [S5']; for S4 then S3: lateral the coarse map, upsample, concat, fuse.
        var inner = new List<Tensor<T>> { projected[2] };
        for (int idx = 2; idx >= 1; idx--)
        {
            var high = _lateral[2 - idx].Forward(inner[0]);
            inner[0] = high;
            var low = projected[idx - 1];
            var up = CvTensorOps<T>.ResizeNearest(high, low.Shape[2], low.Shape[3]);
            inner.Insert(0, _fpn[2 - idx].Forward(engine.TensorConcatenate(new[] { up, low }, 1)));
        }

        // Bottom-up: downsample, concat with the next top-down map, fuse.
        var outs = new List<Tensor<T>> { inner[0] };
        for (int idx = 0; idx < 2; idx++)
        {
            var down = _downsample[idx].Forward(outs[outs.Count - 1]);
            outs.Add(_pan[idx].Forward(engine.TensorConcatenate(new[] { down, inner[idx + 1] }, 1)));
        }
        return outs;
    }

    private Tensor<T> Positions(int height, int width)
    {
        if (_positions is { } cached && cached.Height == height && cached.Width == width) return cached.Values;
        var values = new Tensor<double>(RtdetrAifiLayer<T>.SinCosPositionalEncoding(width, height, _hidden, _temperature),
            new[] { 1, height * width, _hidden }).Cast<T>();
        _positions = (height, width, values);
        return values;
    }

    public void SetTrainingMode(bool training)
    {
        foreach (var layer in _inputProjections.Concat(_lateral).Concat(_downsample)) layer.SetTrainingMode(training);
        foreach (var layer in _fpn.Concat(_pan)) layer.SetTrainingMode(training);
        foreach (var dropout in _aifi.SelectMany(layer => layer.Dropouts())) dropout.SetTrainingMode(training);
    }

    internal void LoadTorchWeights(TorchTensorSource source)
    {
        for (int i = 0; i < _inputProjections.Count; i++) _inputProjections[i].LoadTorchWeights(source, $"input_proj.{i}.0", $"input_proj.{i}.1");
        for (int i = 0; i < _aifi.Count; i++) _aifi[i].LoadTorchWeights(source, $"encoder.0.layers.{i}");
        for (int i = 0; i < 2; i++)
        {
            _lateral[i].LoadTorchWeights(source, $"lateral_convs.{i}");
            _fpn[i].LoadTorchWeights(source, $"fpn_blocks.{i}");
            _downsample[i].LoadTorchWeights(source, $"downsample_convs.{i}");
            _pan[i].LoadTorchWeights(source, $"pan_blocks.{i}");
        }
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => _inputProjections.Concat<IParameterSource<T>?>(_aifi).Concat(_lateral).Concat(_fpn).Concat(_downsample).Concat(_pan);
}
