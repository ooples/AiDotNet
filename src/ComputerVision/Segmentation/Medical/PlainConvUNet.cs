using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Builds the 2D or 3D layers the nnU-Net family shares (convolution, transposed convolution, instance norm,
/// LeakyReLU) and loads PyTorch weights into them.
/// </summary>
internal sealed class UNetLayerFactory<T>
{
    /// <param name="spatialDims">2 for images <c>[B, C, H, W]</c>, 3 for volumes <c>[B, C, D, H, W]</c>.</param>
    internal UNetLayerFactory(int spatialDims)
    {
        if (spatialDims != 2 && spatialDims != 3) throw new ArgumentOutOfRangeException(nameof(spatialDims));
        SpatialDims = spatialDims;
    }

    internal int SpatialDims { get; }

    /// <summary>A convolution with a bias and no activation (<c>nn.Conv2d</c> / <c>nn.Conv3d</c>).</summary>
    internal LayerBase<T> Convolution(int outputChannels, int kernel, int stride, int padding)
    {
        IActivationFunction<T> linear = new IdentityActivation<T>();
        return SpatialDims == 2
            ? new ConvolutionalLayer<T>(outputChannels, kernel, stride, padding, linear,
                initializationStrategy: null, nonlinearityForInit: null, groups: 1, biasMode: BiasMode.Always)
            : new Conv3DLayer<T>(outputChannels, kernel, stride, padding, linear);
    }

    /// <summary>A transposed convolution whose kernel equals its stride, with a bias (<c>nn.ConvTranspose*d</c>).</summary>
    internal LayerBase<T> TransposedConvolution(int outputChannels, int stride)
    {
        IActivationFunction<T> linear = new IdentityActivation<T>();
        return SpatialDims == 2
            ? new DeconvolutionalLayer<T>(outputChannels, stride, stride, 0, linear)
            : new Conv3DTransposeLayer<T>(outputChannels, stride, stride, linear);
    }

    /// <summary>Affine instance normalization (<c>nn.InstanceNorm*d(c, eps, affine=True)</c>).</summary>
    internal static LayerBase<T> InstanceNorm(int channels, double epsilon = 1e-5)
        => new InstanceNormalizationLayer<T>(channels, epsilon, affine: true);

    /// <summary><c>nn.LeakyReLU(0.01)</c>.</summary>
    internal static LayerBase<T> LeakyReLU(double slope = 0.01)
        => new ActivationLayer<T>((IActivationFunction<T>)new LeakyReLUActivation<T>(slope));

    /// <summary>
    /// Loads <c>{prefix}.weight</c> and <c>{prefix}.bias</c> into a layer made by this factory;
    /// <paramref name="transposedStride"/> is a 3D transposed convolution's stride.
    /// </summary>
    internal static void LoadConvolution(TorchTensorSource source, LayerBase<T> layer, string prefix, int transposedStride = 2)
    {
        switch (layer)
        {
            case ConvolutionalLayer<T> conv:
                CopyAll(source, prefix + ".weight", conv.GetFilters());
                CopyAll(source, prefix + ".bias", conv.GetBiases() ?? throw new InvalidOperationException("The convolution has no bias."));
                break;
            case Conv3DLayer<T> conv3:
                CopyAll(source, prefix + ".weight", conv3.GetFilters());
                CopyAll(source, prefix + ".bias", conv3.GetBiases());
                break;
            case DeconvolutionalLayer<T> deconv:
                // [in, out, K, K]: the layout PyTorch stores.
                CopyAll(source, prefix + ".weight", deconv.GetKernelTensor());
                CopyAll(source, prefix + ".bias", deconv.GetBiasTensor());
                break;
            case Conv3DTransposeLayer<T> up3:
                LoadTransposed3D(source, up3, prefix, transposedStride);
                break;
            case DepthwiseConv3DLayer<T> depthwise:
                CopyAll(source, prefix + ".weight", depthwise.GetKernelTensor());
                CopyAll(source, prefix + ".bias", depthwise.GetBiasTensor());
                break;
            case InstanceNormalizationLayer<T> norm:
                CopyAll(source, prefix + ".weight", norm.GetGammaTensor());
                CopyAll(source, prefix + ".bias", norm.GetBetaTensor());
                break;
            default:
                throw new NotSupportedException($"No PyTorch weight mapping for {layer.GetType().Name} at {prefix}.");
        }
    }

    /// <summary>
    /// Loads a 1x1 <c>nn.ConvTranspose*d</c> (weight <c>[in, out, 1, ...]</c>) into a 1x1 convolution
    /// (<c>[out, in, 1, ...]</c>), which computes the same map on the same (or zero-inserted) input.
    /// </summary>
    internal static void LoadPointwiseTransposed(TorchTensorSource source, LayerBase<T> layer, string prefix)
    {
        var (kernel, bias) = KernelAndBias(layer);
        int outputs = kernel.Shape[0], inputs = kernel.Shape[1];
        var stored = kernel.Shape.ToArray();
        stored[0] = inputs;
        stored[1] = outputs;
        var weight = source.Read(prefix + ".weight", stored);
        var transposed = new double[weight.Length];
        for (int i = 0; i < inputs; i++)
            for (int o = 0; o < outputs; o++)
                transposed[o * inputs + i] = weight[i * outputs + o];
        Write(transposed, kernel);
        CopyAll(source, prefix + ".bias", bias);
    }

    /// <summary>
    /// Loads a depthwise <c>nn.ConvTranspose*d</c> (weight <c>[C, 1, k, ...]</c>) into the depthwise convolution
    /// that computes it over the zero-inserted input: the same filters flipped along every spatial axis.
    /// </summary>
    internal static void LoadFlippedTransposedDepthwise(TorchTensorSource source, LayerBase<T> layer, string prefix)
    {
        var (kernel, bias) = KernelAndBias(layer);
        var shape = kernel.Shape.ToArray();
        var weight = source.Read(prefix + ".weight", shape);
        int spatial = 1;
        for (int a = 2; a < shape.Length; a++) spatial *= shape[a];
        var flipped = new double[weight.Length];
        // Reversing the flat spatial index reverses every spatial axis at once.
        for (int c = 0; c < weight.Length / spatial; c++)
            for (int i = 0; i < spatial; i++)
                flipped[c * spatial + i] = weight[c * spatial + spatial - 1 - i];
        Write(flipped, kernel);
        CopyAll(source, prefix + ".bias", bias);
    }

    private static (Tensor<T> Kernel, Tensor<T> Bias) KernelAndBias(LayerBase<T> layer) => layer switch
    {
        ConvolutionalLayer<T> conv => (conv.GetFilters(), conv.GetBiases() ?? throw new InvalidOperationException("The convolution has no bias.")),
        Conv3DLayer<T> conv3 => (conv3.GetFilters(), conv3.GetBiases()),
        DepthwiseConv3DLayer<T> depthwise => (depthwise.GetKernelTensor(), depthwise.GetBiasTensor()),
        _ => throw new NotSupportedException($"{layer.GetType().Name} is not a convolution."),
    };

    private static void CopyAll(TorchTensorSource source, string name, Tensor<T> destination)
        => source.CopyTo(name, destination.Shape.ToArray(), destination);

    // ConvTranspose3d(k = s) weight [in, out, s, s, s] -> the layer's 1x1x1 projection [out·s³, in] whose row
    // ((o·s + w)·s + h)·s + d is output channel o at block position (d, h, w); every row of o takes bias[o].
    private static void LoadTransposed3D(TorchTensorSource source, Conv3DTransposeLayer<T> layer, string prefix, int stride)
    {
        var kernels = layer.GetKernelTensor();
        var biases = layer.GetBiasTensor();
        int rows = kernels.Shape[0], input = kernels.Shape[1];
        if (stride <= 0 || rows % (stride * stride * stride) != 0)
            throw new ArgumentException($"{rows} projection rows do not split into stride {stride} blocks.", nameof(stride));
        int s = stride, outputChannels = rows / (s * s * s);
        var weight = source.Read(prefix + ".weight", new[] { input, outputChannels, s, s, s });
        var bias = biases.Length == 0 ? new double[outputChannels] : source.Read(prefix + ".bias", new[] { outputChannels });
        var projected = new double[rows * input];
        var projectedBias = new double[rows];
        for (int o = 0; o < outputChannels; o++)
            for (int w = 0; w < s; w++)
                for (int h = 0; h < s; h++)
                    for (int d = 0; d < s; d++)
                    {
                        int row = ((o * s + w) * s + h) * s + d;
                        projectedBias[row] = bias[o];
                        for (int i = 0; i < input; i++)
                            projected[row * input + i] = weight[(((i * outputChannels + o) * s + d) * s + h) * s + w];
                    }
        Write(projected, kernels);
        if (biases.Length > 0) Write(projectedBias, biases);
    }

    internal static void Write(double[] values, Tensor<T> destination)
    {
        if (values.Length != destination.Length)
            throw new ArgumentException($"Expected {destination.Length} values, got {values.Length}.", nameof(values));
        new Tensor<double>(values, destination.Shape.ToArray()).Cast<T>().Data.Span.CopyTo(destination.AsWritableSpan());
        // A write through the span changes the values behind the tensor's version; bumping it (as TorchTensorSource.CopyTo
        // does) drops any derived copy made before the load, such as a transposed kernel cached by a materializing forward.
        destination.IncrementVersion();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(destination);
    }
}

/// <summary>
/// dynamic_network_architectures' <c>ConvDropoutNormReLU</c> without dropout: convolution, instance norm, LeakyReLU.
/// </summary>
internal sealed class ConvNormNonlin<T>
{
    private readonly LayerBase<T> _conv;
    private readonly LayerBase<T> _norm;
    private readonly LayerBase<T> _nonlin;

    internal ConvNormNonlin(UNetLayerFactory<T> factory, int outputChannels, int kernel, int stride, List<LayerBase<T>> layers)
    {
        _conv = factory.Convolution(outputChannels, kernel, stride, (kernel - 1) / 2);
        _norm = UNetLayerFactory<T>.InstanceNorm(outputChannels);
        _nonlin = UNetLayerFactory<T>.LeakyReLU();
        layers.Add(_conv);
        layers.Add(_norm);
        layers.Add(_nonlin);
    }

    internal Tensor<T> Forward(Tensor<T> x) => _nonlin.Forward(_norm.Forward(_conv.Forward(x)));

    /// <summary>Loads <c>{prefix}.conv</c> and <c>{prefix}.norm</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        UNetLayerFactory<T>.LoadConvolution(source, _conv, prefix + ".conv");
        UNetLayerFactory<T>.LoadConvolution(source, _norm, prefix + ".norm");
    }
}

/// <summary>
/// dynamic_network_architectures' <c>PlainConvUNet</c> (the nnU-Net default network; Isensee et al. 2021): per
/// resolution stage, a stack of <see cref="ConvNormNonlin{T}"/> whose first convolution carries the stage's stride;
/// a decoder that, per stage, upsamples with a transposed convolution (kernel = stride), concatenates the encoder's
/// skip and runs another stack; and a 1x1 segmentation convolution after every decoder stage (deep supervision),
/// of which inference uses only the last, full-resolution one.
/// </summary>
internal sealed class PlainConvUNet<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "nnU-Net");

    private readonly UNetLayerFactory<T> _factory;
    private readonly ConvNormNonlin<T>[][] _encoder;
    private readonly LayerBase<T>[] _upsample;
    private readonly ConvNormNonlin<T>[][] _decoder;
    private readonly LayerBase<T>[] _segmentation;

    /// <param name="spatialDims">2 or 3.</param>
    /// <param name="features">Channels per resolution stage.</param>
    /// <param name="strides">Stride of each stage's first convolution (1 for the first stage).</param>
    /// <param name="convsPerStage">Convolutions per encoder stage.</param>
    /// <param name="convsPerDecoderStage">Convolutions per decoder stage (one fewer entries than stages).</param>
    /// <param name="numClasses">Segmentation classes.</param>
    /// <param name="layers">Receives every layer, encoder first, in forward order.</param>
    internal PlainConvUNet(int spatialDims, int[] features, int[] strides, int[] convsPerStage, int[] convsPerDecoderStage,
        int numClasses, List<LayerBase<T>> layers)
    {
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (strides is null) throw new ArgumentNullException(nameof(strides));
        if (convsPerStage is null) throw new ArgumentNullException(nameof(convsPerStage));
        if (convsPerDecoderStage is null) throw new ArgumentNullException(nameof(convsPerDecoderStage));
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        int stages = features.Length;
        if (stages < 2 || strides.Length != stages || convsPerStage.Length != stages || convsPerDecoderStage.Length != stages - 1)
            throw new ArgumentException("features, strides and convsPerStage need one entry per stage, the decoder one fewer.");
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        _factory = new UNetLayerFactory<T>(spatialDims);
        Features = (int[])features.Clone();
        Strides = (int[])strides.Clone();

        _encoder = new ConvNormNonlin<T>[stages][];
        for (int s = 0; s < stages; s++)
        {
            _encoder[s] = new ConvNormNonlin<T>[convsPerStage[s]];
            for (int j = 0; j < convsPerStage[s]; j++)
                _encoder[s][j] = new ConvNormNonlin<T>(_factory, features[s], 3, j == 0 ? strides[s] : 1, layers);
        }
        EncoderLayerCount = layers.Count;

        _upsample = new LayerBase<T>[stages - 1];
        _decoder = new ConvNormNonlin<T>[stages - 1][];
        _segmentation = new LayerBase<T>[stages - 1];
        for (int s = 0; s < stages - 1; s++)
        {
            int below = stages - 1 - s, skip = below - 1;
            _upsample[s] = _factory.TransposedConvolution(features[skip], strides[below]);
            layers.Add(_upsample[s]);
            _decoder[s] = new ConvNormNonlin<T>[convsPerDecoderStage[s]];
            for (int j = 0; j < convsPerDecoderStage[s]; j++)
                _decoder[s][j] = new ConvNormNonlin<T>(_factory, features[skip], 3, 1, layers);
            _segmentation[s] = _factory.Convolution(numClasses, 1, 1, 0);
            layers.Add(_segmentation[s]);
        }
    }

    internal int[] Features { get; }

    internal int[] Strides { get; }

    internal int SpatialDims => _factory.SpatialDims;

    /// <summary>Layers that belong to the encoder (the first ones added).</summary>
    internal int EncoderLayerCount { get; }

    /// <summary>The product of the strides: every spatial side must be a multiple of it.</summary>
    internal int Downsampling => Strides.Aggregate(1, (a, b) => a * b);

    /// <summary>The full-resolution logits <c>[B, classes, ...]</c>.</summary>
    internal Tensor<T> Forward(Tensor<T> input)
    {
        var outputs = ForwardDeepSupervision(input, deepSupervision: false);
        return outputs[0];
    }

    /// <summary>
    /// The decoder's logits, full resolution first (as the reference returns them with deep supervision), or only the
    /// full-resolution logits when <paramref name="deepSupervision"/> is false.
    /// </summary>
    internal IReadOnlyList<Tensor<T>> ForwardDeepSupervision(Tensor<T> input, bool deepSupervision = true)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != SpatialDims + 2)
            throw new ArgumentException($"Expected a rank-{SpatialDims + 2} batched input, got rank {input.Rank}.", nameof(input));
        int factor = Downsampling;
        for (int a = 2; a < input.Rank; a++)
            if (input.Shape[a] % factor != 0)
                throw new ArgumentException($"Every spatial side must be a multiple of {factor}; got {input.Shape[a]}.", nameof(input));

        var engine = AiDotNetEngine.Current;
        var skips = new Tensor<T>[_encoder.Length];
        var x = input;
        for (int s = 0; s < _encoder.Length; s++)
        {
            foreach (var block in _encoder[s]) x = block.Forward(x);
            skips[s] = x;
        }

        var outputs = new List<Tensor<T>>();
        for (int s = 0; s < _decoder.Length; s++)
        {
            x = _upsample[s].Forward(x);
            x = engine.TensorConcatenate(new[] { x, skips[_encoder.Length - 2 - s] }, axis: 1);
            foreach (var block in _decoder[s]) x = block.Forward(x);
            if (deepSupervision || s == _decoder.Length - 1) outputs.Add(_segmentation[s].Forward(x));
        }
        outputs.Reverse();
        return outputs;
    }

    /// <summary>Runs every layer once so the lazily shaped ones allocate their weights.</summary>
    internal void Materialize(int inputChannels)
    {
        var shape = new int[SpatialDims + 2];
        shape[0] = 1;
        shape[1] = inputChannels;
        for (int a = 2; a < shape.Length; a++) shape[a] = Downsampling;
        ForwardDeepSupervision(new Tensor<T>(shape));
    }

    /// <summary>Loads a <c>PlainConvUNet.state_dict()</c> (names <c>encoder.stages...</c>, <c>decoder...</c>).</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        for (int s = 0; s < _encoder.Length; s++)
            for (int j = 0; j < _encoder[s].Length; j++)
                _encoder[s][j].LoadTorchWeights(source, $"encoder.stages.{s}.0.convs.{j}");
        for (int s = 0; s < _decoder.Length; s++)
        {
            UNetLayerFactory<T>.LoadConvolution(source, _upsample[s], $"decoder.transpconvs.{s}", Strides[Strides.Length - 1 - s]);
            for (int j = 0; j < _decoder[s].Length; j++)
                _decoder[s][j].LoadTorchWeights(source, $"decoder.stages.{s}.convs.{j}");
            UNetLayerFactory<T>.LoadConvolution(source, _segmentation[s], $"decoder.seg_layers.{s}");
        }
    }

    /// <summary>
    /// nnU-Net's default plan for an isotropic patch: halve while every side stays at least 4 (the planner's minimum
    /// feature-map edge) and divisible by 2, with <c>min(32 · 2^s, cap)</c> channels per stage (cap 512 in 2D, 320 in
    /// 3D), stride 1 then 2, and two convolutions per stage on both paths.
    /// </summary>
    internal static (int[] Features, int[] Strides, int[] ConvsPerStage, int[] ConvsPerDecoderStage) Plan(
        int spatialDims, IReadOnlyList<int> patch)
    {
        if (patch is null || patch.Count == 0) throw new ArgumentException("The patch needs at least one side.", nameof(patch));
        int side = patch.Min();
        if (side < 8) throw new ArgumentOutOfRangeException(nameof(patch), "Every side must be at least 8.");
        int pools = 0;
        while (patch.All(p => (p >> pools) % 2 == 0 && (p >> (pools + 1)) >= 4)) pools++;
        // A U-Net needs at least one downsampling (an encoder stage below the input and a decoder stage with its
        // segmentation head); a patch that cannot be halved even once has no decoder to produce logits.
        if (pools == 0)
            throw new ArgumentException(
                $"The patch [{string.Join(", ", patch)}] cannot be halved (every side even, with at least 4 after halving), so the network would have no decoder.",
                nameof(patch));
        int cap = spatialDims == 2 ? 512 : 320;
        int stages = pools + 1;
        var features = Enumerable.Range(0, stages).Select(s => Math.Min(32 << Math.Min(s, 20), cap)).ToArray();
        var strides = Enumerable.Range(0, stages).Select(s => s == 0 ? 1 : 2).ToArray();
        return (features, strides, Enumerable.Repeat(2, stages).ToArray(), Enumerable.Repeat(2, stages - 1).ToArray());
    }
}
