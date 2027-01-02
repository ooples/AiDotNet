using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A 2-D convolution with optional weight or spectral normalization, stride, padding and depthwise grouping —
/// PyTorch's <c>Conv2d(...)</c>, <c>weight_norm(Conv2d(...))</c> and <c>spectral_norm(Conv2d(...))</c> as GAN encoders and
/// discriminators use them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The kernel V is initialized as PyTorch's default (U(−1/√fan_in, 1/√fan_in) with fan_in the input channels per group
/// times the kernel area), as is the bias. With weight normalization (Salimans and Kingma 2016) the kernel is
/// <c>W = g · V / ‖V‖</c> per output channel, g starting at ‖V‖. With spectral normalization (Miyato et al. 2018) the kernel is
/// <c>W = V / σ</c>, <c>σ = uᵀ V v</c> over V reshaped to <c>[out, in/groups · kh · kw]</c>; u and v (persistent buffers,
/// as in <c>torch.nn.utils.spectral_norm</c>) start from 15 power iterations, as PyTorch's current spectral-norm
/// parametrization starts, take one more on every training forward and stay fixed in evaluation. Groups are 1 or the channel count (a depthwise convolution). Input and output are
/// <c>[batch, channels, height, width]</c>.
/// </para>
/// <para><b>For Beginners:</b> An image-style convolution whose weights are kept at a controlled scale, which makes
/// adversarial training more stable.</para>
/// </remarks>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4, 8, 8",
    TestConstructorArgs = "4, 4, 3, 3, 1, 1, 1, 1, 1, AiDotNet.NeuralNetworks.Layers.ConvolutionNormalization.Spectral")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class NormedConv2DLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _in;
    private readonly int _out;
    private readonly int _kernelHeight;
    private readonly int _kernelWidth;
    private readonly int _strideHeight;
    private readonly int _strideWidth;
    private readonly int _paddingHeight;
    private readonly int _paddingWidth;
    private readonly int _groups;
    private readonly ConvolutionNormalization _normalization;
    private readonly bool _useBias;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;
    [Buffer]
    private Tensor<T> _u;
    [Buffer]
    private Tensor<T> _v;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Creates the layer.</summary>
    /// <param name="inChannels">Input channels.</param>
    /// <param name="outChannels">Output channels.</param>
    /// <param name="kernelHeight">Kernel height.</param>
    /// <param name="kernelWidth">Kernel width.</param>
    /// <param name="strideHeight">Vertical stride.</param>
    /// <param name="strideWidth">Horizontal stride.</param>
    /// <param name="paddingHeight">Zero padding above and below.</param>
    /// <param name="paddingWidth">Zero padding left and right.</param>
    /// <param name="groups">1, or the channel count for a depthwise convolution.</param>
    /// <param name="normalization">No, weight or spectral normalization of the kernel.</param>
    /// <param name="useBias">Whether the layer has a bias (true).</param>
    public NormedConv2DLayer([LayerState] int inChannels, [LayerState] int outChannels, [LayerState] int kernelHeight,
        [LayerState] int kernelWidth, [LayerState] int strideHeight, [LayerState] int strideWidth, [LayerState] int paddingHeight,
        [LayerState] int paddingWidth, [LayerState] int groups, [LayerState] ConvolutionNormalization normalization, [LayerState] bool useBias = true)
        : base(new[] { inChannels }, new[] { outChannels })
    {
        if (inChannels <= 0 || outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inChannels));
        if (kernelHeight <= 0 || kernelWidth <= 0 || strideHeight <= 0 || strideWidth <= 0 || paddingHeight < 0 || paddingWidth < 0)
            throw new ArgumentOutOfRangeException(nameof(kernelHeight));
        if (groups != 1 && (groups != inChannels || groups != outChannels))
            throw new ArgumentException("Groups are 1 or, for a depthwise convolution, the channel count.", nameof(groups));
        _in = inChannels;
        _out = outChannels;
        _kernelHeight = kernelHeight;
        _kernelWidth = kernelWidth;
        _strideHeight = strideHeight;
        _strideWidth = strideWidth;
        _paddingHeight = paddingHeight;
        _paddingWidth = paddingWidth;
        _groups = groups;
        _normalization = normalization;
        _useBias = useBias;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        int perGroup = inChannels / groups, fanIn = perGroup * kernelHeight * kernelWidth;
        double bound = 1.0 / Math.Sqrt(fanIn);
        _kernel = new Tensor<T>(new[] { outChannels, perGroup, kernelHeight, kernelWidth });
        AiDotNet.Helpers.ConversionsHelper.FillFromSamples(_kernel.AsWritableSpan(), () => (2 * random.NextDouble() - 1) * bound);
        _kernel.MarkModified();
        _bias = new Tensor<T>(new[] { outChannels });
        if (useBias)
        {
            AiDotNet.Helpers.ConversionsHelper.FillFromSamples(_bias.AsWritableSpan(), () => (2 * random.NextDouble() - 1) * bound);
            _bias.MarkModified();
        }
        _u = NormalizedGaussian(outChannels, random);
        _v = NormalizedGaussian(fanIn, random);
        // torch.nn.utils.parametrizations.spectral_norm runs 15 power iterations when it is registered, so a fresh
        // layer's σ estimate is already close to the largest singular value; the random u and v alone can make
        // uᵀ V v nearly zero and an untrained network's output enormous.
        if (normalization == ConvolutionNormalization.Spectral) PowerIterations(15);
        _gain = new Tensor<T>(new[] { outChannels });
        ComputeRowNormsIntoGain();

        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_gain, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    private Tensor<T> NormalizedGaussian(int length, Random random)
    {
        var values = new double[length];
        SeededNoiseTensors.WriteStandardNormal<double>(values, random);
        double norm = 0;
        foreach (double value in values) norm += value * value;
        double magnitude = Math.Max(Math.Sqrt(norm), 1e-12);
        for (int i = 0; i < length; i++) values[i] /= magnitude;
        return new Tensor<double>(values, new[] { length }).Cast<T>();
    }

    private void ComputeRowNormsIntoGain()
    {
        int rows = _out, per = _kernel.Length / rows;
        var kernelDoubles = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(_kernel.AsSpan());
        using (new NoGradScope<double>())
        {
            var matrix = new Tensor<double>(kernelDoubles, new[] { rows, per });
            var squared = Engine.TensorMultiply(matrix, matrix);
            var sumSq = Engine.ReduceSum(squared, new[] { 1 }, keepDims: false);
            var norms = Engine.TensorSqrt(sumSq);
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(norms.AsSpan(), _gain.AsWritableSpan());
            _gain.MarkModified();
        }
    }

    // Power iterations on the current kernel, updating u and v in place.
    private void PowerIterations(int count)
    {
        int rows = _out, per = _kernel.Length / rows;
        var uData = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(_u.AsSpan());
        var wData = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(_kernel.AsSpan());
        using (new NoGradScope<double>())
        {
            var uRow = new Tensor<double>(uData, new[] { 1, rows });
            var vRow = new Tensor<double>(new[] { 1, per });
            var wMat = new Tensor<double>(wData, new[] { rows, per });
            var wMatT = Engine.TensorTranspose(wMat);

            Tensor<double> Normalize(Tensor<double> vec, int length)
            {
                var norm = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(vec, vec), new[] { 1 }, keepDims: true));
                var safeNorm = Engine.TensorMax(norm, 1e-12);
                return Engine.TensorDivide(vec, Engine.TensorBroadcastTo(safeNorm, new[] { 1, length }));
            }

            for (int step = 0; step < count; step++)
            {
                vRow = Normalize(Engine.TensorMatMul(uRow, wMat), per);
                uRow = Normalize(Engine.TensorMatMul(vRow, wMatT), rows);
            }

            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(uRow.AsSpan(), _u.AsWritableSpan());
            _u.MarkModified();
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(vRow.AsSpan(), _v.AsWritableSpan());
            _v.MarkModified();
        }
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <summary>The kernel's shape in PyTorch's layout, <c>[out, in / groups, kh, kw]</c>.</summary>
    internal int[] TorchWeightShape => _kernel.Shape.ToArray();

    /// <summary>
    /// Loads a torch convolution straight from <paramref name="source"/>: the kernel <paramref name="weightName"/> in
    /// <see cref="TorchWeightShape"/> order (the direction <c>weight_v</c> of a weight-normalized one, with its gain
    /// <paramref name="gainName"/>, else each row's norm is its gain) and the bias <paramref name="biasName"/>.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, string? gainName, string? biasName)
    {
        if (_normalization == ConvolutionNormalization.Spectral)
            throw new ArgumentException("A spectrally normalized convolution loads its weight_u and weight_v too.");
        if (gainName is not null && _normalization != ConvolutionNormalization.Weight)
            throw new InvalidOperationException("A weight-norm gain loads only into a weight-normalized convolution.");
        source.CopyTo(weightName, TorchWeightShape, _kernel);
        if (biasName is not null)
        {
            if (!_useBias) throw new InvalidOperationException("The checkpoint has a bias but this convolution has none.");
            source.CopyTo(biasName, new[] { _bias.Length }, _bias);
        }
        if (gainName is not null) source.CopyTo(gainName, new[] { _out, 1, 1, 1 }, _gain);
        else ComputeRowNormsIntoGain();
        Engine.InvalidatePersistentTensor(_kernel);
        Engine.InvalidatePersistentTensor(_gain);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>
    /// Loads a PyTorch convolution: the weight in <see cref="TorchWeightShape"/> order (<c>weight_orig</c> for a spectrally
    /// normalized one, <c>weight_v</c> / <c>parametrizations.weight.original1</c> for a weight-normalized one), the bias;
    /// for weight normalization the gain <c>weight_g</c> / <c>original0</c> (one per output channel; without it the gain
    /// is ‖V‖, so W = V), and for spectral normalization the stored singular-vector estimates <c>weight_u</c> <c>[out]</c>
    /// and <c>weight_v</c> <c>[in/groups · kh · kw]</c>.
    /// </summary>
    internal void LoadTorchWeights(double[] weight, double[]? bias, double[]? u = null, double[]? v = null, double[]? gain = null)
    {
        if (weight.Length != _kernel.Length)
            throw new ArgumentException($"Expected {_kernel.Length} kernel values, got {weight.Length}.", nameof(weight));
        if (_normalization == ConvolutionNormalization.Spectral && (u is null || v is null))
            throw new ArgumentException("A spectrally normalized convolution loads its weight_u and weight_v too.");
        if (gain is not null && _normalization != ConvolutionNormalization.Weight)
            throw new InvalidOperationException("A weight-norm gain loads only into a weight-normalized convolution.");
        if (gain is not null && gain.Length != _out)
            throw new ArgumentException($"Expected {_out} gain values, got {gain.Length}.", nameof(gain));
        AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(weight, _kernel.AsWritableSpan());
        _kernel.MarkModified();
        if (bias is not null)
        {
            if (!_useBias) throw new InvalidOperationException("The checkpoint has a bias but this convolution has none.");
            if (bias.Length != _bias.Length) throw new ArgumentException($"Expected {_bias.Length} bias values.", nameof(bias));
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(bias, _bias.AsWritableSpan());
            _bias.MarkModified();
        }
        if (u is not null && v is not null)
        {
            if (u.Length != _u.Length || v.Length != _v.Length) throw new ArgumentException("The singular-vector estimates do not match the kernel.");
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(u, _u.AsWritableSpan());
            _u.MarkModified();
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(v, _v.AsWritableSpan());
            _v.MarkModified();
            Engine.InvalidatePersistentTensor(_u);
            Engine.InvalidatePersistentTensor(_v);
        }
        if (gain is not null)
        {
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(gain, _gain.AsWritableSpan());
            _gain.MarkModified();
        }
        else
            ComputeRowNormsIntoGain();
        Engine.InvalidatePersistentTensor(_kernel);
        Engine.InvalidatePersistentTensor(_gain);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>
    /// Loads a torch convolution straight from <paramref name="source"/> without a weight-norm gain: the kernel
    /// <paramref name="weightName"/> (a weight-normalized one takes it as its direction with gain ‖V‖, so W = V) and the
    /// bias <paramref name="biasName"/> (left as it is without one).
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, string? biasName) =>
        LoadTorchWeights(source, weightName, null, biasName);

    /// <summary>
    /// Loads a <c>spectral_norm</c> convolution straight from <paramref name="source"/>: the kernel
    /// <paramref name="weightName"/> (<c>weight_orig</c>), the bias <paramref name="biasName"/> (left as it is without one)
    /// and the stored singular-vector estimates <paramref name="uName"/> <c>[out]</c> and <paramref name="vName"/>
    /// <c>[in/groups · kh · kw]</c>.
    /// </summary>
    internal void LoadSpectralTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, string? biasName, string uName,
        string vName)
    {
        source.CopyTo(weightName, TorchWeightShape, _kernel);
        if (biasName is not null)
        {
            if (!_useBias) throw new InvalidOperationException("The checkpoint has a bias but this convolution has none.");
            source.CopyTo(biasName, new[] { _bias.Length }, _bias);
        }
        source.CopyTo(uName, new[] { _u.Length }, _u);
        source.CopyTo(vName, new[] { _v.Length }, _v);
        ComputeRowNormsIntoGain();
        Engine.InvalidatePersistentTensor(_u);
        Engine.InvalidatePersistentTensor(_v);
        Engine.InvalidatePersistentTensor(_kernel);
        Engine.InvalidatePersistentTensor(_gain);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>The effective kernel W.</summary>
    internal Tensor<T> Kernel()
    {
        if (_normalization == ConvolutionNormalization.None) return _kernel;
        int rows = _out, per = _kernel.Length / rows;
        var w = Engine.Reshape(_kernel, new[] { rows, per });
        if (_normalization == ConvolutionNormalization.Weight)
        {
            var norms = Engine.TensorPow(Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorMultiply(w, w), new[] { 1 }, keepDims: true),
                NumOps.FromDouble(1e-24)), NumOps.FromDouble(-0.5));                                          // [rows, 1]
            var scale = Engine.TensorTile(Engine.TensorMultiply(Engine.Reshape(_gain, new[] { rows, 1 }), norms), new[] { 1, per });
            return Engine.Reshape(Engine.TensorMultiply(w, scale), _kernel._shape);
        }
        // Miyato et al. 2018, Algorithm 1 (torch.nn.utils.spectral_norm): in training, one power iteration
        // on StopGradient(W) with accepted-step u/v state update:
        // v <- StopGradient(W)^T u / ||StopGradient(W)^T u||
        // u <- StopGradient(W) v / ||StopGradient(W) v||
        // sigma = u^T W v with u and v held constant. Evaluation uses the stored u and v unchanged.
        var u = Engine.Reshape(_u, new[] { 1, rows });
        Tensor<T> uNormed;
        Tensor<T> vNormed;

        if (IsTrainingMode)
        {
            var wDetached = Engine.StopGradient(w);
            var vUnnorm = Engine.TensorMatMul(u, wDetached);
            var vNormSq = Engine.ReduceSum(Engine.TensorMultiply(vUnnorm, vUnnorm), new[] { 1 }, keepDims: true);
            var vNormInv = Engine.TensorPow(Engine.TensorAddScalar(vNormSq, NumOps.FromDouble(1e-24)), NumOps.FromDouble(-0.5));
            vNormed = Engine.TensorMultiply(vUnnorm, Engine.TensorTile(vNormInv, new[] { 1, per }));

            var wDetachedT = Engine.TensorTranspose(wDetached);
            var uUnnorm = Engine.TensorMatMul(vNormed, wDetachedT);
            var uNormSq = Engine.ReduceSum(Engine.TensorMultiply(uUnnorm, uUnnorm), new[] { 1 }, keepDims: true);
            var uNormInv = Engine.TensorPow(Engine.TensorAddScalar(uNormSq, NumOps.FromDouble(1e-24)), NumOps.FromDouble(-0.5));
            uNormed = Engine.TensorMultiply(uUnnorm, Engine.TensorTile(uNormInv, new[] { 1, rows }));

            if (!CompiledStepRandom<T>.InNonStepForward)
            {
                // Record the same node sequence during a closure probe. The probe discards these
                // writes, whereas each real replay advances both buffers in order on the engine.
                using (new NoGradScope<T>())
                {
                    Engine.TensorCopyInPlace(_u, Engine.Reshape(uNormed, _u._shape));
                    Engine.TensorCopyInPlace(_v, Engine.Reshape(vNormed, _v._shape));
                    // As in torch.nn.utils.spectral_norm, preserve this forward's estimates for
                    // backward even when a discriminator evaluates a second image in the same step.
                    uNormed = Engine.Reshape(Engine.TensorAddScalar(_u, NumOps.Zero), new[] { 1, rows });
                    vNormed = Engine.Reshape(Engine.TensorAddScalar(_v, NumOps.Zero), new[] { 1, per });
                }
            }
        }
        else
        {
            uNormed = u;
            vNormed = Engine.Reshape(_v, new[] { 1, per });
        }

        var uW = Engine.TensorMatMul(uNormed, w);
        var vNormedT = Engine.TensorTranspose(vNormed);
        var sigma = Engine.TensorMatMul(uW, vNormedT);
        var inverse = Engine.TensorTile(Engine.TensorPow(sigma, NumOps.FromDouble(-1)), new[] { rows, per });
        return Engine.Reshape(Engine.TensorMultiply(w, inverse), _kernel._shape);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _in)
            throw new ArgumentException($"Expected [batch, {_in}, height, width], got [{string.Join(", ", input.Shape)}].", nameof(input));
        var kernel = Kernel();
        var stride = new[] { _strideHeight, _strideWidth };
        var padding = new[] { _paddingHeight, _paddingWidth };
        var y = _groups == 1
            ? Engine.Conv2D(input, kernel, stride, padding, new[] { 1, 1 })
            : Engine.DepthwiseConv2D(input, kernel, stride, padding);
        if (!_useBias) return y;
        int batch = y.Shape[0], height = y.Shape[2], width = y.Shape[3];
        return Engine.TensorAdd(y, Engine.TensorTile(Engine.Reshape(_bias, new[] { 1, _out, 1, 1 }), new[] { batch, 1, height, width }));
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <summary>Persists the constructor arguments.</summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["InChannels"] = _in.ToString(inv);
        metadata["OutChannels"] = _out.ToString(inv);
        metadata["KernelHeight"] = _kernelHeight.ToString(inv);
        metadata["KernelWidth"] = _kernelWidth.ToString(inv);
        metadata["StrideHeight"] = _strideHeight.ToString(inv);
        metadata["StrideWidth"] = _strideWidth.ToString(inv);
        metadata["PaddingHeight"] = _paddingHeight.ToString(inv);
        metadata["PaddingWidth"] = _paddingWidth.ToString(inv);
        metadata["Groups"] = _groups.ToString(inv);
        metadata["Normalization"] = _normalization.ToString();
        metadata["UseBias"] = _useBias.ToString(inv);
        return metadata;
    }
}
