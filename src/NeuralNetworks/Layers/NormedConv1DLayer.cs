using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>How a <see cref="NormedConv1DLayer{T}"/> reparameterizes its kernel.</summary>
public enum ConvolutionNormalization
{
    /// <summary>Weight normalization (Salimans and Kingma 2016): W = g · V / ‖V‖ per output channel.</summary>
    Weight = 0,

    /// <summary>Spectral normalization (Miyato et al. 2018): W = V / σ(V), σ estimated by one power iteration per
    /// training step.</summary>
    Spectral = 1,

    /// <summary>No reparameterization: an ordinary convolution (W = V).</summary>
    None = 2,
}

/// <summary>
/// A 1-D convolution (or transposed convolution) with weight or spectral normalization, stride, dilation and groups —
/// PyTorch's <c>weight_norm(Conv1d(...))</c> / <c>spectral_norm(Conv1d(...))</c> as GAN vocoders use them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The direction V is initialized as PyTorch's default for the layer (U(−1/√fan_in, 1/√fan_in), with fan_in the input
/// channels per group times the kernel; for a transposed convolution the output channels per group times the kernel),
/// as is the bias. With weight normalization the per-output-channel norm g starts at ‖V‖ so W starts equal to V; with
/// spectral normalization the left singular-vector estimate u (a persistent buffer, as in PyTorch) is refined by one power
/// iteration on every training forward and W = V / (uᵀ V v). Input and output are <c>[batch, channels, time]</c>.
/// </para>
/// <para><b>For Beginners:</b> An ordinary convolution whose weights are kept at a controlled scale, which makes GAN
/// training much more stable.</para>
/// </remarks>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4, 8",
    TestConstructorArgs = "4, 4, 3, 1, 1, 1, 2, false, AiDotNet.NeuralNetworks.Layers.ConvolutionNormalization.Weight")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class NormedConv1DLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _in;
    private readonly int _out;
    private readonly int _kernel;
    private readonly int _stride;
    private readonly int _padding;
    private readonly int _dilation;
    private readonly int _groups;
    private readonly bool _transposed;
    private readonly ConvolutionNormalization _normalization;
    private readonly bool _useBias;
    private readonly int _outputPadding;

    // The public constructor delegates initialization; these names let generated save/clone
    // metadata read its unchanged construction signature from the canonical geometry fields.
    private int InChannels => _in;
    private int OutChannels => _out;
    private int KernelSize => _kernel;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _direction;
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(UsesWeightNormalization))]
    private Tensor<T> _gain;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(HasBias))]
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
    /// <param name="kernelSize">Kernel length.</param>
    /// <param name="stride">Stride (the upsampling factor of a transposed convolution).</param>
    /// <param name="dilation">Dilation (1 for a transposed convolution).</param>
    /// <param name="groups">Channel groups.</param>
    /// <param name="padding">Zero padding (removed from each end of a transposed convolution's output).</param>
    /// <param name="transposed">A transposed convolution.</param>
    /// <param name="normalization">Weight, spectral or no normalization.</param>
    /// <param name="useBias">Whether the layer has a bias (true).</param>
    /// <param name="outputPadding">Extra samples at the end of a transposed convolution's output (PyTorch
    /// <c>output_padding</c>, below the stride; 0).</param>
    public NormedConv1DLayer([LayerState] int inChannels, [LayerState] int outChannels, [LayerState] int kernelSize,
        [LayerState] int stride, [LayerState] int dilation, [LayerState] int groups, [LayerState] int padding,
        [LayerState] bool transposed, [LayerState] ConvolutionNormalization normalization, [LayerState] bool useBias = true,
        [LayerState] int outputPadding = 0)
        : this(inChannels, outChannels, kernelSize, stride, dilation, groups, padding, transposed, normalization,
            outputPadding, useBias, initialization: null)
    {
    }

    // Module constructors can supply an explicit stream before any default weight, bias or spectral-vector draw.
    // The public constructor and its serialized shape signature keep their existing behavior and compatibility.
    internal NormedConv1DLayer(int inChannels, int outChannels, int kernelSize,
        int stride, int dilation, int groups, int padding, bool transposed, ConvolutionNormalization normalization,
        int outputPadding, bool useBias, Random? initialization = null)
        : base(new[] { inChannels }, new[] { outChannels })
    {
        _useBias = useBias;
        if (outputPadding < 0 || (outputPadding > 0 && (!transposed || outputPadding >= stride)))
            throw new ArgumentOutOfRangeException(nameof(outputPadding), "Output padding applies to a transposed convolution and must be below its stride.");
        _outputPadding = outputPadding;
        if (groups <= 0 || inChannels % groups != 0 || outChannels % groups != 0)
            throw new ArgumentException($"Groups ({groups}) must divide the input ({inChannels}) and output ({outChannels}) channels.", nameof(groups));
        if (kernelSize <= 0 || stride <= 0 || dilation <= 0 || padding < 0)
            throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (transposed && (dilation != 1 || (groups != 1 && groups != outChannels)))
            throw new ArgumentException("A transposed convolution here has dilation 1 and either one group or one output channel per group (depthwise when the input has as many channels).", nameof(transposed));
        _in = inChannels;
        _out = outChannels;
        _kernel = kernelSize;
        _stride = stride;
        _padding = padding;
        _dilation = dilation;
        _groups = groups;
        _transposed = transposed;
        _normalization = normalization;

        var random = initialization ?? (RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom());
        int fanIn = (transposed ? outChannels / groups : inChannels / groups) * kernelSize;
        double bound = 1.0 / Math.Sqrt(fanIn);
        var directionShape = transposed
            ? new[] { inChannels, outChannels / groups, 1, kernelSize }
            : new[] { outChannels, inChannels / groups, 1, kernelSize };
        // weight_norm(dim=0) normalizes over everything but dim 0: output channels for Conv1d, input channels for
        // ConvTranspose1d (whose weight is [in, out, k]). Specialize float and double spans directly to avoid
        // multi-hundred-MiB transient double[]/Tensor<double> allocations on large codecs while preserving exact draw order.
        int rows = directionShape[0], per = directionShape[1] * kernelSize;
        _direction = new Tensor<T>(directionShape);
        _gain = new Tensor<T>(new[] { rows });
        _bias = new Tensor<T>(new[] { outChannels });
        if (_direction is Tensor<float> dirFloat && _gain is Tensor<float> gainFloat && _bias is Tensor<float> biasFloat)
        {
            var dirSpan = dirFloat.AsWritableSpan();
            var gainSpan = gainFloat.AsWritableSpan();
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                int rowOffset = r * per;
                for (int i = 0; i < per; i++)
                {
                    float elem = (float)((2 * random.NextDouble() - 1) * bound);
                    dirSpan[rowOffset + i] = elem;
                    double v = elem;
                    sum += v * v;
                }
                gainSpan[r] = (float)Math.Sqrt(sum);
            }
            if (useBias)
            {
                var biasSpan = biasFloat.AsWritableSpan();
                for (int i = 0; i < outChannels; i++)
                    biasSpan[i] = (float)((2 * random.NextDouble() - 1) * bound);
            }
        }
        else if (_direction is Tensor<double> dirDouble && _gain is Tensor<double> gainDouble && _bias is Tensor<double> biasDouble)
        {
            var dirSpan = dirDouble.AsWritableSpan();
            var gainSpan = gainDouble.AsWritableSpan();
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                int rowOffset = r * per;
                for (int i = 0; i < per; i++)
                {
                    double elem = (2 * random.NextDouble() - 1) * bound;
                    dirSpan[rowOffset + i] = elem;
                    sum += elem * elem;
                }
                gainSpan[r] = Math.Sqrt(sum);
            }
            if (useBias)
            {
                var biasSpan = biasDouble.AsWritableSpan();
                for (int i = 0; i < outChannels; i++)
                    biasSpan[i] = (2 * random.NextDouble() - 1) * bound;
            }
        }
        else
        {
            var directionSamples = new double[rows * per];
            for (int i = 0; i < directionSamples.Length; i++)
                directionSamples[i] = (2 * random.NextDouble() - 1) * bound;
            _direction = new Tensor<double>(directionSamples, directionShape).Cast<T>();

            var biasSamples = new double[outChannels];
            if (useBias)
                for (int i = 0; i < outChannels; i++)
                    biasSamples[i] = (2 * random.NextDouble() - 1) * bound;
            _bias = new Tensor<double>(biasSamples, new[] { outChannels }).Cast<T>();

            var storedDirection = AiDotNet.Helpers.TensorCopyHelper.CastLogical<T, double>(_direction).AsSpan();
            var gainSamples = new double[rows];
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                for (int i = 0; i < per; i++)
                {
                    double v = storedDirection[r * per + i];
                    sum += v * v;
                }
                gainSamples[r] = Math.Sqrt(sum);
            }
            _gain = new Tensor<double>(gainSamples, new[] { rows }).Cast<T>();
        }
        // Spectral norm's u ~ N(0, 1) and v ~ N(0, 1), each normalized (torch.nn.utils.spectral_norm).
        _u = NormalizedGaussian(rows, random);
        _v = NormalizedGaussian(per, random);

        RegisterTrainableParameter(_direction, PersistentTensorRole.Weights);
        if (UsesWeightNormalization) RegisterTrainableParameter(_gain, PersistentTensorRole.Weights);
        if (HasBias) RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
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

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <summary>The output channels.</summary>
    internal int InputChannels => _in;
    internal int OutputChannels => _out;

    /// <summary>Whether the layer has a bias.</summary>
    internal bool HasBias => _useBias;

    /// <summary>The weight reparameterization; without one, the gain tensor is unused.</summary>
    internal ConvolutionNormalization Normalization => _normalization;
    private bool UsesWeightNormalization => _normalization == ConvolutionNormalization.Weight;

    /// <summary>Sets the bias to zero (references that initialize a convolution's bias with <c>nn.init.constant_(0)</c>).</summary>
    internal void ZeroBias()
    {
        _bias.AsWritableSpan().Fill(NumOps.Zero);
        _bias.MarkModified();
        _bias.IncrementVersion();
        InvalidateDerivedParameterCaches();
        Engine.InvalidatePersistentTensor(_bias);
    }

    private void ComputeRowNormsIntoGain(Tensor<double> matrix)
    {
        using (new NoGradScope<double>())
        {
            var squared = Engine.TensorMultiply(matrix, matrix);
            var sumSq = Engine.ReduceSum(squared, new[] { 1 }, keepDims: false);
            var norms = Engine.TensorSqrt(sumSq);
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(norms.AsSpan(), _gain.AsWritableSpan());
            _gain.MarkModified();
        }
    }

    /// <summary>The kernel's shape in PyTorch's layout: <c>[out, in / groups, k]</c> for a convolution, <c>[in, out, k]</c>
    /// for a transposed one.</summary>
    internal int[] TorchWeightShape => new[] { _direction.Shape[0], _direction.Shape[1], _kernel };

    /// <summary>
    /// Loads a torch convolution straight from <paramref name="source"/>: the kernel <paramref name="weightName"/> of torch
    /// shape <paramref name="weightShape"/> (the direction <c>weight_v</c> of a weight-normalized one, with its gain
    /// <paramref name="gainName"/>, else each row's norm is its gain) and the bias <paramref name="biasName"/> (zero without
    /// one).
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, int[] weightShape, string? gainName,
        string? biasName)
    {
        if (gainName is not null && _normalization != ConvolutionNormalization.Weight)
            throw new InvalidOperationException("A weight-norm gain loads only into a weight-normalized convolution.");
        if (_normalization == ConvolutionNormalization.Spectral)
            throw new InvalidOperationException("Loading PyTorch weights into a spectrally normalized convolution is not supported.");
        source.CopyTo(weightName, weightShape, _direction);
        int rows = _direction.Shape[0], per = _direction.Length / rows;
        if (gainName is not null)
        {
            // weight_norm(dim=0)'s gain keeps the weight's rank: [rows, 1, ...].
            source.CopyTo(gainName, new[] { weightShape[0] }.Concat(Enumerable.Repeat(1, weightShape.Length - 1)).ToArray(), _gain);
        }
        else
        {
            var directionDoubles = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(_direction.AsSpan());
            ComputeRowNormsIntoGain(new Tensor<double>(directionDoubles, new[] { rows, per }));
        }
        if (biasName is null)
        {
            _bias.AsWritableSpan().Clear();
            _bias.MarkModified();
        }
        else
        {
            source.CopyTo(biasName, new[] { _bias.Length }, _bias);
            if (!_useBias)
            {
                var biasDoubles = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(_bias.AsSpan());
                if (Array.Exists(biasDoubles, b => b != 0))
                    throw new InvalidOperationException("The checkpoint has a bias but this convolution has none.");
            }
        }
        _direction.IncrementVersion();
        _gain.IncrementVersion();
        _bias.IncrementVersion();
        InvalidateDerivedParameterCaches();
        Engine.InvalidatePersistentTensor(_direction);
        Engine.InvalidatePersistentTensor(_gain);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>
    /// Loads a <c>torch.nn.utils.spectral_norm</c> convolution: the kernel <paramref name="weightName"/>
    /// (<c>weight_orig</c>), the bias, and the stored singular-vector estimates <paramref name="uName"/> (one per row) and
    /// <paramref name="vName"/> (one per column).
    /// </summary>
    internal void LoadSpectralTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, int[] weightShape,
        string biasName, string uName, string vName)
    {
        if (_normalization != ConvolutionNormalization.Spectral)
            throw new InvalidOperationException("Singular-vector estimates load only into a spectrally normalized convolution.");
        if (!_useBias) throw new InvalidOperationException("The checkpoint has a bias but this convolution has none.");
        source.CopyTo(weightName, weightShape, _direction);
        source.CopyTo(biasName, new[] { _bias.Length }, _bias);
        source.CopyTo(uName, new[] { _u.Length }, _u);
        source.CopyTo(vName, new[] { _v.Length }, _v);
        foreach (var tensor in new[] { _direction, _bias, _u, _v })
        {
            tensor.IncrementVersion();
            Engine.InvalidatePersistentTensor(tensor);
        }
        InvalidateDerivedParameterCaches();
    }

    /// <summary>
    /// Loads a PyTorch convolution's parameters: the weight in <see cref="TorchWeightShape"/> order (weight_norm's
    /// <c>weight_v</c> when <paramref name="gain"/> is given), the weight-norm gain <c>weight_g</c> (one per row), and the
    /// bias. Without a gain a weight-normalized layer takes the weight as its direction with gain ‖V‖, so W = V.
    /// </summary>
    internal void LoadTorchWeights(double[] weight, double[]? gain, double[] bias)
    {
        if (weight.Length != _direction.Length)
            throw new ArgumentException($"Expected {_direction.Length} kernel values, got {weight.Length}.", nameof(weight));
        if (bias.Length != _bias.Length)
            throw new ArgumentException($"Expected {_bias.Length} bias values, got {bias.Length}.", nameof(bias));
        if (gain is not null && _normalization != ConvolutionNormalization.Weight)
            throw new InvalidOperationException("A weight-norm gain loads only into a weight-normalized convolution.");
        if (_normalization == ConvolutionNormalization.Spectral)
            throw new InvalidOperationException("Loading PyTorch weights into a spectrally normalized convolution is not supported.");
        int rows = _direction.Shape[0], per = _direction.Length / rows;
        if (gain is not null && gain.Length != rows)
            throw new ArgumentException($"Expected {rows} gain values, got {gain.Length}.", nameof(gain));
        if (!_useBias && Array.Exists(bias, b => b != 0))
            throw new InvalidOperationException("The checkpoint has a bias but this convolution has none.");
        AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(weight, _direction.AsWritableSpan());
        _direction.MarkModified();
        if (gain is not null)
        {
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(gain, _gain.AsWritableSpan());
            _gain.MarkModified();
        }
        else
        {
            ComputeRowNormsIntoGain(new Tensor<double>(weight, new[] { rows, per }));
        }
        AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(bias, _bias.AsWritableSpan());
        _bias.MarkModified();
        _direction.IncrementVersion();
        _gain.IncrementVersion();
        _bias.IncrementVersion();
        InvalidateDerivedParameterCaches();
        Engine.InvalidatePersistentTensor(_direction);
        Engine.InvalidatePersistentTensor(_gain);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>
    /// Re-initializes the direction V from <paramref name="sample"/> (one call per element) and the bias to
    /// <paramref name="bias"/>, then resets the weight-norm gain to ‖V‖ so W = V — for models whose reference initializes
    /// a weight-normalized convolution differently from PyTorch's default (Parallel WaveGAN's Kaiming-normal kernels and
    /// constant upsampling kernels).
    /// </summary>
    internal void Reinitialize(Func<double> sample, double bias = 0.0, bool keepBias = false)
    {
        AiDotNet.Helpers.ConversionsHelper.FillFromSamples(_direction.AsWritableSpan(), sample);
        _direction.MarkModified();
        if (!keepBias)
        {
            _bias.AsWritableSpan().Fill(NumOps.FromDouble(_useBias ? bias : 0.0));
            _bias.MarkModified();
        }
        int rows = _direction.Shape[0], per = _direction.Length / rows;
        var directionDoubles = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(_direction.AsSpan());
        ComputeRowNormsIntoGain(new Tensor<double>(directionDoubles, new[] { rows, per }));
        _direction.IncrementVersion();
        _gain.IncrementVersion();
        _bias.IncrementVersion();
        InvalidateDerivedParameterCaches();
        Engine.InvalidatePersistentTensor(_direction);
        Engine.InvalidatePersistentTensor(_gain);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>The fan-in of a direction element: input channels per group times the kernel (output channels per
    /// group for a transposed convolution).</summary>
    internal int FanIn => (_transposed ? _out : _in / _groups) * _kernel;

    /// <summary>
    /// Whether derived-kernel cache slots dispose the kernels they replace (<c>AIDOTNET_DERIVED_WEIGHT_LIFETIMES=1</c>).
    /// A slot fixes this policy when it is created, so the variable is read once per process rather than on every
    /// forward.
    /// </summary>
    private static readonly bool DisposeReplacedDerivedKernels =
        Environment.GetEnvironmentVariable("AIDOTNET_DERIVED_WEIGHT_LIFETIMES") == "1";

    /// <summary>The effective kernel W.</summary>
    internal Tensor<T> Kernel()
    {
        if (_normalization == ConvolutionNormalization.None) return _direction;
        if (_normalization == ConvolutionNormalization.Weight)
        {
            // Eval and non-differentiable inference reuse the same effective weights until their sources change.
            // Keeping their owned storage also lets convolution backends retain a packed/persistent kernel instead of
            // packing fresh normalization scratch every call. An evaluation-mode forward keeps the cache under a
            // graph-capture guard as well (as it did before the shared derived cache): the kernel is a function of
            // the weights alone, so rebuilding it there only added a normalization launch per forward.
            bool evalNoGrad = !IsTrainingMode && !GraphMode.IsActive
                && (GradientTape<T>.Current is null || NoGradScope<T>.IsSuppressed)
                && DerivedTensorCacheSettings.IsEnabled;
            if (CanUseDerivedParameterCache || evalNoGrad)
            {
                return GetOrBuildDerivedParameter(
                    "WeightNormalizedKernel",
                    static (engine, sources) => TensorScope.Detach(WeightNormalizedKernel(engine, sources[0], sources[1])),
                    _direction,
                    _gain,
                    disposeReplacedValues: DisposeReplacedDerivedKernels);
            }
            return WeightNormalizedKernel(Engine, _direction, _gain);
        }

        if (CanUseEvalDerivedParameterCache)
        {
            return GetOrBuildDerivedParameter(
                "SpectralNormalizedKernel",
                static (engine, sources) => TensorScope.Detach(SpectralNormalizedEvalKernel(engine, sources[0], sources[1], sources[2])),
                _direction,
                _u,
                _v,
                disposeReplacedValues: DisposeReplacedDerivedKernels);
        }

        int rows = _direction.Shape[0], per = _direction.Length / rows;
        var v = Engine.Reshape(_direction, new[] { rows, per });

        // Miyato et al. 2018, Algorithm 1, as torch.nn.utils.spectral_norm (which HiFi-GAN's released code uses): v from
        // the stored u first, then u from the new v. torch.nn.utils.parametrizations.spectral_norm uses the opposite
        // order; the two disagree after a weight update.
        // Both vectors are kept; σ = uᵀ V v with u and v held constant. Evaluation uses the stored state unchanged.
        Tensor<T> uT, vT;
        // Power iteration treats u/v as state, not differentiable functions of the weights. Keep the matrix and
        // state updates on the engine: downloading V and walking its elements dominated GPU vocoder training.
        using (new NoGradScope<T>())
        {
            uT = Engine.Reshape(_u, new[] { 1, rows });
            vT = Engine.Reshape(_v, new[] { per, 1 });
            if (IsTrainingMode)
            {
                Tensor<T> Normalize(Tensor<T> x)
                {
                    var norm = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(x, x), null));
                    return Engine.TensorMultiply(x, Engine.TensorReciprocal(Engine.TensorMax(norm, NumOps.FromDouble(1e-12))));
                }
                var nextV = Normalize(Engine.TensorMatMul(uT, v));
                var nextU = Normalize(Engine.TensorMatMul(v, Engine.Reshape(nextV, new[] { per, 1 })));
                if (CompiledStepRandom<T>.InNonStepForward)
                {
                    // Shape-resolution forwards must not advance the accepted state.
                    uT = Engine.Reshape(nextU, new[] { 1, rows });
                    vT = Engine.Reshape(nextV, new[] { per, 1 });
                }
                else
                {
                    // A closure probe must record the same copies and snapshots as training. Its lazy scope
                    // abandons these writes without executing them, preserving both state and node positions.

                    Engine.TensorCopyInPlace(_u, Engine.Reshape(nextU, _u._shape));
                    Engine.TensorCopyInPlace(_v, Engine.Reshape(nextV, _v._shape));
                    // Snapshot this forward's state so another forward cannot overwrite the vectors its backward uses.
                    uT = Engine.Reshape(Engine.TensorAddScalar(_u, NumOps.Zero), new[] { 1, rows });
                    vT = Engine.Reshape(Engine.TensorAddScalar(_v, NumOps.Zero), new[] { per, 1 });
                }
            }
        }
        var sigma = Engine.TensorMatMul(Engine.TensorMatMul(uT, v), vT);                                    // [1, 1]
        var unitShape = new int[_direction.Rank];
        for (int i = 0; i < unitShape.Length; i++) unitShape[i] = 1;
        // Scale _direction in its native rank so leaf gradient accumulation owns its buffer instead of
        // returning a Reshape view over a non-leaf gradient buffer that GradientTape.Dispose recycles.
        var inverse = Engine.Reshape(Engine.TensorPow(sigma, NumOps.FromDouble(-1)), unitShape);
        return InvalidateComputedKernelCaches(Engine.TensorMultiply(_direction, inverse));
    }

    // The published engine predates the fused operation. Bind it once so newer engines record
    // a single weight-normalization operation for both forward and backward.
    private static readonly Func<IEngine, Tensor<T>, Tensor<T>, double, Tensor<T>>? FusedWeightNorm =
        BindWeightNorm();

    private static Func<IEngine, Tensor<T>, Tensor<T>, double, Tensor<T>>? BindWeightNorm()
    {
        var operation = typeof(IEngine).GetMethod("TensorWeightNorm");
        if (operation is null) return null;
        try
        {
            return OptionalEngineOperation.Bind<Func<IEngine, Tensor<T>, Tensor<T>, double, Tensor<T>>>(
                operation.MakeGenericMethod(typeof(T)));
        }
        catch (NotSupportedException) { return null; }
        catch (ArgumentException) { return null; }
    }

    private static Tensor<T> WeightNormalizedKernel(IEngine engine, Tensor<T> direction, Tensor<T> gain)
    {
        const double epsilon = 1e-24;
        Tensor<T> kernel;
        if (FusedWeightNorm is { } normalize)
        {
            kernel = normalize(engine, direction, gain, epsilon);
        }
        else
        {
            var ops = MathHelper.GetNumericOperations<T>();
            int rows = direction.Shape[0], per = direction.Length / rows;
            var matrix = engine.Reshape(direction, new[] { rows, per });
            var normSquared = engine.ReduceSum(engine.TensorMultiply(matrix, matrix), new[] { 1 }, keepDims: true);
            var inverseNorm = engine.TensorPow(engine.TensorAddScalar(normSquared, ops.FromDouble(epsilon)), ops.FromDouble(-0.5));
            var scale = engine.TensorMultiply(engine.Reshape(gain, new[] { rows, 1 }), inverseNorm);
            kernel = engine.Reshape(engine.TensorMultiply(matrix, scale), direction._shape);
        }
        // A rebuilt kernel may reuse scratch whose array still keys an older packed/transpose cache.
        engine.InvalidatePersistentTensor(kernel);
        return kernel;
    }

    private static Tensor<T> SpectralNormalizedEvalKernel(IEngine engine, Tensor<T> direction, Tensor<T> u, Tensor<T> vState)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int rows = direction.Shape[0], per = direction.Length / rows;
        var vMat = engine.Reshape(direction, new[] { rows, per });
        var uT = engine.Reshape(u, new[] { 1, rows });
        var vT = engine.Reshape(vState, new[] { per, 1 });
        var sigma = engine.TensorMatMul(engine.TensorMatMul(uT, vMat), vT);
        var unitShape = new int[direction.Rank];
        for (int i = 0; i < unitShape.Length; i++) unitShape[i] = 1;
        var inverse = engine.Reshape(engine.TensorPow(sigma, ops.FromDouble(-1)), unitShape);
        var kernel = engine.TensorMultiply(direction, inverse);
        engine.InvalidatePersistentTensor(kernel);
        return kernel;
    }

    private Tensor<T> InvalidateComputedKernelCaches(Tensor<T> kernel)
    {
        // A recomputed kernel can reuse scratch storage whose array still keys an older
        // convolution transpose or packed GEMM panel. Consumers must use the current bytes.
        Engine.InvalidatePersistentTensor(kernel);
        return kernel;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardCore(input, false, NumOps.Zero);

    /// <summary>Explicit composition used only when a private inference convolution feeds LeakyReLU immediately.</summary>
    internal Tensor<T> ForwardLeakyInference(Tensor<T> input, T alpha)
    {
        var ports = InputPorts;
        if (Environment.GetEnvironmentVariable("AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_LEAKY") == "0"
            || GetType() != typeof(NormedConv1DLayer<T>) || typeof(T) != typeof(float) || IsTrainingMode || IsInferringShapes
            || Engine.Unwrap().GetType() != typeof(DirectGpuTensorEngine) || !ReferenceEquals(Engine, Engine.Unwrap())
            || GradientTape<T>.Current is not null || GraphMode.IsActive
            || AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive
            || AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is not null)
            return Engine.LeakyReLU(Forward(input), alpha);
        if (ports.Count != 1 || ports[0].Source != TensorPortSource.External
            || ports[0].ValueDomain.Kind != LayerInputDomainKind.Continuous || ports[0].ShapeConstraint.IsConstrained)
            BindInputContract(input.Shape.ToArray()).Validate(input);
        return ForwardCore(input, true, alpha);
    }

    /// <summary>Inference convolution followed by bias/residual addition and an optional separately owned activated carry.</summary>
    internal Tensor<T> ForwardResidualInference(Tensor<T> input, Tensor<T> residual, T alpha,
        bool writeActivation, out Tensor<T>? activated)
    {
        if (Environment.GetEnvironmentVariable("AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_RESIDUAL") == "0"
            || GetType() != typeof(NormedConv1DLayer<T>) || typeof(T) != typeof(float) || IsTrainingMode || IsInferringShapes
            || Engine.Unwrap().GetType() != typeof(DirectGpuTensorEngine) || !ReferenceEquals(Engine, Engine.Unwrap())
            || GradientTape<T>.Current is not null || GraphMode.IsActive
            || AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive
            || AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is not null)
        {
            var ordinary = Engine.TensorAdd(Forward(input), residual);
            activated = writeActivation ? Engine.LeakyReLU(ordinary, alpha) : null;
            return ordinary;
        }
        var ports = InputPorts;
        if (ports.Count != 1 || ports[0].Source != TensorPortSource.External
            || ports[0].ValueDomain.Kind != LayerInputDomainKind.Continuous || ports[0].ShapeConstraint.IsConstrained)
            BindInputContract(input.Shape.ToArray()).Validate(input);
        Tensor<T>? computedKernel = null;
        if (Environment.GetEnvironmentVariable("AIDOTNET_GPU_INFERENCE_CONV_BIAS_RESIDUAL") == "1"
            && FusedConvResidual is { } convResidual && !_transposed && _groups == 1 && _useBias && input.Rank == 3 && input.Shape[1] == _in
            && residual.Rank == 3 && residual.Shape[0] == input.Shape[0] && residual.Shape[1] == _out)
        {
            computedKernel = Kernel();
            var input4 = Engine.Reshape(input, new[] { input.Shape[0], _in, 1, input.Shape[2] });
            var residual4 = Engine.Reshape(residual, new[] { residual.Shape[0], _out, 1, residual.Shape[2] });
            if (convResidual((DirectGpuTensorEngine)Engine, input4, computedKernel, _bias, residual4,
                1, _stride, 0, _padding, 1, _dilation, alpha, writeActivation, out var fusedSum, out var fusedActivated))
            {
                activated = fusedActivated is not null
                    ? Engine.Reshape(fusedActivated, new[] { input.Shape[0], _out, residual.Shape[2] }) : null;
                return Engine.Reshape(fusedSum, new[] { input.Shape[0], _out, residual.Shape[2] });
            }
        }
        var y = ForwardConvolution(input, computedKernel);
        int batch = y.Shape[0], outTime = y.Shape[3];
        if (FusedBiasResidual is { } biasResidual && _useBias && residual.Rank == 3 && residual.Shape[0] == batch
            && residual.Shape[1] == _out && residual.Shape[2] == outTime)
        {
            var residual4 = Engine.Reshape(residual, new[] { batch, _out, 1, outTime });
            if (biasResidual((DirectGpuTensorEngine)Engine, y, _bias, residual4, alpha,
                writeActivation, out var sum4, out var activated4))
            {
                activated = activated4 is not null ? Engine.Reshape(activated4, new[] { batch, _out, outTime }) : null;
                return Engine.Reshape(sum4, new[] { batch, _out, outTime });
            }
        }
        var biased = _useBias ? Engine.TensorChannelBiasAdd(y, _bias) : y;
        var sum = Engine.TensorAdd(Engine.Reshape(biased, new[] { batch, _out, outTime }), residual);
        activated = writeActivation ? Engine.LeakyReLU(sum, alpha) : null;
        return sum;
    }

    private Tensor<T> ForwardConvolution(Tensor<T> input, Tensor<T>? computedKernel = null)
    {
        if (input.Rank != 3 || input.Shape[1] != _in)
            throw new ArgumentException($"Expected [batch, {_in}, time], got [{string.Join(", ", input.Shape)}].", nameof(input));
        int batch = input.Shape[0], time = input.Shape[2];
        var kernel = computedKernel ?? Kernel();
        var x4 = Engine.Reshape(input, new[] { batch, _in, 1, time });
        Tensor<T> y;
        if (_transposed && _groups > 1)
        {
            // One output channel per group: each input channel's own transposed convolution, summed over its group.
            var depthwise = DepthwiseTransposed(input, kernel);
            int length = depthwise.Shape[2], inPer = _in / _groups;
            if (inPer > 1)
                depthwise = Engine.ReduceSum(Engine.Reshape(depthwise, new[] { batch, _out, inPer, length }), new[] { 2 }, keepDims: false);
            y = Engine.Reshape(depthwise, new[] { batch, _out, 1, length });
        }
        else if (_transposed)
        {
            y = Engine.ConvTranspose2D(x4, kernel, new[] { 1, _stride }, new[] { 0, _padding }, new[] { 0, _outputPadding });
        }
        else if (_groups == 1)
        {
            y = Engine.Conv2D(x4, kernel, new[] { 1, _stride }, new[] { 0, _padding }, new[] { 1, _dilation });
        }
        else
        {
            y = GroupedConvolutionForward(x4, kernel);
        }
        return y;
    }

    private Tensor<T> ForwardCore(Tensor<T> input, bool leakyAfterBias, T alpha)
    {
        var y = ForwardConvolution(input);
        int batch = y.Shape[0], outTime = y.Shape[3];
        if (leakyAfterBias && _useBias && FusedBiasLeaky is { } biasLeaky
            && biasLeaky((DirectGpuTensorEngine)Engine, y, _bias, alpha, out var activated))
            return Engine.Reshape(activated, new[] { batch, _out, outTime });
        // Keep the channel semantic explicit: no activation-sized bias tile, and backward reduces batch/time.
        var biased = _useBias ? Engine.TensorChannelBiasAdd(y, _bias) : y;
        var output = Engine.Reshape(biased, new[] { batch, _out, outTime });
        return leakyAfterBias ? Engine.LeakyReLU(output, alpha) : output;
    }

    /// <summary>
    /// Each input channel's transposed convolution with its own kernel (PyTorch's <c>ConvTranspose1d(C, C, k, stride,
    /// padding, output_padding, groups=C)</c>, <c>[batch, in, time']</c>): the input zero-stuffed by the stride, padded by <c>k − 1 − padding</c> on the left and that plus the
    /// output padding on the right, convolved per channel with the flipped kernel.
    /// </summary>
    private Tensor<T> DepthwiseTransposed(Tensor<T> input, Tensor<T> kernel)
    {
        int batch = input.Shape[0], time = input.Shape[2];
        var x = input;
        if (_stride > 1)
        {
            var columns = Engine.Reshape(input, new[] { batch, _in, time, 1 });
            var zeros = new Tensor<T>(new[] { batch, _in, time, _stride - 1 });
            x = Engine.Reshape(Engine.TensorConcatenate(new[] { columns, zeros }, 3), new[] { batch, _in, time * _stride });
            x = Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, _in, (time - 1) * _stride + 1 });
        }
        int left = _kernel - 1 - _padding, right = left + _outputPadding;
        if (left < 0) throw new InvalidOperationException("The padding exceeds the kernel.");
        var parts = new List<Tensor<T>>();
        if (left > 0) parts.Add(new Tensor<T>(new[] { batch, _in, left }));
        parts.Add(x);
        if (right > 0) parts.Add(new Tensor<T>(new[] { batch, _in, right }));
        if (parts.Count > 1) x = Engine.TensorConcatenate(parts.ToArray(), 2);
        // [C, 1, 1, k] → [C, 1, k], flipped along the kernel.
        var flat = Engine.Reshape(kernel, new[] { _in, 1, _kernel });
        var flipped = Engine.TensorConcatenate(Enumerable.Range(0, _kernel).Reverse()
            .Select(j => Engine.TensorSlice(flat, new[] { 0, 0, j }, new[] { _in, 1, 1 })).ToArray(), 2);
        return Engine.DepthwiseConv1D(x, flipped, 1, 0);
    }

    /// <summary>One output step <c>[1, out, 1]</c> of the convolution from the inputs its kernel positions see:
    /// <paramref name="taps"/>[j] <c>[1, in, 1]</c> is the input under kernel position j (for a causal dilated
    /// convolution at time t, <c>x[t − (k − 1 − j) · dilation]</c>). Autoregressive models generate one sample at a time
    /// with it instead of re-running the whole receptive field.</summary>
    internal Tensor<T> ForwardTaps(IReadOnlyList<Tensor<T>> taps)
    {
        if (_transposed || _groups != 1 || _stride != 1)
            throw new InvalidOperationException("Single-step evaluation needs an ungrouped, unstrided, non-transposed convolution.");
        if (taps is null || taps.Count != _kernel)
            throw new ArgumentException($"Expected {_kernel} taps.", nameof(taps));
        var x = Engine.Reshape(Engine.TensorConcatenate(taps.ToArray(), 2), new[] { 1, _in, 1, _kernel });
        var y = Engine.Conv2D(x, Kernel(), new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 });
        var output = Engine.Reshape(y, new[] { 1, _out, 1 });
        return _useBias ? Engine.TensorAdd(output, Engine.Reshape(_bias, new[] { 1, _out, 1 })) : output;
    }

    /// <summary>Multiplies the kernel's direction elementwise by <paramref name="mask"/> (same shape; 0 removes a weight),
    /// as magnitude pruning does after each update. Only for unnormalized kernels, whose direction is the kernel.</summary>
    internal void MaskKernel(Tensor<T> mask)
    {
        if (_normalization != ConvolutionNormalization.None)
            throw new InvalidOperationException("Only an unnormalized kernel can be masked directly.");
        if (mask is null || mask.Length != _direction.Length)
            throw new ArgumentException("The mask must match the kernel.", nameof(mask));
        if (_direction.Length > 0)
        {
            using (new NoGradScope<T>())
            {
                var alignedMask = mask.IsContiguous
                    ? Engine.Reshape(mask, _direction._shape)
                    : new Tensor<T>(mask.ToArray(), _direction._shape);
                var isZero = Engine.TensorEquals(alignedMask, NumOps.Zero);
                var zeros = Engine.TensorZerosLike(_direction);
                var masked = Engine.TensorWhere(isZero, zeros, _direction);
                Engine.TensorCopyInPlace(_direction, masked);
            }
        }
        _direction.IncrementVersion();
        InvalidateDerivedParameterCaches();
        Engine.InvalidatePersistentTensor(_direction);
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
        metadata["KernelSize"] = _kernel.ToString(inv);
        metadata["Stride"] = _stride.ToString(inv);
        metadata["Dilation"] = _dilation.ToString(inv);
        metadata["Groups"] = _groups.ToString(inv);
        metadata["Padding"] = _padding.ToString(inv);
        metadata["Transposed"] = _transposed.ToString(inv);
        metadata["Normalization"] = _normalization.ToString();
        metadata["UseBias"] = _useBias.ToString(inv);
        metadata["OutputPadding"] = _outputPadding.ToString(inv);
        return metadata;
    }
}
