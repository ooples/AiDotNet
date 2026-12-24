using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// 1D convolutional layer for sequence / waveform data, with optional
/// dilation. Operates on rank-3 input <c>[B, C_in, T]</c> and produces
/// rank-3 output <c>[B, C_out, T_out]</c>, where
/// <c>T_out = (T + 2*padding - dilation*(kernelSize - 1) - 1) / stride + 1</c>
/// per the standard 1D convolution formula (PyTorch <c>nn.Conv1d</c>
/// convention).
/// </summary>
/// <remarks>
/// <para>
/// Implemented by delegating to <c>Engine.Conv2D</c> with the time axis
/// expanded to a degenerate 2D layout — input <c>[B, C, T]</c> is
/// reshaped to <c>[B, C, 1, T]</c>, kernel shape is
/// <c>[C_out, C_in, 1, kernelSize]</c>, dilation is <c>(1, dilation)</c>,
/// and padding is <c>(0, padding)</c>. This avoids duplicating the conv
/// kernel inside the layer and keeps the tape autodiff path identical to
/// every other Conv layer in the codebase. The degenerate height axis is
/// reshaped away on return.
/// </para>
/// <para>
/// Suits the dilated convolution stack from Kong et al. 2020 "DiffWave" §3 — kernel
/// size 3, dilation <c>2^(i % dilation_cycle)</c>. Also valid as a 1×1
/// channel mixer (<c>kernelSize=1</c>) — the same shape used by DiffWave
/// for the input/skip/output projections.
/// </para>
/// </remarks>
/// <typeparam name="T">Numeric type (float / double).</typeparam>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(NormalizesInput = true, IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.Medium, TestInputShape = "1, 2, 8", TestConstructorArgs = "4, 3, 1, 1, 1, (AiDotNet.Interfaces.IActivationFunction<double>?)null")]
// Rank 3 ONLY, and that is enforced rather than assumed: OnFirstForward throws
// "Conv1DLayer requires rank-3 [B, C, T] input" for any other rank, so no other layout is declared.
// The axis names are this layer's own - the class summary says "[B, C_in, T]" in and "[B, C_out, T_out]" out.
// OutputAxesFor is hand-written because every one of the three relations depends on constructor
// arguments (output channels, kernel, stride, padding, dilation) that no attribute can see.
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class Conv1DLayer<T> : LayerBase<T>, IShapeContract
{
    private int _inputChannels;
    private readonly int _outputChannels;

    /// <summary>The channels this layer writes.</summary>
    internal int OutputChannels => _outputChannels;

    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _padding;
    private readonly int _dilation;
    // Blocked input-to-output connections (PyTorch nn.Conv1d `groups`): each of the _groups output
    // channel blocks sees only its own block of input channels, so the kernel's in-channel axis is
    // C_in / _groups. 1 is the ordinary dense convolution.
    private readonly int _groups;

    private Tensor<T> _kernels;
    private Tensor<T> _biases;
    private int[]? _originalInputShape;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Taken straight from this layer's own length arithmetic in <see cref="OnFirstForward"/>:
    /// <c>tOut = (tIn + 2*_padding - _dilation*(_kernelSize - 1) - 1) / _stride + 1</c>, which is
    /// exactly what <c>AxisRelation.Window</c> evaluates. Channels are set by configuration
    /// (<c>_outputChannels</c>), not by the input, and the batch axis is carried through - the forward
    /// reshapes to <c>[B, C, 1, T]</c>, convolves, and reshapes back with <c>activated.Shape[0]</c>
    /// untouched.
    /// </para>
    /// <para>
    /// Note that <see cref="OnFirstForward"/> deliberately publishes <c>LayerShape.Dynamic</c> for the
    /// output length rather than a resolved number, precisely because the length follows the input.
    /// A relation is the right home for that: it says HOW the length follows instead of freezing one
    /// value that goes stale the moment a different sequence arrives.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3 || _outputChannels <= 0 || _kernelSize <= 0 || _stride <= 0
            || _padding < 0 || _dilation <= 0)
        {
            return null;
        }

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
            new OutputAxisContract(
                TensorAxis.Time,
                AxisRelation.Window(TensorAxis.Time, _kernelSize, _stride, _padding, _dilation)),
        };
    }

    /// <inheritdoc />
    /// <remarks>
    /// Paired with <see cref="ParameterCount"/> and <see cref="GetParameters"/>, which both report
    /// nothing until the input channel count arrives. Without this the layer said "I have no
    /// parameters" AND "nothing is pending" at once -- both false, since it certainly gains weights
    /// on the first forward. The model-family non-empty invariant accepts either a positive count
    /// or a pending flag, so MusicSourceSeparator failed it the moment the count became honest.
    /// </remarks>
    public override bool HasUninitializedParameters => !IsShapeResolved;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new 1D convolutional layer with lazy input-channel
    /// resolution. The kernel and bias tensors aren't allocated until
    /// <see cref="OnFirstForward"/> sees the first real input — mirrors
    /// PyTorch's lazy <c>nn.LazyConv1d</c> semantics so DiffWave-style
    /// models can be constructed without knowing audio rate at compile
    /// time.
    /// </summary>
    /// <param name="outputChannels">Number of output feature maps (<c>C_out</c>).</param>
    /// <param name="kernelSize">Kernel width along the time axis.</param>
    /// <param name="dilation">Dilation factor (Kong 2020 §3 uses <c>2^i</c>).</param>
    /// <param name="stride">Stride along the time axis. Defaults to 1.</param>
    /// <param name="padding">Zero padding along the time axis. Defaults to <c>(kernelSize-1)*dilation/2</c> for "same" output length when stride=1.</param>
    /// <param name="activation">Optional scalar activation.</param>
    /// <param name="initializationStrategy">Optional weight initialization (defaults to He).</param>
    public Conv1DLayer(
        int outputChannels,
        int kernelSize,
        int dilation = 1,
        int stride = 1,
        int? padding = null,
        IActivationFunction<T>? activation = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        int groups = 1)
        : base(new[] { -1, -1 }, new[] { outputChannels, -1 },
               activation ?? new AiDotNet.ActivationFunctions.IdentityActivation<T>())
    {
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (groups <= 0) throw new ArgumentOutOfRangeException(nameof(groups));
        if (outputChannels % groups != 0)
            throw new ArgumentException(
                $"outputChannels ({outputChannels}) must be divisible by groups ({groups}).", nameof(groups));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (padding.HasValue && padding.Value < 0) throw new ArgumentOutOfRangeException(nameof(padding));

        InitializationStrategy = initializationStrategy ?? Initialization.InitializationStrategies<T>.He;

        _inputChannels = -1;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        // Default "same" padding when stride=1 — preserves the input
        // sequence length, which is what DiffWave residual blocks rely on
        // (each block must return tensors with the same T as its input
        // for the residual add). Caller can override for downsampling.
        _padding = padding ?? ((kernelSize - 1) * dilation / 2);
        _dilation = dilation;
        _groups = groups;

        _kernels = new Tensor<T>([0, 0, 0, 0]);
        _biases = new Tensor<T>([0]);
    }

    /// <summary>
    /// Eager-init constructor — pre-allocates kernel and bias tensors at
    /// construction time when the input channel count is known up-front
    /// (DiffWave / WaveNet style architectures with fixed per-block
    /// channel counts). Avoids the lazy-init disagreement between
    /// <see cref="ParameterCount"/> (placeholder estimate) and
    /// <see cref="GetParameters"/> (empty until first Forward) that
    /// breaks Clone-via-SetParameters round-trips.
    /// </summary>
    public Conv1DLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int kernelSize,
        [LayerState] int dilation = 1,
        [LayerState] int stride = 1,
        // MUST be persisted. Padding is not recoverable from any saved tensor: the kernel shape
        // carries outputChannels/inputChannels/kernelSize, but padding only shifts WHERE the
        // kernel lands, so a rebuild that omits it produces a layer with byte-identical weights
        // that computes a different convolution. Left unmarked, this parameter was merely
        // "optional" to the LayerStateGenerator, which silently rebuilt every Conv1DLayer with
        // padding = null => (kernelSize-1)*dilation/2. MusicSourceSeparator's Demucs encoder
        // passes kernel 8 / stride 4 / padding 2 (chosen so encoder and decoder lengths stay
        // aligned for the skip-add), and the fallback yields 3 — with L=64 both give output
        // length 16, so the mismatch cleared every shape assertion and surfaced only as clone
        // output diverging by ~2.7e-01 with provably identical parameters.
        // LayerStateGenerator strips Nullable<T> to match the int _padding field, so what
        // round-trips is the EFFECTIVE padding, which reproduces either spelling exactly.
        [LayerState(Key = "Padding")] int? padding = null,
        IActivationFunction<T>? activation = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        [LayerState] int groups = 1)
        : base(new[] { inputChannels, -1 }, new[] { outputChannels, -1 },
               activation ?? new AiDotNet.ActivationFunctions.IdentityActivation<T>())
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (groups <= 0) throw new ArgumentOutOfRangeException(nameof(groups));
        if (inputChannels % groups != 0 || outputChannels % groups != 0)
            throw new ArgumentException(
                $"inputChannels ({inputChannels}) and outputChannels ({outputChannels}) must both be " +
                $"divisible by groups ({groups}).", nameof(groups));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (padding.HasValue && padding.Value < 0) throw new ArgumentOutOfRangeException(nameof(padding));

        InitializationStrategy = initializationStrategy ?? Initialization.InitializationStrategies<T>.He;

        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = padding ?? ((kernelSize - 1) * dilation / 2);
        _dilation = dilation;
        _groups = groups;

        _kernels = AllocateLazyWeight([outputChannels, inputChannels / groups, 1, kernelSize]);
        _biases = AllocateLazyWeight([outputChannels]);
        InitializeLayerWeights(_kernels, inputChannels / groups * kernelSize, outputChannels / groups);
        InitializeLayerBiases(_biases);
        RegisterTrainableParameter(_kernels, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);

        // Resolve against a placeholder T = required minimum for the dilated kernel to fit; the
        // real T is bound on first Forward via EnsureInitializedFromInput and doesn't change the
        // parameter count (Conv1D is translation-invariant in T). The OUTPUT length must stay
        // dynamic: publishing the placeholder's length made the layer advertise
        // [outputChannels, 5] and then produce [outputChannels, 32].
        int minTime = _dilation * (_kernelSize - 1) + 1;
        ResolveShapes(new[] { inputChannels, minTime }, new[] { outputChannels, LayerShape.Dynamic });
    }

    /// <inheritdoc/>
    protected override void OnFirstForward(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank != 3)
        {
            throw new ArgumentException(
                $"Conv1DLayer requires rank-3 [B, C, T] input; got rank {rank}.",
                nameof(input));
        }

        int cIn = input.Shape[1];
        int tIn = input.Shape[2];
        int tOut = (tIn + 2 * _padding - _dilation * (_kernelSize - 1) - 1) / _stride + 1;

        if (cIn % _groups != 0)
        {
            throw new ArgumentException(
                $"Conv1DLayer with groups={_groups} needs an input channel count divisible by it; got {cIn}.",
                nameof(input));
        }

        _inputChannels = cIn;
        int kernelInChannels = cIn / _groups;

        // Idempotent weight allocation. If this layer ALREADY holds correctly-shaped weights — because
        // they were installed by SetParameters / SetTrainableParameters (deserialize) or shared by a
        // copy-on-write clone before the first forward — do NOT re-allocate and re-initialize them.
        // Re-initializing here would overwrite restored/shared TRAINED weights with fresh random ones
        // the first time a cloned or deserialized model runs a forward, silently dropping the training
        // (the #1221 Clone_AfterTraining failure class for lazy conv/attention stacks). Only allocate
        // when the weights are missing or their input-channel count no longer matches the input.
        bool weightsAlreadyValid = _kernels is { Rank: 4 } k
            && k.Shape[0] == _outputChannels && k.Shape[1] == kernelInChannels && k.Shape[3] == _kernelSize
            && _biases is { } b && b.Length == _outputChannels;

        if (!weightsAlreadyValid)
        {
            _kernels = AllocateLazyWeight([_outputChannels, kernelInChannels, 1, _kernelSize]);
            _biases = AllocateLazyWeight([_outputChannels]);
            InitializeLayerWeights(_kernels, kernelInChannels * _kernelSize, _outputChannels / _groups);
            InitializeLayerBiases(_biases);
            RegisterTrainableParameter(_kernels, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
        }

        // Apply any parameters handed to SetParameters before the shape was known. This is the second
        // half of the deferral: geometry is now resolved from the REAL input, so the restored weights
        // land on exactly the tensors the original had, and a clone reproduces the original bit-for-bit.
        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            ApplyResolvedParameters(pending);
        }

        // Same reasoning as the lazy constructor: the output length follows the input length, so
        // it is not part of this layer's contract and must not be frozen into the declaration.
        _ = tOut;
        ResolveShapes(new[] { cIn, tIn }, new[] { _outputChannels, LayerShape.Dynamic });
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        // OnFirstForward rejects a wrong rank only on the first call; once the layer is built a rank-2 input would
        // otherwise fail below with an IndexOutOfRangeException that names no layer and no shape.
        if (input.Shape.Length != 3)
            throw new ArgumentException(
                $"Conv1DLayer requires rank-3 [B, C, T] input; got [{string.Join(", ", input.Shape)}].",
                nameof(input));
        _originalInputShape = input._shape;

        // Reshape [B, C, T] -> [B, C, 1, T] for the Engine.Conv2D call.
        // The kernel is already [C_out, C_in, 1, K] from OnFirstForward,
        // so Conv2D produces [B, C_out, 1, T_out]; we strip the H=1 axis
        // on return.
        var input4D = Engine.Reshape(input,
            new[] { input.Shape[0], input.Shape[1], 1, input.Shape[2] });

        var conv = _groups == 1
            ? Engine.Conv2D(
                input4D, _kernels,
                new[] { 1, _stride },
                new[] { 0, _padding },
                new[] { 1, _dilation })
            : GroupedConv2D(input4D);

        // Broadcast bias [C_out] -> [1, C_out, 1, 1] and add.
        var biasReshaped = Engine.Reshape(_biases, new[] { 1, _outputChannels, 1, 1 });
        var withBias = Engine.TensorAdd(conv, biasReshaped);
        var activated = ApplyActivation(withBias);

        // [B, C_out, 1, T_out] -> [B, C_out, T_out]
        return Engine.Reshape(activated,
            new[] { activated.Shape[0], activated.Shape[1], activated.Shape[3] });
    }

    /// <summary>
    /// Grouped convolution: group g convolves input channels [g*C_in/G, (g+1)*C_in/G) with output
    /// kernels [g*C_out/G, (g+1)*C_out/G), and the group outputs are concatenated on the channel axis
    /// (PyTorch nn.Conv1d groups semantics). Every step is an engine op, so the tape differentiates the
    /// input and each kernel block.
    /// </summary>
    private Tensor<T> GroupedConv2D(Tensor<T> input4D)
    {
        int inPerGroup = input4D.Shape[1] / _groups;
        int outPerGroup = _outputChannels / _groups;
        var groupOutputs = new Tensor<T>[_groups];
        for (int g = 0; g < _groups; g++)
        {
            var inputBlock = Engine.TensorNarrow(input4D, dim: 1, start: g * inPerGroup, length: inPerGroup);
            var kernelBlock = Engine.TensorNarrow(_kernels, dim: 0, start: g * outPerGroup, length: outPerGroup);
            groupOutputs[g] = Engine.Conv2D(
                inputBlock, kernelBlock,
                new[] { 1, _stride },
                new[] { 0, _padding },
                new[] { 1, _dilation });
        }

        return Engine.TensorConcatenate(groupOutputs, axis: 1);
    }

    /// <summary>Parameters handed to <see cref="SetParameters"/> before the shape was known.</summary>
    [Scratch]
    private Vector<T>? _pendingParameters;

    /// <summary>Applies a parameter vector to the already-resolved kernel and bias tensors.</summary>
    private void ApplyResolvedParameters(Vector<T> parameters)
    {
        int expectedLength = _kernels.Length + _biases.Length;
        if (parameters.Length != expectedLength)
        {
            throw new ArgumentException(
                $"Expected {expectedLength} parameters, but got {parameters.Length}");
        }

        // Copy in place via Data.Span to preserve the persistent-tensor identities
        // registered above (RegisterTrainableParameter at lines 284-285). Replacing
        // _kernels/_biases with `new Tensor<T>(...)` would leave the registry
        // pointing at the old tensors — Forward would use the old (un-loaded)
        // weights while the new ones sat unreferenced — so a Clone restored via
        // SetParameters would silently lose the loaded values on the next step.
        // Same pattern DenseLayer.SetParameters uses (DenseLayer.cs:1379-1385).
        parameters.AsSpan().Slice(0, _kernels.Length).CopyTo(_kernels.Data.Span);
        parameters.AsSpan().Slice(_kernels.Length, _biases.Length).CopyTo(_biases.Data.Span);

        Engine.InvalidatePersistentTensor(_kernels);
        Engine.InvalidatePersistentTensor(_biases);
    }

    /// <summary>
    /// Loads a torch <c>nn.Conv1d</c>'s weight of torch shape <paramref name="weightShape"/> (<c>[out, in / groups, k]</c>)
    /// and bias straight from <paramref name="source"/> into the sized layer; a layer not yet sized, or a streamed weight,
    /// takes the <see cref="SetParameters"/> route.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, int[] weightShape, string biasName)
    {
        long count = weightShape.Aggregate(1L, (a, b) => a * b);
        var biasShape = new[] { _outputChannels };
        if (_kernels.Length != count || _biases.Length != _outputChannels
            || _kernels.Lifetime == WeightLifetime.Streaming || _biases.Lifetime == WeightLifetime.Streaming)
        {
            SetParameters(new Vector<T>(source.Read(weightName, weightShape).Concat(source.Read(biasName, biasShape)).Select(NumOps.FromDouble)));
            return;
        }
        source.CopyTo(weightName, weightShape, _kernels);
        source.CopyTo(biasName, biasShape, _biases);
        Engine.InvalidatePersistentTensor(_kernels);
        Engine.InvalidatePersistentTensor(_biases);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _originalInputShape = null;
    }

    /// <summary>
    /// Returns layer-specific metadata for serialization. The convolution
    /// hyper-parameters (channel counts, kernel width, dilation, stride,
    /// padding) are NOT recoverable from the input/output shapes alone, so they
    /// must round-trip through metadata for <c>CreateLayerFromType</c> to
    /// reconstruct an identically-shaped layer on Clone/Deserialize.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["OutputChannels"] = _outputChannels.ToString();
        metadata["KernelSize"] = _kernelSize.ToString();
        metadata["Dilation"] = _dilation.ToString();
        metadata["Stride"] = _stride.ToString();
        metadata["Padding"] = _padding.ToString();
        metadata["Groups"] = _groups.ToString();
        if (_inputChannels > 0)
            metadata["InputChannels"] = _inputChannels.ToString();
        if (ScalarActivation is not null)
        {
            metadata["ScalarActivationType"] = ScalarActivation.GetType().AssemblyQualifiedName
                ?? ScalarActivation.GetType().FullName ?? string.Empty;
        }
        return metadata;
    }

    /// <inheritdoc />
    internal override long EstimateStructuralParameterCount(int inputChannelsOrFeatures, out int outputChannelsOrFeatures)
    {
        int cIn = _inputChannels > 0 ? _inputChannels : Math.Max(1, inputChannelsOrFeatures);
        int cOut = Math.Max(0, _outputChannels);
        int k = Math.Max(1, _kernelSize);
        int groups = Math.Max(1, _groups);
        long cInPerGroup = Math.Max(1, cIn / groups);
        outputChannelsOrFeatures = cOut > 0 ? cOut : inputChannelsOrFeatures;
        return cInPerGroup * cOut * k + cOut;
    }
}
