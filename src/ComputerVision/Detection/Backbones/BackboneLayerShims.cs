using System.IO;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Thin convenience adapter around <see cref="ConvolutionalLayer{T}"/> used by detection /
/// OCR / segmentation models (DETR/DINO/RTDETR, FasterRCNN/CascadeRCNN, YOLO heads, CRAFT/
/// DBNet/EAST text detectors, MaskRCNN, CRNN/TrOCR, etc.). The 4 backbones (ResNet,
/// CSPDarknet, EfficientNet, SwinTransformer) consume <c>ConvolutionalLayer&lt;T&gt;</c>
/// directly — this shim only exists for the legacy detection-head call sites that were
/// written against the pre-lazy parallel-Conv2D contract. Post-#1209 it is a 30-line
/// adapter, not a parallel implementation.
/// </summary>
internal class Conv2D<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    private readonly ConvolutionalLayer<T> _layer;

    /// <summary>The wrapped layer, so a model holding this shim registers, trains and restores its parameters.</summary>
    /// <remarks>
    /// The generated parameter registration follows the EnumerateLayers convention and does not see through a
    /// type that is not itself a layer. Without this, CRNN registered only its LSTMs: its seven convolutions and
    /// output layer were missing from GetParameters, so SetParameters never reached them and a clone rebuilt them
    /// from a separate path that disagreed with the original.
    /// </remarks>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        yield return _layer;
    }

    /// <summary>The wrapped convolution, for loaders that copy a checkpoint into its kernel.</summary>
    internal ConvolutionalLayer<T> Layer => _layer;

    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _padding;

    /// <param name="bias">
    /// False for a convolution without a bias whose weights exist at once and start as PyTorch's do, uniform within
    /// 1 / sqrt(fan-in).
    /// </param>
    /// <param name="xavier">
    /// Where to draw the weights of a convolution with a bias from, so that they exist at once, by Xavier's uniform rule and with
    /// zero biases. Null leaves both to the layer.
    /// </param>
    public Conv2D(int inChannels, int outChannels, int kernelSize, int stride = 1, int padding = 0, bool bias = true, Random? xavier = null)
    {
        if (inChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inChannels));
        if (outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outChannels));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding));

        _inChannels = inChannels;
        _outChannels = outChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = padding;
        if (bias && xavier is not null)
        {
            _layer = ConvolutionalLayer<T>.WithInputDepth(inChannels, outChannels, kernelSize, stride, padding,
                initializationStrategy: new Initialization.ZeroInitializationStrategy<T>());
            CvTensorOps<T>.FillUniform(_layer.GetFilters(), xavier, Math.Sqrt(6.0 / (((double)inChannels + outChannels) * kernelSize * kernelSize)));
            return;
        }

        if (bias)
        {
            _layer = new ConvolutionalLayer<T>(outChannels, kernelSize, stride, padding,
                (Interfaces.IActivationFunction<T>?)null);
            return;
        }

        _layer = ConvolutionalLayer<T>.WithInputDepth(inChannels, outChannels, kernelSize, stride, padding,
            initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(), biasMode: Enums.BiasMode.Never);
        CvTensorOps<T>.FillUniform(_layer.GetFilters(), LayerInitializationSeedScope.NextRandom(), 1.0 / Math.Sqrt((double)inChannels * kernelSize * kernelSize));
    }

    public Tensor<T> Forward(Tensor<T> input)
    {
        // Validate runtime input channel count matches the shim's
        // construction-time _inChannels. The underlying lazy
        // ConvolutionalLayer infers in-channels from input.Shape on
        // first Forward — if the caller passes a tensor whose channel
        // dim doesn't match what the shim was built for, the layer
        // resolves to the runtime count and the shim's later
        // Weights/Bias slicing (which uses the construction-time
        // _inChannels) silently misaligns. Throw loud rather than
        // ship corrupted weight inspections.
        // Conv2D backbone shim only supports NCHW (rank 4). Reject lower
        // ranks explicitly: a rank-3 [C, H, W] would let runtimeChannels
        // read input.Shape[1] = H and throw a misleading "channels" error
        // that leads the caller to fix the wrong axis. ConvolutionalLayer
        // itself accepts rank-3, but the BackboneBase contract is NCHW-
        // only — backbones produce batched feature maps.
        if (input.Shape.Length < 4)
        {
            throw new ArgumentException(
                $"Conv2D backbone shim requires NCHW (rank 4) input; got rank {input.Shape.Length} " +
                $"with shape [{string.Join(",", input.Shape)}]. Detection backbones operate on " +
                "batched feature maps — add a leading batch dimension before passing through.",
                nameof(input));
        }
        int runtimeChannels = input.Shape[1]; // NCHW
        if (runtimeChannels != _inChannels)
            throw new ArgumentException(
                $"Conv2D shim was constructed for inChannels={_inChannels} but input has " +
                $"{runtimeChannels} channels along axis 1 (NCHW). The shim's parameter slicing " +
                $"depends on the construction-time channel count; reconstruct the shim with the " +
                $"correct inChannels or reshape the input.",
                nameof(input));
        if (_initialBias is { } bias && !_layer.IsShapeResolved)
        {
            // The wrapped layer is lazy, so its bias only exists once its shape resolves. Resolve it from this
            // input and set the bias before the first output is computed.
            _layer.ResolveFromShape(input.Shape.ToArray());
            ApplyInitialBias(bias);
        }
        return _layer.Forward(input);
    }

    // The value every output channel's bias starts at, pending the lazy layer's first forward.
    private double? _initialBias;

    /// <summary>
    /// Sets the value every output channel's bias starts at: now if the layer has resolved its shape, otherwise on
    /// its first forward, before that forward's output. Weights already resolved, whether trained or loaded, are
    /// left alone, so this never overwrites restored parameters.
    /// </summary>
    internal void InitializeBias(double value)
    {
        if (_layer.IsShapeResolved) return;
        _initialBias = value;
    }

    private void ApplyInitialBias(double value)
    {
        _initialBias = null;
        var bias = _layer.GetBiases() ?? throw new InvalidOperationException("Conv2D shim layer was built without a bias.");
        bias.Fill(AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>().FromDouble(value));
    }

    public long GetParameterCount() => _layer.ParameterCount;

    /// <inheritdoc />
    /// <remarks>Describes the same underlying state as the live chunks without initializing lazy weights.</remarks>
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout() => _layer.GetParameterLayout();

    // The shim implements IParameterSource<T> by delegating to the layer it wraps. Without this
    // the wrapped weights were invisible to ModelBase's parameter registry: a detection or OCR
    // model built from these shims reported only its backbone and neck from GetParameters(), so
    // every head weight was missing from the flat parameter vector -- and therefore from
    // Serialize/Deserialize, and therefore from the rebuild-and-reload DeepCopy, which handed
    // back a copy whose head had been re-initialised from scratch.
    //
    // The wrapped layer is lazy: it resolves its input depth on first Forward(). Before that
    // resolution it honestly reports zero parameters rather than throwing, so registration at
    // construction is safe and the count fills in once shapes are known.
    /// <inheritdoc />
    public long ParameterCount => _layer.IsShapeResolved ? _layer.ParameterCount : 0L;

    /// <inheritdoc />
    public Vector<T> GetParameters() =>
        _layer.IsShapeResolved ? _layer.GetParameters() : new Vector<T>(0);

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            return;
        }

        _layer.SetParameters(parameters);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Forwards the wrapped layer's own chunks, which are the live tensors its forward pass reads, so
    /// a trainer handed these chunks updates the real weights. Before the lazy layer has resolved its
    /// shape it owns nothing yet and yields nothing.
    /// </remarks>
    public IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        if (!_layer.IsShapeResolved)
        {
            return Array.Empty<AiDotNet.Models.Parameters.ParameterChunk<T>>();
        }

        return ((AiDotNet.Models.Parameters.IParameterChunkSource<T>)_layer).GetParameterStateChunks();
    }


    public void WriteParameters(BinaryWriter writer) =>
        BackboneSerialization.WriteLayerParameters(writer, _layer);

    public void ReadParameters(BinaryReader reader) =>
        BackboneSerialization.ReadLayerParameters(reader, _layer);

    public Tensor<T> Weights
    {
        get
        {
            if (!_layer.IsShapeResolved)
                throw new InvalidOperationException(
                    "Conv2D weights are unavailable until the layer's first Forward(): " +
                    "input depth is still the lazy sentinel.");
            var p = _layer.GetParameters();
            int weightLen = _outChannels * _inChannels * _kernelSize * _kernelSize;
            var arr = p.AsSpan().Slice(0, weightLen).ToArray();
            return new Tensor<T>(new[] { _outChannels, _inChannels, _kernelSize, _kernelSize }, new Vector<T>(arr));
        }
    }

    public Tensor<T> Bias
    {
        get
        {
            if (!_layer.IsShapeResolved)
                throw new InvalidOperationException(
                    "Conv2D bias is unavailable until the layer's first Forward().");
            var p = _layer.GetParameters();
            int weightLen = _outChannels * _inChannels * _kernelSize * _kernelSize;
            var arr = p.AsSpan().Slice(weightLen, _outChannels).ToArray();
            return new Tensor<T>(new[] { _outChannels }, new Vector<T>(arr));
        }
    }
}

/// <summary>Thin adapter around <see cref="DenseLayer{T}"/> for legacy detection-head call sites.</summary>
internal class Dense<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    private readonly DenseLayer<T> _layer;

    /// <summary>The wrapped layer, so a model holding this shim registers, trains and restores its parameters.</summary>
    /// <remarks>
    /// The generated parameter registration follows the EnumerateLayers convention and does not see through a
    /// type that is not itself a layer. Without this, CRNN registered only its LSTMs: its seven convolutions and
    /// output layer were missing from GetParameters, so SetParameters never reached them and a clone rebuilt them
    /// from a separate path that disagreed with the original.
    /// </remarks>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        yield return _layer;
    }
    private readonly int _inDim;
    private readonly int _outDim;

    /// <summary>The wrapped layer, for loaders that copy a checkpoint into its weights.</summary>
    internal DenseLayer<T> Layer => _layer;

    public int InputSize => _inDim;
    public int OutputSize => _outDim;

    public Dense(int inDim, int outDim)
    {
        if (inDim <= 0) throw new ArgumentOutOfRangeException(nameof(inDim), "inDim must be positive.");
        if (outDim <= 0) throw new ArgumentOutOfRangeException(nameof(outDim), "outDim must be positive.");

        _inDim = inDim;
        _outDim = outDim;
        _layer = new DenseLayer<T>(outDim, (Interfaces.IActivationFunction<T>?)null);
    }

    /// <summary>
    /// Applies this linear layer independently to every position of a sequence: input
    /// <c>[..., inDim]</c>, output <c>[..., outDim]</c>.
    /// </summary>
    /// <remarks>
    /// The detection and OCR blocks used to do this one position at a time - copy a row into a fresh
    /// <c>[1, inDim]</c> tensor, run Forward, copy the result back - which is both slow and invisible to
    /// the autodiff tape. Folding the leading axes into one batch dimension gives the same per-row result
    /// (a linear map treats rows independently) through engine reshapes the tape records.
    /// </remarks>
    public Tensor<T> ForwardTokens(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank <= 2)
        {
            return Forward(input);
        }

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int rows = 1;
        var outShape = new int[rank];
        for (int d = 0; d < rank - 1; d++)
        {
            rows *= input.Shape[d];
            outShape[d] = input.Shape[d];
        }

        outShape[rank - 1] = _outDim;
        var flat = engine.Reshape(input, new[] { rows, input.Shape[rank - 1] });
        return engine.Reshape(Forward(flat), outShape);
    }

    public Tensor<T> Forward(Tensor<T> input)
    {
        // Validate runtime input feature size against the shim's
        // construction-time _inDim. DenseLayer<T> can resize its weight
        // matrix when the runtime feature dim differs (lazy resize via
        // shape resolution); the shim's Weights/Bias slicing uses the
        // construction-time _inDim, so a runtime-resize would silently
        // reshape the underlying matrix and break the shim's
        // serialization / inspection contract. Validate input.Shape[^1]
        // (last dim = features for any rank ≥ 1) and throw on mismatch.
        if (input.Shape.Length >= 1)
        {
            int runtimeFeatures = input.Shape[input.Shape.Length - 1];
            if (runtimeFeatures != _inDim)
                throw new ArgumentException(
                    $"Dense shim was constructed for inDim={_inDim} but input has " +
                    $"{runtimeFeatures} features along the last axis. The shim's parameter " +
                    $"slicing depends on the construction-time inDim; reconstruct the shim " +
                    $"with the correct inDim or reshape the input.",
                    nameof(input));
        }
        return _layer.Forward(input);
    }

    public long GetParameterCount() => _layer.ParameterCount;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout() => _layer.GetParameterLayout();

    // The shim implements IParameterSource<T> by delegating to the layer it wraps. Without this
    // the wrapped weights were invisible to ModelBase's parameter registry: a detection or OCR
    // model built from these shims reported only its backbone and neck from GetParameters(), so
    // every head weight was missing from the flat parameter vector -- and therefore from
    // Serialize/Deserialize, and therefore from the rebuild-and-reload DeepCopy, which handed
    // back a copy whose head had been re-initialised from scratch.
    //
    // The wrapped layer is lazy: it resolves its input depth on first Forward(). Before that
    // resolution it honestly reports zero parameters rather than throwing, so registration at
    // construction is safe and the count fills in once shapes are known.
    /// <inheritdoc />
    public long ParameterCount => _layer.IsShapeResolved ? _layer.ParameterCount : 0L;

    /// <inheritdoc />
    public Vector<T> GetParameters() =>
        _layer.IsShapeResolved ? _layer.GetParameters() : new Vector<T>(0);

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            return;
        }

        _layer.SetParameters(parameters);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Forwards the wrapped layer's own chunks, which are the live tensors its forward pass reads, so
    /// a trainer handed these chunks updates the real weights. Before the lazy layer has resolved its
    /// shape it owns nothing yet and yields nothing.
    /// </remarks>
    public IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        if (!_layer.IsShapeResolved)
        {
            return Array.Empty<AiDotNet.Models.Parameters.ParameterChunk<T>>();
        }

        return ((AiDotNet.Models.Parameters.IParameterChunkSource<T>)_layer).GetParameterStateChunks();
    }


    public void WriteParameters(BinaryWriter writer) =>
        BackboneSerialization.WriteLayerParameters(writer, _layer);

    public void ReadParameters(BinaryReader reader) =>
        BackboneSerialization.ReadLayerParameters(reader, _layer);

    public Tensor<T> Weights
    {
        get
        {
            if (!_layer.IsShapeResolved)
                throw new InvalidOperationException(
                    "Dense weights are unavailable until the layer's first Forward().");
            var p = _layer.GetParameters();
            int wlen = _inDim * _outDim;
            var arr = p.AsSpan().Slice(0, wlen).ToArray();
            // Match DenseLayer's underlying weight shape [inputSize, outputSize]
            // (see DenseLayer.cs:434 — TensorAllocator.Rent<T>([inputSize, outputSize])).
            // Returning [_outDim, _inDim] without transposing the flat data
            // would mis-shape the matrix for any caller that reads .Weights
            // expecting the layer's native layout.
            return new Tensor<T>(new[] { _inDim, _outDim }, new Vector<T>(arr));
        }
    }

    public Tensor<T> Bias
    {
        get
        {
            if (!_layer.IsShapeResolved)
                throw new InvalidOperationException(
                    "Dense bias is unavailable until the layer's first Forward().");
            var p = _layer.GetParameters();
            int wlen = _inDim * _outDim;
            var arr = p.AsSpan().Slice(wlen, _outDim).ToArray();
            return new Tensor<T>(new[] { _outDim }, new Vector<T>(arr));
        }
    }
}

/// <summary>Thin adapter around <see cref="MultiHeadAttentionLayer{T}"/>.</summary>
internal class MultiHeadSelfAttention<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    private readonly MultiHeadAttentionLayer<T> _layer;

    /// <summary>The wrapped layer, so a model holding this shim registers, trains and restores its parameters.</summary>
    /// <remarks>
    /// The generated parameter registration follows the EnumerateLayers convention and does not see through a
    /// type that is not itself a layer. Without this, CRNN registered only its LSTMs: its seven convolutions and
    /// output layer were missing from GetParameters, so SetParameters never reached them and a clone rebuilt them
    /// from a separate path that disagreed with the original.
    /// </remarks>
    internal IEnumerable<LayerBase<T>> EnumerateLayers()
    {
        yield return _layer;
    }
    private readonly int _dim;
    private readonly int _numHeads;

    public MultiHeadSelfAttention(int dim, int numHeads)
    {
        if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (dim % numHeads != 0)
            throw new ArgumentException(
                $"dim ({dim}) must be evenly divisible by numHeads ({numHeads}); got remainder {dim % numHeads}.",
                nameof(dim));

        _dim = dim;
        _numHeads = numHeads;
        _layer = new MultiHeadAttentionLayer<T>(numHeads, dim / numHeads,
            (Interfaces.IActivationFunction<T>?)null);
    }

    public Tensor<T> Forward(Tensor<T> input) => _layer.Forward(input);

    public long GetParameterCount() => _layer.ParameterCount;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout() => _layer.GetParameterLayout();

    // The shim implements IParameterSource<T> by delegating to the layer it wraps. Without this
    // the wrapped weights were invisible to ModelBase's parameter registry: a detection or OCR
    // model built from these shims reported only its backbone and neck from GetParameters(), so
    // every head weight was missing from the flat parameter vector -- and therefore from
    // Serialize/Deserialize, and therefore from the rebuild-and-reload DeepCopy, which handed
    // back a copy whose head had been re-initialised from scratch.
    //
    // The wrapped layer is lazy: it resolves its input depth on first Forward(). Before that
    // resolution it honestly reports zero parameters rather than throwing, so registration at
    // construction is safe and the count fills in once shapes are known.
    /// <inheritdoc />
    public long ParameterCount => _layer.IsShapeResolved ? _layer.ParameterCount : 0L;

    /// <inheritdoc />
    public Vector<T> GetParameters() =>
        _layer.IsShapeResolved ? _layer.GetParameters() : new Vector<T>(0);

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            return;
        }

        _layer.SetParameters(parameters);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Forwards the wrapped layer's own chunks, which are the live tensors its forward pass reads, so
    /// a trainer handed these chunks updates the real weights. Before the lazy layer has resolved its
    /// shape it owns nothing yet and yields nothing.
    /// </remarks>
    public IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        if (!_layer.IsShapeResolved)
        {
            return Array.Empty<AiDotNet.Models.Parameters.ParameterChunk<T>>();
        }

        return ((AiDotNet.Models.Parameters.IParameterChunkSource<T>)_layer).GetParameterStateChunks();
    }


    public void WriteParameters(BinaryWriter writer) =>
        BackboneSerialization.WriteLayerParameters(writer, _layer);

    public void ReadParameters(BinaryReader reader) =>
        BackboneSerialization.ReadLayerParameters(reader, _layer);
}

/// <summary>
/// Adapter around <see cref="BatchNormalizationLayer{T}"/> for detection heads: 2-D batch
/// normalisation over the channel axis of an NCHW tensor, with learnable scale and shift and running
/// statistics for inference.
/// </summary>
/// <remarks>
/// Batch statistics are used while the owning model is in training mode and the running statistics
/// otherwise, so the owner must forward <see cref="SetTrainingMode"/>. The running statistics are not
/// trainable, but they are part of the model and are saved and restored with it.
/// </remarks>
internal class BatchNorm2D<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    private readonly BatchNormalizationLayer<T> _layer;
    private readonly int _channels;

    public BatchNorm2D(int channels)
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        _channels = channels;
        _layer = new BatchNormalizationLayer<T>(channels);
    }

    /// <summary>The wrapped layer.</summary>
    internal BatchNormalizationLayer<T> Layer => _layer;

    // Live views, so pretrained batch-norm state (PyTorch weight, bias, running_mean, running_var) can be
    // copied in place.
    public Tensor<T> Gamma => _layer.GetGamma();
    public Tensor<T> Beta => _layer.GetBeta();
    public Tensor<T> RunningMean => _layer.GetRunningMean();
    public Tensor<T> RunningVariance => _layer.GetRunningVariance();

    public Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Shape.Length != 4 || input.Shape[1] != _channels)
        {
            throw new ArgumentException(
                $"BatchNorm2D expects NCHW input with {_channels} channels; got [{string.Join(",", input.Shape)}].",
                nameof(input));
        }

        return _layer.Forward(input);
    }

    public void SetTrainingMode(bool training) => _layer.SetTrainingMode(training);

    public long GetParameterCount() => _layer.ParameterCount;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout() => _layer.GetParameterLayout();

    /// <inheritdoc />
    public long ParameterCount => _layer.ParameterCount;

    /// <inheritdoc />
    public Vector<T> GetParameters() => _layer.GetParameters();

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            return;
        }

        _layer.SetParameters(parameters);
    }

    /// <inheritdoc />
    public IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
        => ((AiDotNet.Models.Parameters.IParameterChunkSource<T>)_layer).GetParameterStateChunks();

    public void WriteParameters(BinaryWriter writer)
    {
        BackboneSerialization.WriteLayerParameters(writer, _layer);
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var statistic in new[] { _layer.GetRunningMean(), _layer.GetRunningVariance() })
        {
            writer.Write(statistic.Length);
            for (int i = 0; i < statistic.Length; i++)
            {
                writer.Write(ops.ToDouble(statistic[i]));
            }
        }
    }

    public void ReadParameters(BinaryReader reader)
    {
        BackboneSerialization.ReadLayerParameters(reader, _layer);
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var statistic in new[] { _layer.GetRunningMean(), _layer.GetRunningVariance() })
        {
            int length = reader.ReadInt32();
            if (length != statistic.Length)
            {
                throw new InvalidDataException(
                    $"BatchNorm2D running statistic has {length} values on the wire; the layer has {statistic.Length}.");
            }

            for (int i = 0; i < length; i++)
            {
                statistic[i] = ops.FromDouble(reader.ReadDouble());
            }
        }
    }
}

/// <summary>
/// Adapter around <see cref="DeconvolutionalLayer{T}"/> for detection heads: a transposed 2-D
/// convolution with no activation (the layer's own default is ReLU, so identity is passed explicitly).
/// </summary>
internal class ConvTranspose2D<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    private readonly DeconvolutionalLayer<T> _layer;
    private readonly int _inChannels;

    /// <summary>The wrapped layer, for loaders that copy a checkpoint into its weights.</summary>
    internal DeconvolutionalLayer<T> Layer => _layer;

    /// <summary>Creates the convolution.</summary>
    /// <param name="inChannels">The input's channels.</param>
    /// <param name="outChannels">The output's channels.</param>
    /// <param name="kernelSize">The kernel's side.</param>
    /// <param name="stride">The factor the input's sides grow by when it equals the kernel's side.</param>
    /// <param name="random">
    /// Where to draw weights and biases that exist at once and start as PyTorch's do, uniform within
    /// 1 / sqrt(outChannels * kernelSize^2). Null leaves both to the layer.
    /// </param>
    public ConvTranspose2D(int inChannels, int outChannels, int kernelSize, int stride, Random? random = null)
    {
        if (inChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inChannels));
        if (outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outChannels));
        _inChannels = inChannels;
        var identity = new AiDotNet.ActivationFunctions.IdentityActivation<T>();
        if (random is null)
        {
            _layer = new DeconvolutionalLayer<T>(outChannels, kernelSize, stride, padding: 0, activationFunction: identity);
            return;
        }

        _layer = DeconvolutionalLayer<T>.WithInputDepth(inChannels, outChannels, kernelSize, stride, padding: 0, activationFunction: identity);
        _layer.MaterializeParameters();
        double bound = 1.0 / Math.Sqrt((double)outChannels * kernelSize * kernelSize);
        foreach (var tensor in _layer.GetTrainableParameters()) CvTensorOps<T>.FillUniform(tensor, random, bound);
    }

    public Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Shape.Length != 4 || input.Shape[1] != _inChannels)
        {
            throw new ArgumentException(
                $"ConvTranspose2D expects NCHW input with {_inChannels} channels; got [{string.Join(",", input.Shape)}].",
                nameof(input));
        }

        return _layer.Forward(input);
    }

    public long GetParameterCount() => _layer.IsShapeResolved ? _layer.ParameterCount : 0L;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout() => _layer.GetParameterLayout();

    /// <inheritdoc />
    public long ParameterCount => GetParameterCount();

    /// <inheritdoc />
    public Vector<T> GetParameters() => _layer.IsShapeResolved ? _layer.GetParameters() : new Vector<T>(0);

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            return;
        }

        _layer.SetParameters(parameters);
    }

    /// <inheritdoc />
    public IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
        => _layer.IsShapeResolved
            ? ((AiDotNet.Models.Parameters.IParameterChunkSource<T>)_layer).GetParameterStateChunks()
            : Array.Empty<AiDotNet.Models.Parameters.ParameterChunk<T>>();

    public void WriteParameters(BinaryWriter writer) => BackboneSerialization.WriteLayerParameters(writer, _layer);

    public void ReadParameters(BinaryReader reader) => BackboneSerialization.ReadLayerParameters(reader, _layer);
}
