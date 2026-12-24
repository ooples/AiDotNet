using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements a Dense Block from the DenseNet architecture.
/// </summary>
/// <remarks>
/// <para>
/// A Dense Block is the core building block of DenseNet. It contains multiple layers where
/// each layer receives feature maps from ALL preceding layers (dense connectivity).
/// This creates strong gradient flow and feature reuse throughout the network.
/// </para>
/// <para>
/// Architecture of a Dense Block with n layers:
/// <code>
/// Input (k0 channels)
///   ↓
/// Layer 1: BN → ReLU → Conv1x1 → BN → ReLU → Conv3x3 → Output1 (k channels)
///   ↓ concat
/// [Input, Output1] (k0 + k channels)
///   ↓
/// Layer 2: BN → ReLU → Conv1x1 → BN → ReLU → Conv3x3 → Output2 (k channels)
///   ↓ concat
/// [Input, Output1, Output2] (k0 + 2k channels)
///   ↓
/// ... (continues for n layers)
///   ↓
/// Final: [Input, Output1, ..., OutputN] (k0 + n*k channels)
/// </code>
/// Where k is the growth rate (number of channels added per layer).
/// </para>
/// <para>
/// <b>For Beginners:</b> Dense connectivity means each layer can directly access
/// features from all previous layers, promoting feature reuse and reducing
/// the need for redundant feature learning.
///
/// Key benefits:
/// - Strong gradient flow (helps with training very deep networks)
/// - Feature reuse (each layer can use features from all previous layers)
/// - Fewer parameters (layers can be narrow since they share features)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Residual)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.High, TestInputShape = "4, 8, 8", TestConstructorArgs = "4, 3")]
// Both ranks come from OnFirstForward naming them itself - "requires rank-3 [C,H,W] or rank-4
// [B,C,H,W] input" - and rejecting everything else. The concatenation helper picks its channel axis the
// same way ("a.Shape.Length == 4 ? 1 : 0"), so the output keeps the rank it was given.
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class DenseBlock<T> : LayerBase<T>, ILayerSerializationExtras<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// From this layer's own <c>ResolveShapes(new[] { channels, height, width },
    /// new[] { channels + _numLayers * _growthRate, height, width })</c> in
    /// <see cref="OnFirstForward"/>. The spatial extent survives because every inner
    /// <see cref="DenseBlockLayer{T}"/> is same-padded, and the channel count GROWS BY A CONSTANT: the
    /// block concatenates the input with one growth-rate slab per layer, so the increase depends on
    /// the block's configuration and not at all on how many channels arrived.
    /// </para>
    /// <para>
    /// FIXED WOULD BE WRONG HERE, and that is the point worth recording. The output channel count is
    /// <c>in + numLayers*growthRate</c>, not a constant - a DenseNet block is defined by what it ADDS.
    /// Freezing the sum observed at one input width would make the contract right for exactly one
    /// upstream layer and silently wrong for every other.
    /// </para>
    /// <para>
    /// An additive offset looks like it needs a form the vocabulary does not have. It does not:
    /// with stride 1 and dilation 1 the window formula reduces to <c>in + 2*padding - (kernel-1)</c>,
    /// which reaches any non-negative offset. An even offset uses <c>kernel: 1</c> and half the offset
    /// as padding; an odd one uses <c>kernel: 2</c>, whose extra <c>-1</c> absorbs the parity. That is
    /// the same identity <c>CroppingLayer</c> uses to express a constant trim, run in the other
    /// direction.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_numLayers <= 0 || _growthRate <= 0) return null;

        int added = _numLayers * _growthRate;
        // Encode "in + added" as a window: even offsets need no parity correction, odd ones borrow
        // the -(kernel-1) term to supply it.
        var grow = (added % 2 == 0)
            ? AxisRelation.Window(TensorAxis.Channels, kernel: 1, stride: 1, padding: added / 2)
            : AxisRelation.Window(TensorAxis.Channels, kernel: 2, stride: 1, padding: (added + 1) / 2);

        var channels = new OutputAxisContract(TensorAxis.Channels, grow);
        OutputAxisContract Pass(TensorAxis a) => new(a, AxisRelation.Same(a));

        return inputRank switch
        {
            3 => new[] { channels, Pass(TensorAxis.Height), Pass(TensorAxis.Width) },
            4 => new[]
            {
                Pass(TensorAxis.Batch), channels, Pass(TensorAxis.Height), Pass(TensorAxis.Width),
            },
            _ => null,
        };
    }

    private readonly List<DenseBlockLayer<T>> _layers;
    private readonly int _numLayers;
    private readonly int _growthRate;
    private readonly double _bnMomentum;
    private readonly bool _convolutionBias;
    private readonly double _dropRate;
    // Non-readonly: lazy ctor leaves _inputChannels = -1 until
    // OnFirstForward resolves it from the runtime input tensor.
    private int _inputChannels;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var l in _layers) l.ClearGradients();
    }

    /// <summary>
    /// Gets the number of layers in this dense block.
    /// </summary>
    public int NumLayers => _numLayers;

    /// <summary>
    /// Gets the growth rate (channels added per layer).
    /// </summary>
    public int GrowthRate => _growthRate;

    /// <summary>
    /// Gets the number of output channels (inputChannels + numLayers × growthRate).
    /// Returns the sentinel <c>-1</c> until <see cref="OnFirstForward"/> resolves
    /// the input channel count; downstream planning that needs this at
    /// construction time should compute it from the previous layer's
    /// output channel count instead.
    /// </summary>
    public int OutputChannels => _inputChannels < 0 ? -1 : _inputChannels + _numLayers * _growthRate;

    /// <summary>
    /// Initializes a new instance of the <see cref="DenseBlock{T}"/> class.
    /// </summary>
    /// <param name="inputChannels">The number of input channels.</param>
    /// <param name="numLayers">The number of layers in the dense block.</param>
    /// <param name="growthRate">The number of channels each layer adds (k in the paper).</param>
    /// <param name="inputHeight">The input feature map height.</param>
    /// <param name="inputWidth">The input feature map width.</param>
    /// <param name="bnMomentum">Batch normalization momentum (default: 0.1).</param>
    /// <summary>
    /// Lazy ctor — input depth/height/width come from the first
    /// <see cref="Forward"/> call (<see cref="OnFirstForward"/>); only
    /// numLayers/growthRate/bnMomentum are required at construction.
    /// Each inner <see cref="DenseBlockLayer{T}"/> resolves its own
    /// input channel count lazily on its own first Forward.
    /// </summary>
    public DenseBlock(
        int numLayers,
        int growthRate,
        double bnMomentum)
        : this(numLayers, growthRate, bnMomentum, convolutionBias: true)
    {
    }

    /// <summary>
    /// Lazy ctor with the convolutions' bias stated.
    /// </summary>
    /// <param name="numLayers">The number of layers in the dense block.</param>
    /// <param name="growthRate">The number of channels each layer adds (k in the paper).</param>
    /// <param name="bnMomentum">Batch normalization momentum.</param>
    /// <param name="convolutionBias">
    /// Whether the convolutions carry a bias. Every DenseNet convolution feeds a BatchNorm (directly, or through the
    /// concatenation or the transition's average pool), whose shift makes a per-channel bias unobservable, so the
    /// reference architecture (torchvision <c>densenet121</c>) has none; <c>true</c> keeps the historical layout.
    /// </param>
    /// <param name="dropRate">The share of each layer's new features dropped while training.</param>
    public DenseBlock(
        int numLayers,
        int growthRate,
        double bnMomentum = 0.1,
        bool convolutionBias = true,
        double dropRate = 0)
        : base(
            inputShape: [-1, -1, -1],
            outputShape: [-1, -1, -1])
    {
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (growthRate <= 0) throw new ArgumentOutOfRangeException(nameof(growthRate));

        _inputChannels = -1; // resolved in OnFirstForward
        _numLayers = numLayers;
        _growthRate = growthRate;
        _bnMomentum = bnMomentum;
        _convolutionBias = convolutionBias;
        _dropRate = dropRate;
        _layers = new List<DenseBlockLayer<T>>(numLayers);

        for (int i = 0; i < numLayers; i++)
        {
            var layer = new DenseBlockLayer<T>(growthRate, bnMomentum, convolutionBias, dropRate);
            _layers.Add(layer);
            RegisterSubLayer(layer);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Resolves the input channel count from <c>input.Shape</c> and locks
    /// the block's <see cref="OutputChannels"/> = inputChannels + numLayers
    /// × growthRate. Each inner <see cref="DenseBlockLayer{T}"/> resolves
    /// its own per-block input channel count (which grows by
    /// <c>growthRate</c> per layer) on its own first Forward.
    /// </remarks>
    protected override void OnFirstForward(Tensor<T> input)
    {
        // Use the public Shape property rather than the internal _shape
        // field so we go through Tensor<T>'s encapsulation boundary —
        // future changes that add validation, lazy-eval or proxy logic
        // to Shape get applied uniformly to every consumer.
        var s = input.Shape;
        int channels, height, width;
        if (s.Length == 3) { channels = s[0]; height = s[1]; width = s[2]; }
        else if (s.Length == 4) { channels = s[1]; height = s[2]; width = s[3]; }
        else
            throw new ArgumentException(
                $"DenseBlock requires rank-3 [C,H,W] or rank-4 [B,C,H,W] input; got rank {s.Length}.",
                nameof(input));

        _inputChannels = channels;

        // Drive each inner DenseBlockLayer's shape resolution AND weight
        // allocation. ResolveShapesOnly would skip weight allocation here,
        // but DenseBlockLayer.OnFirstForward itself already calls
        // ResolveFromShape on its inner BN/Conv sub-layers (which DO
        // allocate), so the RNG-neutrality the "Only" variant promises is
        // already broken at this layer; use ResolveFromShape directly so
        // GetParameters().Length is correct AND consistent with what a
        // real Forward will allocate. Per DenseNet semantics, each inner
        // layer receives the accumulated [previous-features +
        // concatenated-growth] tensor.
        int currentChannels = channels;
        foreach (var layer in _layers)
        {
            layer.ResolveFromShape(new[] { currentChannels, height, width });
            currentChannels += _growthRate;
        }

        ResolveShapes(
            new[] { channels, height, width },
            new[] { channels + _numLayers * _growthRate, height, width });

        // Replay parameters that arrived via Deserialize → SetParameters
        // before inner-layer shapes were resolved.
        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            ApplyParameters(pending);
        }
    }

    /// <summary>
    /// Performs the forward pass of the Dense Block.
    /// </summary>
    /// <param name="input">The input tensor [B, C, H, W].</param>
    /// <returns>The output tensor with all layer outputs concatenated.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Lazy gate — drives inner-layer shape resolution so any
        // Deserialize-buffered parameters get a chance to be replayed
        // before the inner-layer Forwards consume their weights.
        if (!IsShapeResolved) OnFirstForward(input);

        // Not while a layer observer is recording: it keeps the dense layers' inputs and outputs to read afterwards.
        if (!IsTrainingMode && !GradientRecording.IsRecording<T>()
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
            && AiDotNetEngine.Current is DirectGpuTensorEngine gpu)
            return ForwardReleasingLayerIntermediates(input, gpu);

        // Current feature maps (accumulated)
        var currentFeatures = input;

        foreach (var layer in _layers)
        {
            // Each layer takes ALL previous features as input
            var layerOutput = layer.Forward(currentFeatures);

            // Concatenate new features with existing features along channel dimension
            currentFeatures = ConcatenateChannels(currentFeatures, layerOutput);
        }

        return currentFeatures;
    }

    /// <summary>
    /// The GPU inference forward: each dense layer runs in its own <see cref="TensorScope"/>, so its intermediates (the
    /// BatchNorm, ReLU and convolution outputs, and its new features once concatenated) free their device memory when the
    /// layer is done, and the running concatenation a layer consumed is freed as soon as the next one exists, as PyTorch
    /// frees a tensor at its last reference. Nothing is kept for a backward pass. On the CPU a scope frees nothing.
    /// </summary>
    /// <remarks>
    /// A scope hands a kept result to the scope enclosing it, so keeping each layer's concatenation alone left all of a
    /// block's concatenations alive until the enclosing Predict ended: for L layers of growth k on c input channels that
    /// is L*c + k*L*(L+1)/2 channels of feature map, against the c + k*L the block's output needs (#2383).
    /// </remarks>
    private Tensor<T> ForwardReleasingLayerIntermediates(Tensor<T> input, DirectGpuTensorEngine gpu)
    {
        long activationsBefore = gpu.ActivationCacheTimestampSnapshot();
        var currentFeatures = input;
        Tensor<T>? consumed = null;
        foreach (var layer in _layers)
        {
            Tensor<T> concatenated;
            using (var scope = TensorScope.Begin())
            {
                var layerOutput = layer.Forward(currentFeatures);
                concatenated = scope.Keep(ConcatenateChannels(currentFeatures, layerOutput));
            }

            // The concatenation this layer read is this block's own result and nothing reads it again: the next layer
            // reads the new one. The block's input is the caller's and is never released here.
            if (consumed is not null)
                DeviceIntermediates.ReleaseConsumed(gpu, consumed, activationsBefore, concatenated, input);
            consumed = concatenated;
            currentFeatures = concatenated;
        }
        return currentFeatures;
    }

    /// <summary>
    /// Updates the parameters of all sub-layers.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in _layers)
        {
            layer.UpdateParameters(learningRate);
        }
    }

    [Scratch]
    private Vector<T>? _pendingParameters;

    private void ApplyParameters(Vector<T> parameters)
    {
        int offset = 0;
        foreach (var layer in _layers)
        {
            // Each inner layer also buffers: distribute by handing over
            // its slice (still-unknown size) so its own SetParameters
            // can buffer/replay independently.
            int count = layer.GetParameters().Length;
            layer.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString();
        metadata["NumLayers"] = _numLayers.ToString();
        metadata["GrowthRate"] = _growthRate.ToString();
        metadata["BnMomentum"] = _bnMomentum.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["ConvolutionBias"] = _convolutionBias.ToString();
        metadata["DropRate"] = _dropRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>
    /// Resets the internal state of the block.
    /// </summary>
    public override void ResetState()
    {
        foreach (var layer in _layers)
        {
            layer.ResetState();
        }
    }

    #region Helper Methods

    /// <summary>
    /// Concatenates two tensors along the channel dimension (dim=0 for CHW, dim=1 for NCHW).
    /// </summary>
    private Tensor<T> ConcatenateChannels(Tensor<T> a, Tensor<T> b)
    {
        // Channel axis is 0 for 3D (CHW) and 1 for 4D (NCHW)
        int channelAxis = a.Shape.Length == 4 ? 1 : 0;
        return Engine.TensorConcatenate([a, b], axis: channelAxis);
    }

    /// <summary>
    /// Splits a gradient tensor along the channel dimension (dim=0 for CHW, dim=1 for NCHW).
    /// </summary>
    private (Tensor<T> first, Tensor<T> second) SplitGradient(Tensor<T> grad, int firstChannels, int secondChannels)
    {
        // Handle 3D tensors (CHW format)
        if (grad.Shape.Length == 3)
        {
            int height = grad.Shape[1];
            int width = grad.Shape[2];

            var first = new Tensor<T>([firstChannels, height, width]);
            var second = new Tensor<T>([secondChannels, height, width]);

            int spatialSize = height * width;

            for (int c = 0; c < firstChannels; c++)
            {
                for (int hw = 0; hw < spatialSize; hw++)
                {
                    int srcIdx = c * spatialSize + hw;
                    int dstIdx = c * spatialSize + hw;
                    first.Data.Span[dstIdx] = grad.Data.Span[srcIdx];
                }
            }

            for (int c = 0; c < secondChannels; c++)
            {
                for (int hw = 0; hw < spatialSize; hw++)
                {
                    int srcIdx = (firstChannels + c) * spatialSize + hw;
                    int dstIdx = c * spatialSize + hw;
                    second.Data.Span[dstIdx] = grad.Data.Span[srcIdx];
                }
            }

            return (first, second);
        }

        // Handle 4D tensors (NCHW format)
        int batch = grad.Shape[0];
        int height4D = grad.Shape[2];
        int width4D = grad.Shape[3];

        var first4D = new Tensor<T>([batch, firstChannels, height4D, width4D]);
        var second4D = new Tensor<T>([batch, secondChannels, height4D, width4D]);

        int totalChannels4D = firstChannels + secondChannels;
        int spatialSize4D = height4D * width4D;

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < firstChannels; c++)
            {
                for (int hw = 0; hw < spatialSize4D; hw++)
                {
                    int srcIdx = n * (totalChannels4D * spatialSize4D) + c * spatialSize4D + hw;
                    int dstIdx = n * (firstChannels * spatialSize4D) + c * spatialSize4D + hw;
                    first4D.Data.Span[dstIdx] = grad.Data.Span[srcIdx];
                }
            }

            for (int c = 0; c < secondChannels; c++)
            {
                for (int hw = 0; hw < spatialSize4D; hw++)
                {
                    int srcIdx = n * (totalChannels4D * spatialSize4D) + (firstChannels + c) * spatialSize4D + hw;
                    int dstIdx = n * (secondChannels * spatialSize4D) + c * spatialSize4D + hw;
                    second4D.Data.Span[dstIdx] = grad.Data.Span[srcIdx];
                }
            }
        }

        return (first4D, second4D);
    }

    /// <summary>
    /// Adds two gradient tensors of the same shape element-wise.
    /// </summary>
    private Tensor<T> AddGradients(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    #endregion

    // --- ILayerSerializationExtras: propagate nested DenseBlockLayer BN
    // running stats through the block's serialization. Each child
    // DenseBlockLayer implements its own ExtraParameters covering its two
    // BN sub-layers; we just chain them. Without this, post-training Clone
    // loses every block's running stats and inference diverges by
    // orders of magnitude (Clone_AfterTraining_ShouldPreserveLearnedWeights).

    int ILayerSerializationExtras<T>.ExtraParameterCount
    {
        get
        {
            int count = 0;
            foreach (var layer in _layers)
            {
                if (layer is ILayerSerializationExtras<T> ex)
                    count += ex.ExtraParameterCount;
            }
            return count;
        }
    }

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters()
    {
        var parts = new List<T>();
        foreach (var layer in _layers)
        {
            if (layer is ILayerSerializationExtras<T> ex)
                parts.AddRange(ex.GetExtraParameters().ToArray());
        }
        return new Vector<T>(parts.ToArray());
    }

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        int offset = 0;
        // Index loop instead of foreach + IndexOf: the original IndexOf call
        // inside the error message turned the loop O(n²) for no reason.
        // The error is only thrown on truncation, so we don't need IndexOf
        // for the happy path either — just track the index directly.
        for (int i = 0; i < _layers.Count; i++)
        {
            var layer = _layers[i];
            if (layer is ILayerSerializationExtras<T> ex)
            {
                int count = ex.ExtraParameterCount;
                if (offset + count > extraParameters.Length)
                    throw new ArgumentException(
                        $"Truncated extra-parameters at DenseBlockLayer #{i}: " +
                        $"need {offset + count} but got {extraParameters.Length}.");
                ex.SetExtraParameters(extraParameters.SubVector(offset, count));
                offset += count;
            }
        }

        // Reject surplus payload — silently dropping the tail would let
        // version-mismatched serialized blobs deserialize as if they
        // succeeded, masking schema drift between writer and reader.
        if (offset != extraParameters.Length)
        {
            throw new ArgumentException(
                $"DenseBlock extra-parameters payload had {extraParameters.Length} elements " +
                $"but only {offset} were consumed by sub-layer running stats. " +
                $"This usually means the serialized model was written with a different " +
                $"DenseBlock topology (numLayers / sub-layer composition) than the one " +
                $"being deserialized.");
        }
    }
}
