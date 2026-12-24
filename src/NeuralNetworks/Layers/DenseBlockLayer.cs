using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A single layer within a DenseBlock: BN-ReLU-Conv1x1-BN-ReLU-Conv3x3.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(NormalizesInput = true, IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, TestInputShape = "2, 4, 4, 4", TestConstructorArgs = "4")]
// Both ranks come from OnFirstForward naming them itself - "requires rank-3 [C,H,W] or rank-4
// [B,C,H,W] input" - and rejecting everything else.
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class DenseBlockLayer<T> : LayerBase<T>, ILayerSerializationExtras<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Straight from this layer's own <c>ResolveShapes(new[] { _inputChannels, height, width },
    /// new[] { _growthRate, height, width })</c> in <see cref="OnFirstForward"/>: the spatial extent
    /// is carried through and only the channel count changes.
    /// </para>
    /// <para>
    /// The spatial preservation is a real property of the composition, not an assumption. Both
    /// convolutions are built same-padded in the constructor - <c>kernelSize: 1, stride: 1,
    /// padding: 0</c> and <c>kernelSize: 3, stride: 1, padding: 1</c> - and batch normalization does
    /// not resize. That is required by DenseNet itself: the caller CONCATENATES this block's output
    /// with its input along the channel axis, which is only possible if the spatial dims survive.
    /// </para>
    /// <para>
    /// Note the output width is the growth rate, NOT the bottleneck width. The <c>4 * growthRate</c>
    /// bottleneck is internal to the 1x1 stage and is consumed by the 3x3 stage that follows it.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_growthRate <= 0) return null;

        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_growthRate));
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

    private readonly BatchNormalizationLayer<T> _bn1;
    private readonly ConvolutionalLayer<T> _conv1x1;
    private readonly BatchNormalizationLayer<T> _bn2;
    private readonly ConvolutionalLayer<T> _conv3x3;
    private readonly IActivationFunction<T> _relu;
    private readonly double _bnMomentum;
    private readonly bool _convolutionBias;
    private readonly double _dropRate;
    private readonly DropoutLayer<T>? _dropout;

    [Scratch]
    private Tensor<T>? _lastInput;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _bn1.ClearGradients(); _conv1x1.ClearGradients(); _bn2.ClearGradients(); _conv3x3.ClearGradients();
    }

    /// <summary>
    /// Lazy ctor — input depth/height/width come from the first
    /// <see cref="Forward"/> call (<see cref="OnFirstForward"/>); only
    /// growthRate/bnMomentum are required at construction. The conv
    /// kernel shapes that depend on input channels (1×1 bottleneck) are
    /// allocated against the resolved <c>_inputChannels</c> in
    /// <see cref="OnFirstForward"/>.
    /// </summary>
    public DenseBlockLayer(int growthRate, double bnMomentum)
        : this(growthRate, bnMomentum, convolutionBias: true)
    {
    }

    /// <summary>
    /// Lazy ctor with the convolutions' bias stated.
    /// </summary>
    /// <param name="growthRate">The number of channels this layer adds.</param>
    /// <param name="bnMomentum">
    /// Batch normalization momentum in PyTorch's convention: the weight of the new batch in the running statistics
    /// (torchvision DenseNet's 0.1). <see cref="BatchNormalizationLayer{T}"/> takes the weight kept from the prior
    /// statistics instead, so its layers receive <c>1 - bnMomentum</c>.
    /// </param>
    /// <param name="convolutionBias">
    /// Whether the convolutions carry a bias. Every DenseNet convolution feeds a BatchNorm (directly, or through the
    /// concatenation or the transition's average pool), whose shift makes a per-channel bias unobservable, so the
    /// reference architecture (torchvision <c>densenet121</c>) has none; <c>true</c> keeps the historical layout.
    /// </param>
    /// <param name="dropRate">The share of the new features dropped while training.</param>
    public DenseBlockLayer(int growthRate, double bnMomentum = 0.1, bool convolutionBias = true, double dropRate = 0)
        : base([-1, -1, -1], [growthRate, -1, -1])
    {
        if (growthRate <= 0) throw new ArgumentOutOfRangeException(nameof(growthRate));

        _inputChannels = -1; // resolved in OnFirstForward
        _growthRate = growthRate;
        _bnMomentum = bnMomentum;
        _convolutionBias = convolutionBias;
        _dropRate = dropRate;
        _relu = new ReLUActivation<T>();

        if (!(bnMomentum >= 0.0 && bnMomentum <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(bnMomentum), bnMomentum, "Batch normalization momentum must be in [0, 1].");

        int bottleneckChannels = 4 * growthRate;
        double runningStatisticsRetention = 1.0 - bnMomentum;

        _bn1 = new BatchNormalizationLayer<T>(momentum: runningStatisticsRetention);
        _conv1x1 = new ConvolutionalLayer<T>(
            outputDepth: bottleneckChannels,
            kernelSize: 1,
            stride: 1,
            padding: 0,
            activationFunction: new IdentityActivation<T>(),
            biasMode: convolutionBias ? BiasMode.Auto : BiasMode.Never);
        _bn2 = new BatchNormalizationLayer<T>(momentum: runningStatisticsRetention);
        _conv3x3 = new ConvolutionalLayer<T>(
            outputDepth: growthRate,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            activationFunction: new IdentityActivation<T>(),
            biasMode: convolutionBias ? BiasMode.Auto : BiasMode.Never);

        RegisterSubLayer(_bn1);
        RegisterSubLayer(_conv1x1);
        RegisterSubLayer(_bn2);
        RegisterSubLayer(_conv3x3);
        if (dropRate != 0)
        {
            _dropout = new DropoutLayer<T>(dropRate);
            RegisterSubLayer(_dropout);
        }
    }

    // Non-readonly: lazy ctor leaves _inputChannels = -1 until
    // OnFirstForward resolves it from the runtime input tensor.
    private int _inputChannels;
    private readonly int _growthRate;

    /// <inheritdoc/>
    /// <remarks>
    /// Resolves H/W from input.Shape and propagates to all sub-layers
    /// via ResolveShapesOnly so ParameterCount reports the real weight
    /// count before any sub-layer's first Forward fires.
    /// </remarks>
    protected override void OnFirstForward(Tensor<T> input)
    {
        var s = input._shape;
        int channels, height, width;
        if (s.Length == 3) { channels = s[0]; height = s[1]; width = s[2]; }
        else if (s.Length == 4) { channels = s[1]; height = s[2]; width = s[3]; }
        else
            throw new ArgumentException(
                $"DenseBlockLayer requires rank-3 [C,H,W] or rank-4 [B,C,H,W] input; got rank {s.Length}.",
                nameof(input));

        _inputChannels = channels;
        int bottleneckChannels = 4 * _growthRate;
        // Use ResolveFromShape (not ResolveShapesOnly) because we may
        // need to apply buffered Deserialize params below — that requires
        // weights already allocated so GetParameters().Length is correct.
        // RNG state cost is the same: weights get allocated either now
        // or on each sub-layer's first Forward; total draws are identical.
        _bn1.ResolveFromShape(new[] { 1, _inputChannels, height, width });
        _conv1x1.ResolveFromShape(new[] { _inputChannels, height, width });
        _bn2.ResolveFromShape(new[] { 1, bottleneckChannels, height, width });
        _conv3x3.ResolveFromShape(new[] { bottleneckChannels, height, width });

        ResolveShapes(
            new[] { _inputChannels, height, width },
            new[] { _growthRate, height, width });

        // Replay parameters that arrived via Deserialize → SetParameters
        // before sub-layer shapes were resolved.
        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            ApplyParameters(pending);
        }

        // Replay BN running-state extras buffered by
        // ILayerSerializationExtras.SetExtraParameters before _bn1/_bn2
        // were sized. Without this the running mean/var stay at zeros and
        // inference for the loaded checkpoint diverges from the original.
        if (_pendingExtraParameters is not null)
        {
            var pendingExtras = _pendingExtraParameters;
            _pendingExtraParameters = null;
            ApplyExtraParametersUnsafe(pendingExtras);
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Lazy gate — OnFirstForward resolves _inputChannels and replays
        // any Deserialize-buffered parameters before sub-layer Forwards
        // run with their (possibly stale-from-init) weights.
        if (!IsShapeResolved) OnFirstForward(input);

        _lastInput = ShouldCacheForBackward ? input : null; // #1668: skip in inference (arena safety)

        // BN/Conv expect [N, C, H, W] format. Add batch dim if 3D [C, H, W].
        var x = input.Shape.Length == 3 ? Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]]) : input;

        // In inference the pre-activation BN1 + ReLU runs as one pass, and BN2 + ReLU folds into the 1x1 convolution
        // before it (the engine's FusedConv2DBatchNorm). Each stage declines on its own, so a fused BN1 is kept when
        // the 1x1 fold declines; training and backward retain the ordinary engine graph without storing intermediates.
        bool tryFuse = !ShouldCacheForBackward;

        // BN1-ReLU-Conv1x1-BN2-ReLU as one pre-activated convolution: on a GPU BN1 and its ReLU run as the convolution
        // loads its input, so the normalized activation is never written. Otherwise the stages below, each fused on its own.
        if (tryFuse && ConvolutionBatchNormFolding<T>.TryPreActivatedForward(_bn1, _conv1x1, _bn2, x,
                FusedActivationType.ReLU, out var preActivatedBottleneck))
            return Finish(_conv3x3.Forward(preActivatedBottleneck));

        // BN1-ReLU (DenseNet paper: pre-activation bottleneck)
        Tensor<T> preActivated;
        if (tryFuse && ConvolutionBatchNormFolding<T>.TryBatchNormActivation(_bn1, x, FusedActivationType.ReLU, out var fusedPre))
        {
            preActivated = fusedPre;
        }
        else
        {
            var bn1Out = _bn1.Forward(x);
            // Scalar activation objects operate eagerly and therefore detach the value from the
            // active GradientTape. Keep the DenseNet pre-activation on the engine graph so gradients
            // reach BN1 and every layer before this block.
            preActivated = Engine.ReLU(bn1Out);
        }

        // Conv1x1-BN2-ReLU, then the 3x3 convolution
        Tensor<T> bottleneck;
        if (tryFuse
            && ConvolutionBatchNormFolding<T>.TryForward(_conv1x1, _bn2, preActivated, FusedActivationType.ReLU, out var folded))
        {
            bottleneck = folded;
        }
        else
        {
            var conv1Out = _conv1x1.Forward(preActivated);
            var bn2Out = _bn2.Forward(conv1Out);
            bottleneck = Engine.ReLU(bn2Out);
        }

        return Finish(_conv3x3.Forward(bottleneck));

        // Remove batch dim if we added it
        Tensor<T> Finish(Tensor<T> convolved)
        {
            var output = _dropout is null ? convolved : _dropout.Forward(convolved);
            return input.Shape.Length == 3 && output.Shape.Length == 4 && output.Shape[0] == 1
                ? Engine.Reshape(output, [output.Shape[1], output.Shape[2], output.Shape[3]])
                : output;
        }
    }

    private Tensor<T> ApplyReluDerivative(Tensor<T> input, Tensor<T> grad)
    {
        // ReLU derivative: pass the gradient where x > 0 (NaN counts as not positive), else 0.
        var passed = Engine.TensorWhere(
            Engine.TensorGreaterThan(Engine.Reshape(input, grad._shape), NumOps.Zero),
            grad,
            new Tensor<T>(grad._shape));
        return new Tensor<T>(grad._shape, passed.ToVector());
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _bn1.UpdateParameters(learningRate);
        _conv1x1.UpdateParameters(learningRate);
        _bn2.UpdateParameters(learningRate);
        _conv3x3.UpdateParameters(learningRate);
    }

    [Scratch]
    private Vector<T>? _pendingParameters;

    private void ApplyParameters(Vector<T> parameters)
    {
        int offset = 0;

        int count = _bn1.GetParameters().Length;
        _bn1.SetParameters(parameters.SubVector(offset, count));
        offset += count;

        count = _conv1x1.GetParameters().Length;
        _conv1x1.SetParameters(parameters.SubVector(offset, count));
        offset += count;

        count = _bn2.GetParameters().Length;
        _bn2.SetParameters(parameters.SubVector(offset, count));
        offset += count;

        count = _conv3x3.GetParameters().Length;
        _conv3x3.SetParameters(parameters.SubVector(offset, count));
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _lastInput = null;

        _bn1.ResetState();
        _conv1x1.ResetState();
        _bn2.ResetState();
        _conv3x3.ResetState();
        _dropout?.ResetState();
    }

    // --- ILayerSerializationExtras: propagate internal BN running stats ---
    // Without this, DenseNet's serialize/deserialize round-trip for trained
    // models loses each block's BN running mean/variance, and the cloned
    // model uses default zero-mean/unit-variance for inference — producing
    // outputs that diverge from the original by orders of magnitude. Mirrors
    // InvertedResidualBlock.cs:463-510 (the precedent for nested BN in a
    // composite block).

    int ILayerSerializationExtras<T>.ExtraParameterCount
    {
        get
        {
            int count = 0;
            if (_bn1 is ILayerSerializationExtras<T> e1) count += e1.ExtraParameterCount;
            if (_bn2 is ILayerSerializationExtras<T> e2) count += e2.ExtraParameterCount;
            return count;
        }
    }

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters()
    {
        var parts = new List<T>();
        if (_bn1 is ILayerSerializationExtras<T> e1)
            parts.AddRange(e1.GetExtraParameters().ToArray());
        if (_bn2 is ILayerSerializationExtras<T> e2)
            parts.AddRange(e2.GetExtraParameters().ToArray());
        return new Vector<T>(parts.ToArray());
    }

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        // Buffer until OnFirstForward resolves shapes when arriving pre-
        // resolution: _bn1 / _bn2 keep 0-length running-mean/var arrays
        // until their own ResolveFromShape runs, so SetExtraParameters
        // would either throw on the SubVector cut or silently fail to
        // populate. The pending-extras buffer mirrors _pendingParameters
        // (#11 fix) for the BN running stats — without this, DenseNet
        // serialize→deserialize loses BN state and inference diverges.
        if (!IsShapeResolved)
        {
            _pendingExtraParameters = extraParameters;
            return;
        }
        ApplyExtraParametersUnsafe(extraParameters);
    }

    /// <summary>
    /// Buffer for ILayerSerializationExtras.SetExtraParameters when
    /// called pre-OnFirstForward. Replayed inside OnFirstForward once
    /// _bn1 / _bn2 have their running-state arrays sized.
    /// </summary>
    [Scratch]
    private Vector<T>? _pendingExtraParameters;

    private void ApplyExtraParametersUnsafe(Vector<T> extraParameters)
    {
        int offset = 0;
        if (_bn1 is ILayerSerializationExtras<T> e1)
        {
            int count = e1.ExtraParameterCount;
            if (offset + count > extraParameters.Length)
                throw new ArgumentException(
                    $"Truncated extra-parameters for _bn1: need {offset + count} but got {extraParameters.Length}.");
            e1.SetExtraParameters(extraParameters.SubVector(offset, count));
            offset += count;
        }
        if (_bn2 is ILayerSerializationExtras<T> e2)
        {
            int count = e2.ExtraParameterCount;
            if (offset + count > extraParameters.Length)
                throw new ArgumentException(
                    $"Truncated extra-parameters for _bn2: need {offset + count} but got {extraParameters.Length}.");
            e2.SetExtraParameters(extraParameters.SubVector(offset, count));
            offset += count;
        }
    }
}
