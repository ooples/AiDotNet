using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A bias-free 2D convolution with weight standardization (Qiao et al. 2019), as Big Transfer's ResNetV2 and the
/// TransUNet hybrid encoder use it (<c>StdConv2d</c>): every output filter is shifted to zero mean and scaled to unit
/// variance over its input channels and kernel positions, <c>w' = (w − mean) / sqrt(var + ε)</c> with the biased
/// variance, before the convolution.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, TestInputShape = "1, 2, 6, 6", TestConstructorArgs = "2, 4, 3, 2, 1")]
[AutoParameters]
internal sealed partial class WeightStandardizedConvolutionLayer<T> : LayerBase<T>, IShapeContract
{
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weight;

    private readonly int _inputChannels, _outputChannels, _kernelSize, _stride, _padding;
    private readonly double _epsilon;
    private static readonly int[] StandardizationAxes = new[] { 1, 2, 3 };

    /// <summary>Creates the convolution.</summary>
    /// <param name="inputChannels">Input channels.</param>
    /// <param name="outputChannels">Output channels (filters).</param>
    /// <param name="kernelSize">The square kernel's side.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="padding">Zero padding on every side.</param>
    /// <param name="epsilon">Added to each filter's variance (1e-5 in BiT and TransUNet).</param>
    public WeightStandardizedConvolutionLayer([LayerState] int inputChannels, [LayerState] int outputChannels,
        [LayerState] int kernelSize, [LayerState] int stride = 1, [LayerState] int padding = 0, [LayerState] double epsilon = 1e-5)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding));
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = padding;
        _epsilon = epsilon;
        _weight = new Tensor<T>(new[] { outputChannels, inputChannels, kernelSize, kernelSize });
        int area = kernelSize * kernelSize;
        InitializeLayerWeights(_weight, inputChannels * area, outputChannels * area);
        RegisterTrainableParameter(_weight, PersistentTensorRole.Weights);
    }

    /// <summary>Input channels.</summary>
    internal int InputChannels => _inputChannels;

    /// <summary>Output channels.</summary>
    internal int OutputChannels => _outputChannels;

    /// <summary>The kernel side.</summary>
    internal int KernelSize => _kernelSize;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Convolutional;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, _kernelSize, _stride, _padding)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, _kernelSize, _stride, _padding)),
    };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [B, {_inputChannels}, H, W], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        // Inference reuses the standardized weights until the weights change. The cache of the layer base builds them outside
        // the prediction's tensor scope: a hand-kept copy built inside it was returned to the pool when the prediction ended,
        // so the next prediction convolved with whatever the pool had put there since, and a trained TransUNet answered
        // differently on every call. The base also notices weights an optimizer or a compiled step writes in place.
        var standardized = CanUseDerivedParameterCache
            ? GetOrBuildDerivedParameter("StandardizedWeight",
                (engine, sources) => AiDotNet.Tensors.Engines.TensorScope.Detach(Standardize(engine, sources[0])), _weight)
            : Standardize(Engine, _weight);
        return Engine.Conv2D(input, standardized, _stride, _padding, dilation: 1);
    }

    // Each output filter of [out, in, k, k] to zero mean and unit variance (Qiao et al. 2019; the reference's StdConv2d).
    private Tensor<T> Standardize(IEngine engine, Tensor<T> weight)
    {
        var shape = weight.Shape.ToArray();
        var centered = engine.TensorSubtract(weight, engine.TensorBroadcastTo(engine.ReduceMean(weight, StandardizationAxes, keepDims: true), shape));
        var variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), StandardizationAxes, keepDims: true);
        var scale = engine.TensorSqrt(engine.TensorAddScalar(variance, NumOps.FromDouble(_epsilon)));
        return engine.TensorDivide(centered, engine.TensorBroadcastTo(scale, shape));
    }

    /// <summary>Copies a PyTorch <c>[out, in, k, k]</c> weight from <paramref name="source"/>.</summary>
    internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        source.CopyTo(name, _weight.Shape.ToArray(), _weight);
        _weight.IncrementVersion();
        Engine.InvalidatePersistentTensor(_weight);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        var gradient = GetParameterGradients();
        if (gradient.Length != _weight.Length) return;
        var step = Engine.TensorMultiplyScalar(new Tensor<T>(_weight.Shape.ToArray(), gradient), learningRate);
        Engine.TensorSubtractInPlace(_weight, step);
        Engine.InvalidatePersistentTensor(_weight);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
