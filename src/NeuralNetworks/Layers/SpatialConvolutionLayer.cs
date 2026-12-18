using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A 2D or 3D convolution, or transposed convolution, with an optional bias and PyTorch's weight layout: the layer
/// <c>nn.Conv2d</c>, <c>nn.Conv3d</c>, <c>nn.ConvTranspose2d</c> or <c>nn.ConvTranspose3d</c> builds, for networks (such
/// as MONAI's UNETR blocks) that switch between images and volumes with one setting.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The weight is <c>[out, in, k, k(, k)]</c> for a convolution and <c>[in, out, k, k(, k)]</c> for a transposed one,
/// as PyTorch stores them; the input is <c>[B, C, H, W]</c> or <c>[B, C, D, H, W]</c>.
/// </remarks>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, TestInputShape = "1, 2, 6, 6", TestConstructorArgs = "2, 2, 4, 3, 2, 1")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SpatialConvolutionLayer<T> : LayerBase<T>, IShapeContract
{
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weight;

    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(HasBias))]
    private Tensor<T> _bias;

    private readonly int _spatialDimensions, _inputChannels, _outputChannels, _kernelSize, _stride, _padding;
    private readonly bool _hasBias, _transposed;

    /// <summary>Creates the convolution.</summary>
    /// <param name="spatialDimensions">2 for images, 3 for volumes.</param>
    /// <param name="inputChannels">Input channels.</param>
    /// <param name="outputChannels">Output channels.</param>
    /// <param name="kernelSize">The cubic (or square) kernel's side.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="padding">Zero padding on every side (for a transposed convolution, removed from every side).</param>
    /// <param name="bias">Whether the layer adds a learned bias per output channel.</param>
    /// <param name="transposed">Whether this is a transposed convolution.</param>
    public SpatialConvolutionLayer([LayerState] int spatialDimensions, [LayerState] int inputChannels, [LayerState] int outputChannels,
        [LayerState] int kernelSize, [LayerState] int stride = 1, [LayerState] int padding = 0, [LayerState] bool bias = true,
        [LayerState] bool transposed = false)
        : base(new[] { inputChannels }.Concat(Enumerable.Repeat(-1, spatialDimensions)).ToArray(),
            new[] { outputChannels }.Concat(Enumerable.Repeat(-1, spatialDimensions)).ToArray())
    {
        if (spatialDimensions != 2 && spatialDimensions != 3) throw new ArgumentOutOfRangeException(nameof(spatialDimensions));
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding));
        _spatialDimensions = spatialDimensions;
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = padding;
        _hasBias = bias;
        _transposed = transposed;
        var kernel = Enumerable.Repeat(kernelSize, spatialDimensions);
        _weight = new Tensor<T>((transposed ? new[] { inputChannels, outputChannels } : new[] { outputChannels, inputChannels })
            .Concat(kernel).ToArray());
        int volume = (int)Math.Pow(kernelSize, spatialDimensions);
        // PyTorch's default (kaiming_uniform_ with a = sqrt(5) for the weight, then the bias): uniform with bound
        // 1 / sqrt(fan_in) for both, fan_in from the weight's second axis (in · k^d, or out · k^d when transposed).
        int fanIn = _weight.Shape[1] * volume;
        double bound = 1.0 / Math.Sqrt(fanIn);
        var random = Random;
        _bias = new Tensor<T>(new[] { bias ? outputChannels : 0 });
        FillUniform(_weight, bound, random);
        FillUniform(_bias, bound, random);
        RegisterTrainableParameter(_weight, PersistentTensorRole.Weights);
        if (bias) RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    // Uniform draws in [-bound, bound) on the host, written in one copy.
    private static void FillUniform(Tensor<T> tensor, double bound, Random random)
    {
        if (tensor.Length == 0) return;
        var values = new double[tensor.Length];
        for (int i = 0; i < values.Length; i++) values[i] = (2 * random.NextDouble() - 1) * bound;
        new Tensor<double>(values, tensor.Shape.ToArray()).Cast<T>().Data.Span.CopyTo(tensor.AsWritableSpan());
        tensor.IncrementVersion();
    }

    /// <summary>Whether the layer has a bias.</summary>
    internal bool HasBias => _hasBias;

    /// <summary>Input channels.</summary>
    internal int InputChannels => _inputChannels;

    /// <summary>Output channels.</summary>
    internal int OutputChannels => _outputChannels;

    /// <summary>The weight in PyTorch's layout.</summary>
    internal Tensor<T> Weight => _weight;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Convolutional;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != _spatialDimensions + 2) return null;
        var spatial = _spatialDimensions == 3
            ? new[] { TensorAxis.Depth, TensorAxis.Height, TensorAxis.Width }
            : new[] { TensorAxis.Height, TensorAxis.Width };
        var axes = new List<OutputAxisContract>
        {
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
        };
        // A convolution slides its window; the transposed one (no output padding) gives (n - 1) · stride - 2 · padding + kernel.
        foreach (var axis in spatial)
            axes.Add(new OutputAxisContract(axis, _transposed
                ? AxisRelation.Affine(axis, _stride, 1, _kernelSize - _stride - 2 * _padding)
                : AxisRelation.Window(axis, _kernelSize, _stride, _padding)));
        return axes;
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != _spatialDimensions + 2 || input.Shape[1] != _inputChannels)
            throw new ArgumentException(
                $"Expected [B, {_inputChannels}, {string.Join(", ", Enumerable.Repeat("·", _spatialDimensions))}], got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        var stride = Enumerable.Repeat(_stride, _spatialDimensions).ToArray();
        var padding = Enumerable.Repeat(_padding, _spatialDimensions).ToArray();
        var ones = Enumerable.Repeat(1, _spatialDimensions).ToArray();
        var zeros = new int[_spatialDimensions];
        var output = (_spatialDimensions, _transposed) switch
        {
            (2, false) => Engine.Conv2D(input, _weight, stride, padding, ones),
            (3, false) => Engine.Conv3D(input, _weight, stride, padding, ones),
            (2, true) => Engine.ConvTranspose2D(input, _weight, stride, padding, zeros),
            _ => Engine.ConvTranspose3D(input, _weight, stride, padding, zeros),
        };
        if (!_hasBias) return output;
        var biasShape = Enumerable.Repeat(1, _spatialDimensions + 2).ToArray();
        biasShape[1] = _outputChannels;
        return Engine.TensorAdd(output, Engine.TensorBroadcastTo(Engine.Reshape(_bias, biasShape), output.Shape.ToArray()));
    }

    /// <summary>Copies a PyTorch weight (and, when the layer has one, the bias) from <paramref name="source"/>.</summary>
    /// <param name="source">The tensors.</param>
    /// <param name="weightName">The weight's name.</param>
    /// <param name="biasName">The bias's name; required when the layer has a bias.</param>
    /// <param name="storedShape">The weight's stored shape when it is not the layer's (a 1x1 <c>nn.Conv1d</c> kernel
    /// <c>[out, in, 1]</c> applied as a 1x1 image convolution); the element order must be the same.</param>
    internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string weightName, string? biasName, int[]? storedShape = null)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (storedShape is not null && storedShape.Aggregate(1, (a, b) => a * b) != _weight.Length)
            throw new ArgumentException($"A stored shape [{string.Join(", ", storedShape)}] does not hold the {_weight.Length} weights.", nameof(storedShape));
        source.CopyTo(weightName, storedShape ?? _weight.Shape.ToArray(), _weight);
        _weight.IncrementVersion();
        Engine.InvalidatePersistentTensor(_weight);
        if (!_hasBias) return;
        if (biasName is null) throw new ArgumentNullException(nameof(biasName), "The layer has a bias to load.");
        source.CopyTo(biasName, new[] { _outputChannels }, _bias);
        _bias.IncrementVersion();
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        var gradient = GetParameterGradients();
        int weights = _weight.Length, biases = _hasBias ? _bias.Length : 0;
        if (gradient.Length != weights + biases) return;
        var flat = gradient.ToArray();
        Step(_weight, flat, 0, learningRate);
        if (_hasBias) Step(_bias, flat, weights, learningRate);
    }

    private void Step(Tensor<T> parameter, T[] gradient, int offset, T learningRate)
    {
        var slice = new T[parameter.Length];
        Array.Copy(gradient, offset, slice, 0, slice.Length);
        var step = Engine.TensorMultiplyScalar(new Tensor<T>(slice, parameter.Shape.ToArray()), learningRate);
        Engine.TensorSubtractInPlace(parameter, step);
        Engine.InvalidatePersistentTensor(parameter);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
