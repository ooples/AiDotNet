using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Trainable linear projection <c>y = xW</c> with no bias term.</summary>
/// <typeparam name="T">The numeric type used for inputs, weights, and outputs.</typeparam>
/// <remarks><para><b>For Beginners:</b> This layer changes the feature width using only a weight
/// matrix. Omitting the bias is useful when the surrounding architecture already supplies an
/// offset or when the paper explicitly requires a pure projection.</para></remarks>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4", TestConstructorArgs = "4, 8")]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public sealed partial class BiasFreeLinearLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_outputSize <= 0 || inputRank < 1) return null;
        var features = new OutputAxisContract(
            TensorAxis.Features, AxisRelation.Fixed(_outputSize));
        OutputAxisContract Pass(TensorAxis axis) =>
            new(axis, AxisRelation.Same(axis));
        return inputRank switch
        {
            1 => [features],
            2 => [Pass(TensorAxis.Batch), features],
            3 => [Pass(TensorAxis.Batch), Pass(TensorAxis.Time), features],
            4 =>
            [
                Pass(TensorAxis.Batch), Pass(TensorAxis.Channels),
                Pass(TensorAxis.Height), features
            ],
            _ => null
        };
    }

    private readonly int _inputSize;
    private int _outputSize;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_inputSize, _outputSize")]
    private Tensor<T> _weights;

    // True until a layer built with deferAllocation has its real weights: they are allocated and drawn at first use, so a
    // language model of several billion weights can be described and counted without the memory to hold them.
    private volatile bool _deferred;

    public int InputSize => _inputSize;
    public int OutputSize => _outputSize;
    /// <inheritdoc />
    public override bool SupportsTraining => true;
    public BiasFreeLinearLayer(int inputSize, int outputSize)
        : base([inputSize], [outputSize])
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));
        _inputSize = inputSize;
        _outputSize = outputSize;
        _weights = new Tensor<T>([inputSize, outputSize]);
        InitializeLayerWeights(_weights, inputSize, outputSize);
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
    }

    /// <summary>Creates the projection; with <paramref name="deferAllocation"/> its weights appear at first use.</summary>
    internal BiasFreeLinearLayer(int inputSize, int outputSize, bool deferAllocation, IInitializationStrategy<T>? initialization = null)
        : base([inputSize], [outputSize])
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));
        _inputSize = inputSize;
        _outputSize = outputSize;
        InitializationStrategy = initialization;
        _deferred = deferAllocation;
        _weights = new Tensor<T>(deferAllocation ? [0, 0] : [inputSize, outputSize]);
        if (deferAllocation) return;
        InitializeLayerWeights(_weights, inputSize, outputSize);
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
    }

    /// <inheritdoc />
    public override bool IsInitialized => !_deferred;

    /// <inheritdoc />
    protected override void EnsureInitialized()
    {
        EnsureWeights();
        base.EnsureInitialized();
    }

    private void EnsureWeights()
    {
        if (!_deferred) return;
        lock (InitializationLock)
        {
            if (!_deferred) return;
            // A restore or a weight-sharing copy may have installed the real tensor already; it must not be drawn over.
            if (!WeightsAlreadyAllocated(_weights, _inputSize, _outputSize))
            {
                var weights = AllocateLazyWeight([_inputSize, _outputSize]);
                InitializeLayerWeights(weights, _inputSize, _outputSize);
                _weights = weights;
            }
            RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
            _deferred = false;
        }
    }

    /// <summary>The weight matrix <c>[input, output]</c>.</summary>
    internal Tensor<T> Weights
    {
        get
        {
            EnsureWeights();
            return _weights;
        }
    }

    /// <summary>
    /// Replaces the weights with <paramref name="weights"/> of shape <c>[inputs, outputs']</c>, a narrower output width
    /// (structured pruning keeping some of a learned table's columns).
    /// </summary>
    internal void ReplaceOutputs(Tensor<T> weights)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (weights.Rank != 2 || weights.Shape[0] != _inputSize || weights.Shape[1] <= 0)
            throw new ArgumentException($"Expected [{_inputSize}, outputs] weights, got [{string.Join(",", weights.Shape.ToArray())}].", nameof(weights));
        EnsureWeights();
        int before = _outputSize;
        ReplaceTrainableParameter(_weights, weights, PersistentTensorRole.Weights);
        _weights = weights;
        _outputSize = weights.Shape[1];
        ResizeChannelShapes(before, _outputSize, channelsFirst: false, input: false, output: true);
    }

    /// <summary>Overwrites the row-major <c>[input, output]</c> weights in place, one draw of <paramref name="sample"/> each.</summary>
    [AiDotNet.Attributes.ScalarKernel("One draw of an arbitrary sampler per weight, at initialization.")]
    internal void Reinitialize(Func<double> sample)
    {
        var weights = Weights.AsWritableSpan();
        for (int i = 0; i < weights.Length; i++) weights[i] = NumOps.FromDouble(sample());
        Engine.InvalidatePersistentTensor(_weights);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank < 1 || input.Shape[^1] != _inputSize)
            throw new ArgumentException(
                $"Expected last dimension {_inputSize}, got [{string.Join(",", input.Shape)}].",
                nameof(input));
        EnsureWeights();

        // TensorMatMul requires rank >= 2, while this layer's public shape contract
        // intentionally accepts a bare feature vector. Flatten every leading axis for
        // the projection, then restore those axes with the new feature width. Engine
        // reshapes are tape-aware, so this path preserves gradients for both the input
        // and the bias-free weights.
        int rowCount = input.Length / _inputSize;
        Tensor<T> matrixInput = input.Rank == 2
            ? input
            : Engine.Reshape(input, [rowCount, _inputSize]);
        Tensor<T> matrixOutput = Engine.TensorMatMul(matrixInput, _weights);

        if (input.Rank == 2)
            return matrixOutput;

        int[] outputShape = input.Shape.ToArray();
        outputShape[^1] = _outputSize;
        return Engine.Reshape(matrixOutput, outputShape);
    }

    /// <inheritdoc />
    [AiDotNet.Attributes.ScalarKernel("In-place SGD weight update avoids allocating temporary full-size tensors.")]
    public override void UpdateParameters(T learningRate)
    {
        EnsureWeights();
        var gradients = GetParameterGradients();
        if (gradients.Length != _weights.Length) return;
        // w -= lr * g, written in place without allocating temporary full-size tensors.
        var w = _weights.AsWritableSpan();
        var g = gradients.AsSpan();
        for (int i = 0; i < w.Length; i++)
            w[i] = NumOps.Subtract(w[i], NumOps.Multiply(learningRate, g[i]));
        Engine.InvalidatePersistentTensor(_weights);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["InputSize"] = _inputSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["OutputSize"] = _outputSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
