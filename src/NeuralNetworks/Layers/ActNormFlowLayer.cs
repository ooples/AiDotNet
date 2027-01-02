using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Activation normalization (Kingma &amp; Dhariwal 2018): a per-channel affine map <c>z = b + e^s ⊙ x</c> whose scale
/// and bias are initialized from the first batch so that its output has zero mean and unit variance per channel.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Glow-TTS's decoder starts every flow block with one (Kim et al. 2020, §3.3, Fig. 8; reference
/// implementation <c>modules.ActNorm</c> with data-dependent initialization). The log-determinant is
/// <c>T · Σ s</c> per sequence. Whether the data-dependent initialization has run is part of the layer's persisted
/// state, so a restored model does not re-initialize its trained values.</para>
/// <para><b>For Beginners:</b> Rescales each channel to a standard range, learning the scale after setting it once from
/// real data.</para>
/// </remarks>
[LayerCategory(LayerCategory.Normalization)]
[LayerTask(LayerTask.ActivationNormalization)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, TestInputShape = "1, 4, 6", TestConstructorArgs = "4, true")]
[ElementWiseShape(Note = "Per-channel affine map; the shape is carried through.")]
[AutoParameters]
public partial class ActNormFlowLayer<T> : LayerBase<T>, IInvertibleFlowStep<T>
{
    private readonly int _channels;
    private bool _initialized;

    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _logScale;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _bias;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Creates the layer.</summary>
    /// <param name="channels">Channels of the sequence.</param>
    /// <param name="initialized">False to initialize from the first training batch (data-dependent initialization).</param>
    public ActNormFlowLayer([LayerState] int channels, [LayerState] bool initialized = false)
        : base(new[] { channels }, new[] { channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        _channels = channels;
        _initialized = initialized;
        _logScale = new Tensor<T>(new[] { channels });
        _bias = new Tensor<T>(new[] { channels });
        RegisterTrainableParameter(_logScale, PersistentTensorRole.NormalizationParams);
        RegisterTrainableParameter(_bias, PersistentTensorRole.NormalizationParams);
    }

    /// <summary>Whether the data-dependent initialization has run.</summary>
    public bool IsDataInitialized => _initialized;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Transform(input, false).Output;

    /// <inheritdoc />
    public (Tensor<T> Output, Tensor<T>? LogDeterminant) Transform(Tensor<T> input, bool reverse)
    {
        if (input.Rank != 3 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, time], got [{string.Join(", ", input.Shape)}].", nameof(input));
        int batch = input.Shape[0], time = input.Shape[2];
        if (!reverse && !_initialized && IsTrainingMode)
            InitializeFromData(input);

        var scale = Engine.TensorTile(Engine.Reshape(Engine.TensorExp(_logScale), new[] { 1, _channels, 1 }), new[] { batch, 1, time });
        var bias = Engine.TensorTile(Engine.Reshape(_bias, new[] { 1, _channels, 1 }), new[] { batch, 1, time });
        if (reverse)
            return (Engine.TensorDivide(Engine.TensorSubtract(input, bias), scale), null);
        var output = Engine.TensorAdd(bias, Engine.TensorMultiply(scale, input));
        var logDet = Engine.TensorMultiplyScalar(Engine.ReduceSum(_logScale, new[] { 0 }, keepDims: false),
            NumOps.FromDouble((double)batch * time));
        return (output, logDet);
    }

    // Data-dependent initialization: per-channel mean m and variance v over batch and time; s = -0.5 log(max(v, 1e-6)),
    // b = -m e^{s}, so the first batch comes out with zero mean and unit variance.
    private void InitializeFromData(Tensor<T> x)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGradDouble = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        int batch = x.Shape[0], time = x.Shape[2];
        var xContig = x.IsContiguous ? x : x.Contiguous();
        var xDouble = new Tensor<double>(ConversionsHelper.ToDoubles<T>(xContig.AsSpan()), x.Shape.ToArray());
        var meanTensor = Engine.ReduceMean(xDouble, new[] { 0, 2 }, keepDims: false);
        var meanTiled = Engine.TensorTile(Engine.Reshape(meanTensor, new[] { 1, _channels, 1 }), new[] { batch, 1, time });
        var diff = Engine.TensorSubtract(xDouble, meanTiled);
        var varTensor = Engine.ReduceMean(Engine.TensorMultiply(diff, diff), new[] { 0, 2 }, keepDims: false);
        var epsTensor = Tensor<double>.CreateDefault(new[] { _channels }, 1e-6);
        var safeVar = Engine.TensorMax(varTensor, epsTensor);
        var logScale = Engine.TensorMultiplyScalar(Engine.TensorLog(safeVar), -0.5);
        var scale = Engine.TensorExp(logScale);
        var bias = Engine.TensorNegate(Engine.TensorMultiply(meanTensor, scale));
        ConversionsHelper.FromDoubles<T>(logScale.Contiguous().AsSpan(), _logScale.AsWritableSpan());
        ConversionsHelper.FromDoubles<T>(bias.Contiguous().AsSpan(), _bias.AsWritableSpan());
        _logScale.MarkModified();
        _bias.MarkModified();
        Engine.InvalidatePersistentTensor(_logScale);
        Engine.InvalidatePersistentTensor(_bias);
        _initialized = true;
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var gradients = GetParameterGradients();
        if (gradients.Length != 2 * _channels) return;
        var gradTensor = new Tensor<T>(new[] { 2 * _channels }, gradients);
        var logScaleGrad = Engine.TensorSlice(gradTensor, new[] { 0 }, new[] { _channels });
        var biasGrad = Engine.TensorSlice(gradTensor, new[] { _channels }, new[] { _channels });
        var newLogScale = Engine.TensorSubtract(_logScale, Engine.TensorMultiplyScalar(logScaleGrad, learningRate));
        var newBias = Engine.TensorSubtract(_bias, Engine.TensorMultiplyScalar(biasGrad, learningRate));
        newLogScale.AsSpan().CopyTo(_logScale.AsWritableSpan());
        newBias.AsSpan().CopyTo(_bias.AsWritableSpan());
        _logScale.MarkModified();
        _bias.MarkModified();
        Engine.InvalidatePersistentTensor(_logScale);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <summary>Persists the constructor arguments, including whether the data-dependent initialization ran.</summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Initialized"] = _initialized.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
