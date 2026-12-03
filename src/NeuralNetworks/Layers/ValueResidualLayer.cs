using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Value residual learning (ResFormer): blends the current layer's attention values with the values of the
/// first layer through two learnable scalars, <c>V'_n = λ_{n,1} · V_1 + λ_{n,2} · V_n</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ResFormer (Zhou et al., "Value Residual Learning For Alleviating Attention Concentration In Transformers",
/// arXiv:2410.17897, ACL 2025, Eq. 5) adds a residual connection on the attention <i>values</i> in addition to
/// the usual hidden-state residual: <c>V_n = λ_{n,1} · V_1 + λ_{n,2} · H_{n-1} W^V_n</c>, where
/// <c>V_1 = H_0 W^V_1</c> is the value projection of the first layer. The blend is applied <b>before</b> the
/// attention product, so the mixed value is multiplied by the current layer's own attention matrix. The
/// Learnable-ResFormer variant makes both λ trainable per-layer scalars initialised to <c>0.5</c>, which is
/// the initialisation used here (so at initialisation the layer computes the paper's Identity-ResFormer
/// blend <c>0.5 · V_1 + 0.5 · V_n</c>). Pass other initial values to reproduce the paper's constant variants
/// (for example <c>λ_{n,1} = 2, λ_{n,2} = 1</c>).
/// </para>
/// <para>
/// The same two-scalar blend is the form of the first-layer ("x0") residual used by several open-source
/// speed-run training recipes (<c>x = λ_x · x + λ_0 · x_0</c>); feeding the hidden state and the initial
/// embedding instead of the two value tensors gives that variant, with the same parameters.
/// </para>
/// <para>
/// <b>Inputs.</b> Call <c>Forward(currentValue, firstLayerValue)</c> (the positional multi-input
/// convention), both shaped <c>[..., featureSize]</c>. For use inside a plain sequential stack the layer also
/// accepts one tensor whose last axis holds the two streams side by side, <c>[..., 2 · featureSize]</c> with
/// the current value first and the first-layer value second (the same packing convention as
/// <see cref="GatedFusionLayer{T}"/>). The output is always <c>[..., featureSize]</c>.
/// </para>
/// <para><b>For Beginners:</b> Deep transformers tend to lose the information carried by the first layer's
/// values as depth grows. This layer lets every later layer mix a learnable amount of that first-layer
/// information back in, which the paper shows reduces attention concentration and trains to the same loss
/// with fewer parameters and less data.</para>
/// <example>
/// <code>
/// var blend = new ValueResidualLayer&lt;float&gt;(featureSize: 64);
/// var current = Tensor&lt;float&gt;.CreateRandom(2, 8, 64);
/// var first = Tensor&lt;float&gt;.CreateRandom(2, 8, 64);
/// var mixed = blend.Forward(current, first); // [2, 8, 64]
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = true, HasTrainingMode = false, ChangesShape = true,
    TestInputShape = "1, 3, 8", TestConstructorArgs = "4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "Single-tensor form: the current and first-layer values side by side on the last axis (2 * featureSize).")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class ValueResidualLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _featureSize;
    private readonly double _initialFirstValueWeight;
    private readonly double _initialCurrentValueWeight;

    /// <summary>λ_{n,1}: the weight on the first layer's value V_1.</summary>
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters, Order = 0)]
    private Tensor<T> _firstValueWeight;

    /// <summary>λ_{n,2}: the weight on the current layer's value V_n.</summary>
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters, Order = 1)]
    private Tensor<T> _currentValueWeight;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override bool RequiresMultipleInputs => true;

    /// <summary>The current values of (λ_{n,1}, λ_{n,2}), for tests and diagnostics.</summary>
    internal (double FirstValueWeight, double CurrentValueWeight) BlendWeights =>
        (NumOps.ToDouble(_firstValueWeight[0]), NumOps.ToDouble(_currentValueWeight[0]));

    /// <summary>
    /// Creates a value residual blend.
    /// </summary>
    /// <param name="featureSize">Width of each value stream (the attention value width, heads × head dim).</param>
    /// <param name="initialFirstValueWeight">Initial λ_{n,1} on the first layer's value. Paper default 0.5.</param>
    /// <param name="initialCurrentValueWeight">Initial λ_{n,2} on the current layer's value. Paper default 0.5.</param>
    public ValueResidualLayer(
        [LayerState] int featureSize,
        [LayerState] double initialFirstValueWeight = 0.5,
        [LayerState] double initialCurrentValueWeight = 0.5)
        : base(new[] { -1, 2 * featureSize }, new[] { -1, featureSize })
    {
        if (featureSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(featureSize), featureSize, "featureSize must be positive.");
        if (double.IsNaN(initialFirstValueWeight) || double.IsInfinity(initialFirstValueWeight))
            throw new ArgumentOutOfRangeException(nameof(initialFirstValueWeight), "The initial weight must be finite.");
        if (double.IsNaN(initialCurrentValueWeight) || double.IsInfinity(initialCurrentValueWeight))
            throw new ArgumentOutOfRangeException(nameof(initialCurrentValueWeight), "The initial weight must be finite.");

        _featureSize = featureSize;
        _initialFirstValueWeight = initialFirstValueWeight;
        _initialCurrentValueWeight = initialCurrentValueWeight;

        _firstValueWeight = new Tensor<T>(new[] { 1 });
        _firstValueWeight[0] = NumOps.FromDouble(initialFirstValueWeight);
        _currentValueWeight = new Tensor<T>(new[] { 1 });
        _currentValueWeight[0] = NumOps.FromDouble(initialCurrentValueWeight);
        RegisterTrainableParameter(_firstValueWeight, PersistentTensorRole.ScaleParameters);
        RegisterTrainableParameter(_currentValueWeight, PersistentTensorRole.ScaleParameters);
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_featureSize));
        return inputRank switch
        {
            2 => new[]
            {
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                features,
            },
            3 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                features,
            },
            _ => null,
        };
    }

    /// <summary>
    /// Single-tensor form: the last axis carries <c>[current ‖ first]</c>, <c>2 · featureSize</c> wide.
    /// </summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int last = input.Shape.Length - 1;
        if (last < 0 || input.Shape[last] != 2 * _featureSize)
            throw new ArgumentException(
                $"ValueResidualLayer's single-tensor form expects the current and first-layer values side by side, " +
                $"{2 * _featureSize} channels on the last axis, but got [{string.Join(",", input.Shape.ToArray())}]. " +
                "Call Forward(currentValue, firstLayerValue) to pass them separately.",
                nameof(input));

        var current = Engine.TensorNarrow(input, dim: last, start: 0, length: _featureSize);
        var first = Engine.TensorNarrow(input, dim: last, start: _featureSize, length: _featureSize);
        return Blend(current, first);
    }

    /// <summary>
    /// Positional form: <c>inputs[0]</c> is the current value V_n, <c>inputs[1]</c> the first layer's value V_1.
    /// </summary>
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length == 0)
            throw new ArgumentException("At least one input tensor is required.", nameof(inputs));
        if (inputs.Length == 1)
            return Forward(inputs[0]);
        if (inputs.Length != 2)
            throw new ArgumentException(
                $"ValueResidualLayer takes the current value and the first layer's value; got {inputs.Length} inputs.",
                nameof(inputs));

        var current = inputs[0];
        var first = inputs[1];
        if (current is null || first is null)
            throw new ArgumentException("Neither input may be null.", nameof(inputs));
        if (!current.Shape.ToArray().SequenceEqual(first.Shape.ToArray()))
            throw new ArgumentException(
                $"The current value [{string.Join(",", current.Shape.ToArray())}] and the first-layer value " +
                $"[{string.Join(",", first.Shape.ToArray())}] must have the same shape.",
                nameof(inputs));
        if (current.Shape[current.Shape.Length - 1] != _featureSize)
            throw new ArgumentException(
                $"Expected a last axis of {_featureSize}, got {current.Shape[current.Shape.Length - 1]}.",
                nameof(inputs));

        return Blend(current, first);
    }

    // λ_{n,1}·V_1 + λ_{n,2}·V_n. Tensor (not scalar) multiplies so both λ stay on the gradient tape.
    private Tensor<T> Blend(Tensor<T> current, Tensor<T> first) =>
        Engine.TensorAdd(
            Engine.TensorMultiply(first, _firstValueWeight),
            Engine.TensorMultiply(current, _currentValueWeight));

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata["FeatureSize"] = _featureSize.ToString(ci);
        metadata["InitialFirstValueWeight"] = _initialFirstValueWeight.ToString("R", ci);
        metadata["InitialCurrentValueWeight"] = _initialCurrentValueWeight.ToString("R", ci);
        return metadata;
    }
}
