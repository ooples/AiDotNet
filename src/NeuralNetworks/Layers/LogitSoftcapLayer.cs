using System;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Applies logit soft-capping — <c>y = cap · tanh(x / cap)</c> — elementwise, bounding values to
/// <c>(-cap, cap)</c>. Used by Gemma-2 on the final logits (and, in the reference, on attention scores).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// The layer has no parameters; it is a fixed nonlinearity placed after the LM head so imported Gemma-2
/// models reproduce the reference's bounded output distribution.
/// </remarks>
[LayerCategory(LayerCategory.Structural)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = false, HasTrainingMode = false, TestInputShape = "1, 4, 8", TestConstructorArgs = "30.0")]
// Squashes values through a bounded function; shape is never touched, at any rank.
[ElementWiseShape(Note = "Bounds logits via tanh scaling. Shape untouched at any rank.")]
[AutoParameters]
public partial class LogitSoftcapLayer<T> : LayerBase<T>, IShapeContract
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly double _cap;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <summary>The soft-cap magnitude; outputs lie in (-cap, cap).</summary>
    public double Cap => _cap;

    /// <summary>Creates a logit soft-cap layer.</summary>
    /// <param name="cap">The soft-cap magnitude (Gemma-2 final logits: 30; attention scores: 50).</param>
    public LogitSoftcapLayer(double cap)
        : base(new[] { -1 }, new[] { -1 })
    {
        if (!(cap > 0.0)) throw new ArgumentOutOfRangeException(nameof(cap), "cap must be positive.");
        _cap = cap;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <c>cap · tanh(x / cap)</c> (Gemma Team 2024, "Gemma 2", section 2.3; Hugging Face <c>modeling_gemma2.py</c>), with the
    /// gradient <c>1 - tanh²(x / cap)</c>. A cast records nothing on the tape, so the layer must not compute through one.
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (typeof(T) == typeof(double) || (typeof(T) == typeof(float) && _cap is >= 1e-6 and <= 1e6))
        {
            var cap = NumOps.FromDouble(_cap);
            return Engine.TensorMultiplyScalar(Engine.Tanh(Engine.TensorDivideScalar(input, cap)), cap);
        }

        // The cap, or x / cap, can lie outside T's range. Value and slope are computed in double, and
        // slope * x + (value - slope * x) has both: only the first x is on the tape.
        var wide = input.Cast<double>();
        var squashed = Engine.Tanh(Engine.TensorDivideScalar(wide, _cap));
        var slope = Engine.TensorAddScalar(Engine.TensorNegate(Engine.TensorMultiply(squashed, squashed)), 1.0);
        var rest = Engine.TensorSubtract(Engine.TensorMultiplyScalar(squashed, _cap), Engine.TensorMultiply(slope, wide));
        return Engine.TensorAdd(Engine.TensorMultiply(input, slope.Cast<T>()), rest.Cast<T>());
    }

    /// <inheritdoc/>
    public override void ClearGradients() { }

    /// <inheritdoc/>
    public override void ResetState() { }
}
