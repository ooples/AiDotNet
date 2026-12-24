using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Training;

/// <summary>
/// A clip that treats every gradient tensor on its own, unlike the global norm: scaled to a largest norm
/// (<see cref="Models.Options.GradientClippingMethod.ByNormPerTensor"/>) or bounded per element
/// (<see cref="Models.Options.GradientClippingMethod.ByValue"/>). The default value clips nothing.
/// </summary>
/// <remarks>
/// NaN and infinite elements are never replaced by a bound, so the check for non-finite gradients still sees them and
/// skips the step. A gradient within the limit is not changed, not even by rounding.
/// </remarks>
internal readonly struct PerGradientClip : IEquatable<PerGradientClip>
{
    private PerGradientClip(double limit, bool byNorm)
    {
        bool usable = limit > 0.0 && !double.IsNaN(limit) && !double.IsInfinity(limit);
        Limit = usable ? limit : 0.0;
        IsNormPerTensor = usable && byNorm;
    }

    /// <summary>The largest norm or the largest magnitude; 0 when nothing is clipped.</summary>
    public double Limit { get; }

    /// <summary>Whether <see cref="Limit"/> bounds each tensor's norm rather than each element.</summary>
    public bool IsNormPerTensor { get; }

    /// <summary>Whether this clips at all.</summary>
    public bool IsActive => Limit > 0.0;

    /// <summary>The number of this clip in AiDotNet.Tensors' <c>GradientClipKind</c>.</summary>
    public int PlanKind => !IsActive ? 0 : IsNormPerTensor ? 1 : 2;

    public static PerGradientClip NormPerTensor(double limit) => new(limit, byNorm: true);

    public static PerGradientClip Value(double limit) => new(limit, byNorm: false);

    /// <summary>A plain number is a bound per element.</summary>
    public static implicit operator PerGradientClip(double limit) => Value(limit);

    public bool Equals(PerGradientClip other) => Limit.Equals(other.Limit) && IsNormPerTensor == other.IsNormPerTensor;

    public override bool Equals(object? obj) => obj is PerGradientClip other && Equals(other);

    public override int GetHashCode() => unchecked((Limit.GetHashCode() * 397) ^ (IsNormPerTensor ? 1 : 0));

    /// <summary>Clips <paramref name="gradient"/> in place, where its values are.</summary>
    public void Apply<T>(Tensor<T> gradient)
    {
        if (!IsActive || gradient is null || gradient.Length == 0) return;
        if (IsNormPerTensor) ClipNorm(gradient, Limit);
        else ClipElements(gradient, Limit);
    }

    private static void ClipElements<T>(Tensor<T> gradient, double limit)
    {
        if (GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.TryClampHostSimd(gradient, -limit, limit)) return;
        var ops = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        // x - x is 0, or NaN for a NaN or infinite element, which the clamp alone would hide.
        var nonFinite = engine.TensorSubtract(gradient, gradient);
        var clamped = engine.TensorClamp(gradient, ops.FromDouble(-limit), ops.FromDouble(limit));
        engine.TensorCopy(engine.TensorAdd(clamped, nonFinite), gradient);
    }

    // limit / max(norm, limit), TensorFlow's clip_by_norm: exactly 1 within the limit, and no division by a zero norm.
    private static void ClipNorm<T>(Tensor<T> gradient, double limit)
    {
        if (GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.TrySumOfSquaresHostSimd(gradient, out double sum)
            && !double.IsInfinity(sum))
        {
            double norm = Math.Sqrt(sum);
            if (norm > limit)
                GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.TryScaleHostSimd(gradient, limit / norm);
            return;
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        T bound = ops.FromDouble(limit);
        // Measured in units of the largest element (at least the limit), so the squares of large values stay finite.
        int[] shape = gradient.Shape.ToArray();
        var allAxes = new int[shape.Length];
        for (int axis = 0; axis < allAxes.Length; axis++) allAxes[axis] = axis;
        var unit = engine.TensorMax(engine.ReduceMax(engine.TensorAbs(gradient), allAxes, keepDims: true), bound);
        var ones = new Tensor<T>(unit.Shape.ToArray());
        engine.TensorFill(ones, ops.One);
        var scaled = engine.TensorMultiply(gradient, engine.TensorBroadcastTo(engine.TensorDivide(ones, unit), shape));
        var norms = engine.TensorMultiply(
            engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(scaled, scaled), allAxes, keepDims: true)), unit);
        var limits = new Tensor<T>(norms.Shape.ToArray());
        engine.TensorFill(limits, bound);
        var factor = engine.TensorDivide(limits, engine.TensorMax(norms, bound));
        engine.TensorCopy(engine.TensorMultiply(gradient, engine.TensorBroadcastTo(factor, shape)), gradient);
    }
}
