using AiDotNet.Models.Options;
using AiDotNet.Enums;

namespace AiDotNet.NeuralNetworks;

internal sealed class FirstLayerWeightsL2Regularization<T>
    : AiDotNet.Regularization.RegularizationBase<T, Tensor<T>, Tensor<T>>
{
    private readonly Func<(int Start, int Count)> _resolveRange;
    private readonly Func<Tensor<T>?> _resolveWeights;
    private readonly Func<long> _flatParameterCount;
    private bool _rangeResolved;
    private int _start;
    private int _weightCount;

    public FirstLayerWeightsL2Regularization(
        double strength,
        Func<(int Start, int Count)> resolveRange,
        Func<Tensor<T>?> resolveWeights,
        Func<long> flatParameterCount)
        : base(new RegularizationOptions
        {
            Type = RegularizationType.L2,
            Strength = strength
        })
    {
        _resolveRange = resolveRange ?? throw new ArgumentNullException(nameof(resolveRange));
        _resolveWeights = resolveWeights ?? throw new ArgumentNullException(nameof(resolveWeights));
        _flatParameterCount = flatParameterCount ?? throw new ArgumentNullException(nameof(flatParameterCount));

        // STRENGTH IS A SHRINKAGE FACTOR, so it has to land in [0, 1]. Regularize computes
        // 1 - strength: above 1 the shrinkage goes negative and every first-layer weight FLIPS
        // SIGN on each application, and below 0 it exceeds 1 and amplifies the weights it is
        // supposed to shrink. Neither fails anywhere, they just train something else.
        if (strength < 0.0 || strength > 1.0 || double.IsNaN(strength))
        {
            throw new ArgumentOutOfRangeException(
                nameof(strength), strength,
                "L2 shrinkage strength must be in [0, 1]; 1 - strength is applied as a multiplier.");
        }
    }

    /// <summary>
    /// Resolves and caches the regularized parameter range on first use.
    /// </summary>
    /// <remarks>
    /// Deferred because the network constructs its optimizer before its layers, so the range does
    /// not exist yet at construction. Cached because the layer shapes are fixed once built, and
    /// re-walking them on every gradient step would put a layer scan on the training path.
    /// </remarks>
    private (int Start, int Count) Range()
    {
        if (!_rangeResolved)
        {
            (_start, _weightCount) = _resolveRange();
            if (_start < 0 || _weightCount < 0)
            {
                throw new InvalidOperationException(
                    $"The first-layer weight range resolved to start {_start}, count {_weightCount}; " +
                    "both must be non-negative.");
            }

            _rangeResolved = true;
        }

        return (_start, _weightCount);
    }

    public override Vector<T> Regularize(Vector<T> gradient, Vector<T> coefficients)
    {
        if (gradient.Length != coefficients.Length)
            throw new ArgumentException("Gradient and coefficient vectors must have the same length.");

        var result = new Vector<T>(gradient.Length);
        var strength = NumOps.FromDouble(Options.Strength);
        var (start, end) = ClampedRange(gradient.Length);

        // gradient + strength * coefficients inside [start, end), the gradient unchanged elsewhere
        gradient.AsSpan().CopyTo(result.AsWritableSpan());
        if (end > start)
        {
            var regularized = (Vector<T>)AiDotNetEngine.Current.Add(
                gradient.GetSubVector(start, end - start),
                (Vector<T>)AiDotNetEngine.Current.Multiply(coefficients.GetSubVector(start, end - start), strength));
            regularized.AsSpan().CopyTo(result.AsWritableSpan().Slice(start));
        }

        return result;
    }

    /// <summary>The regularized half-open index range, clipped to a vector of <paramref name="length"/>.</summary>
    private (int Start, int End) ClampedRange(int length)
    {
        var (start, count) = Range();
        int clampedStart = Math.Min(start, length);
        return (clampedStart, Math.Min(clampedStart + count, length));
    }

    /// <remarks>
    /// The tape steppers call this once PER PARAMETER TENSOR, so the flat range cannot be applied here: clamped to
    /// each tensor it added the term to the first elements of every tensor (W2, biases), not only to W1 (#3091).
    /// A tensor gets the full term exactly when it is the first graph convolution's weight tensor; a rank-1 tensor
    /// holding the whole flat parameter vector keeps the flat-range reading; any other tensor is unregularized.
    /// </remarks>
    public override Tensor<T> Regularize(Tensor<T> gradient, Tensor<T> coefficients)
    {
        if (gradient.Length != coefficients.Length)
            throw new ArgumentException("Gradient and coefficient tensors must have the same length.");

        var weights = _resolveWeights();
        if (weights is not null && (ReferenceEquals(coefficients, weights) || coefficients.SharesStorageWith(weights)))
        {
            var engine = AiDotNetEngine.Current;
            var theta = coefficients._shape.SequenceEqual(gradient._shape) ? coefficients : engine.Reshape(coefficients, gradient._shape);
            return engine.TensorAdd(gradient, engine.TensorMultiplyScalar(theta, NumOps.FromDouble(Options.Strength)));
        }

        if (coefficients.Rank == 1 && coefficients.Length == _flatParameterCount())
        {
            var result = Regularize(gradient.ToVector(), coefficients.ToVector());
            return Tensor<T>.FromVector(result).Reshape(gradient.Shape.ToArray());
        }

        return gradient;
    }

    public override Vector<T> Regularize(Vector<T> data)
    {
        var result = new Vector<T>(data.Length);
        var shrinkage = NumOps.Subtract(NumOps.One, NumOps.FromDouble(Options.Strength));
        var (start, end) = ClampedRange(data.Length);

        // data * shrinkage inside [start, end), unchanged elsewhere
        data.AsSpan().CopyTo(result.AsWritableSpan());
        if (end > start)
        {
            var shrunk = (Vector<T>)AiDotNetEngine.Current.Multiply(data.GetSubVector(start, end - start), shrinkage);
            shrunk.AsSpan().CopyTo(result.AsWritableSpan().Slice(start));
        }

        return result;
    }

    public override Matrix<T> Regularize(Matrix<T> data)
    {
        var result = new Matrix<T>(data.Rows, data.Columns);
        var shrinkage = NumOps.Subtract(NumOps.One, NumOps.FromDouble(Options.Strength));
        var (start, end) = ClampedRange(data.Rows * data.Columns);
        // Row-major flat range [start, end) is scaled by shrinkage, the rest copied unchanged
        data.AsSpan().CopyTo(result.AsWritableSpan());
        if (end > start)
        {
            var shrunk = (Vector<T>)AiDotNetEngine.Current.Multiply(new Vector<T>(data.AsSpan().Slice(start, end - start).ToArray()), shrinkage);
            shrunk.AsSpan().CopyTo(result.AsWritableSpan().Slice(start));
        }

        return result;
    }
}
