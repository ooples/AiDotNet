using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regularization;

/// <summary>
/// An L2 penalty on some of a network's weights: it adds strength * weight to the gradient of the chosen tensors and
/// leaves every other gradient as it is.
/// </summary>
/// <remarks>
/// Published models often decay part of their weights only, such as the first layer. The choice is made per layer when
/// a gradient arrives, because a network creates its optimizer before its layers.
/// </remarks>
/// <typeparam name="T">The numeric type of the network.</typeparam>
[ComponentType(ComponentType.Regularizer)]
[PipelineStage(PipelineStage.Training)]
internal sealed class SelectedWeightsL2Regularization<T> : RegularizationBase<T, Tensor<T>, Tensor<T>>
{
    private readonly Func<IReadOnlyList<ILayer<T>>> _layers;
    private readonly Func<IReadOnlyList<ILayer<T>>, IEnumerable<Tensor<T>>> _decayed;

    /// <param name="strength">The factor on the weight; 0 or more.</param>
    /// <param name="layers">The network's layers, in the order of its flat parameter vector.</param>
    /// <param name="decayed">The trainable tensors of those layers that the penalty covers.</param>
    internal SelectedWeightsL2Regularization(
        double strength,
        Func<IReadOnlyList<ILayer<T>>> layers,
        Func<IReadOnlyList<ILayer<T>>, IEnumerable<Tensor<T>>> decayed)
        : base(new RegularizationOptions { Type = RegularizationType.L2, Strength = strength })
    {
        if (strength < 0.0 || double.IsNaN(strength) || double.IsInfinity(strength))
            throw new ArgumentOutOfRangeException(nameof(strength), strength, "The L2 strength must be a finite number of at least 0.");
        _layers = layers ?? throw new ArgumentNullException(nameof(layers));
        _decayed = decayed ?? throw new ArgumentNullException(nameof(decayed));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The training step calls this once per parameter tensor. A rank-1 tensor that is none of the network's own and
    /// has the length of the whole parameter vector is read as that vector.
    /// </remarks>
    public override Tensor<T> Regularize(Tensor<T> gradient, Tensor<T> coefficients)
    {
        if (gradient.Length != coefficients.Length)
            throw new ArgumentException("The gradient and the coefficients must have the same length.");

        var layers = _layers();
        if (_decayed(layers).Any(tensor => IsSame(tensor, coefficients)))
        {
            var theta = coefficients._shape.SequenceEqual(gradient._shape) ? coefficients : Engine.Reshape(coefficients, gradient._shape);
            return Engine.TensorAdd(gradient, Engine.TensorMultiplyScalar(theta, NumOps.FromDouble(Options.Strength)));
        }

        bool isWholeVector = coefficients.Rank == 1
            && coefficients.Length == layers.Sum(layer => layer.ParameterCount)
            && !layers.Any(layer => WeightsOf(layer).Any(tensor => IsSame(tensor, coefficients)));
        return isWholeVector
            ? Tensor<T>.FromVector(Regularize(gradient.ToVector(), coefficients.ToVector())).Reshape(gradient._shape)
            : gradient;
    }

    /// <inheritdoc/>
    public override Vector<T> Regularize(Vector<T> gradient, Vector<T> coefficients)
    {
        if (gradient.Length != coefficients.Length)
            throw new ArgumentException("The gradient and the coefficients must have the same length.");

        var result = new Vector<T>(gradient.Length);
        gradient.AsSpan().CopyTo(result.AsWritableSpan());
        var strength = NumOps.FromDouble(Options.Strength);
        foreach (var (start, length) in DecayedRanges(gradient.Length))
        {
            var decayed = (Vector<T>)Engine.Add(
                gradient.GetSubVector(start, length),
                (Vector<T>)Engine.Multiply(coefficients.GetSubVector(start, length), strength));
            decayed.AsSpan().CopyTo(result.AsWritableSpan().Slice(start));
        }

        return result;
    }

    /// <inheritdoc/>
    public override Vector<T> Regularize(Vector<T> data)
    {
        var result = new Vector<T>(data.Length);
        data.AsSpan().CopyTo(result.AsWritableSpan());
        var factor = ShrinkTowardZero(NumOps.FromDouble(Options.Strength));
        foreach (var (start, length) in DecayedRanges(data.Length))
        {
            var shrunk = (Vector<T>)Engine.Multiply(data.GetSubVector(start, length), factor);
            shrunk.AsSpan().CopyTo(result.AsWritableSpan().Slice(start));
        }

        return result;
    }

    /// <inheritdoc/>
    public override Matrix<T> Regularize(Matrix<T> data)
        => throw new NotSupportedException(
            "This penalty belongs to chosen weights of one network, and a data matrix holds none of them.");

    /// <summary>The trainable tensors of a layer, none for a layer without any.</summary>
    internal static IEnumerable<Tensor<T>> WeightsOf(ILayer<T> layer)
        => (layer as ITrainableLayer<T>)?.GetTrainableParameters() ?? [];

    private static bool IsSame(Tensor<T> own, Tensor<T> other)
        => ReferenceEquals(own, other) || (own.Length == other.Length && other.SharesStorageWith(own));

    // Where the chosen tensors sit in the network's flat parameter vector.
    private List<(int Start, int Length)> DecayedRanges(int vectorLength)
    {
        var layers = _layers();
        var decayed = _decayed(layers).ToList();
        var ranges = new List<(int, int)>();
        long layerStart = 0;
        foreach (var layer in layers)
        {
            long start = layerStart;
            foreach (var tensor in WeightsOf(layer))
            {
                if (tensor.Length > 0 && decayed.Any(chosen => IsSame(chosen, tensor)))
                    ranges.Add((checked((int)start), tensor.Length));
                start += tensor.Length;
            }

            layerStart += layer.ParameterCount;
        }

        if (layerStart != vectorLength)
        {
            throw new ArgumentException(
                $"The vector has {vectorLength} entries but the network has {layerStart} parameters.");
        }

        return ranges;
    }
}
