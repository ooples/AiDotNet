using AiDotNet.Interfaces;

namespace AiDotNet.Pruning;

/// <summary>
/// Channel selection over host copies of weight tensors: keeping, zeroing and scoring the slices of one axis.
/// </summary>
internal static class ChannelSlicing
{
    /// <summary>The tensor's values, row-major.</summary>
    public static double[] Values<T>(Tensor<T> tensor) => tensor.Contiguous().Cast<double>().ToArray();

    /// <summary>A tensor of <paramref name="shape"/> holding <paramref name="values"/>.</summary>
    public static Tensor<T> FromValues<T>(double[] values, int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    /// <summary>The sizes before, along and after <paramref name="axis"/>.</summary>
    private static (int Outer, int Count, int Inner) Split(int[] shape, int axis)
    {
        if (axis < 0 || axis >= shape.Length)
            throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} is outside a rank-{shape.Length} tensor.");
        int outer = 1, inner = 1;
        for (int i = 0; i < axis; i++) outer *= shape[i];
        for (int i = axis + 1; i < shape.Length; i++) inner *= shape[i];
        return (outer, shape[axis], inner);
    }

    /// <summary>A new tensor holding only the slices of <paramref name="axis"/> that <paramref name="keep"/> lists, in
    /// that order.</summary>
    public static Tensor<T> Keep<T>(Tensor<T> tensor, int axis, int[] keep)
    {
        var shape = tensor.Shape.ToArray();
        var (outer, count, inner) = Split(shape, axis);
        foreach (int k in keep)
            if (k < 0 || k >= count) throw new ArgumentOutOfRangeException(nameof(keep), $"Channel {k} is outside 0..{count - 1}.");
        var source = Values(tensor);
        var kept = new double[outer * keep.Length * inner];
        for (int o = 0; o < outer; o++)
            for (int j = 0; j < keep.Length; j++)
                Array.Copy(source, (o * count + keep[j]) * inner, kept, (o * keep.Length + j) * inner, inner);
        shape[axis] = keep.Length;
        return FromValues<T>(kept, shape);
    }

    /// <summary>Zeroes, in place, the slices of <paramref name="axis"/> whose entry in <paramref name="keep"/> is false;
    /// slice <c>i</c> follows entry <c>i % keep.Length</c>. Returns whether anything changed.</summary>
    public static bool ZeroInPlace<T>(Tensor<T> tensor, int axis, bool[] keep)
    {
        if (tensor.Length == 0 || keep.Length == 0) return false;
        var (outer, count, inner) = Split(tensor.Shape.ToArray(), axis);
        bool any = false;
        for (int c = 0; c < count && !any; c++) any = !keep[c % keep.Length];
        if (!any) return false;
        var values = Values(tensor);
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < count; c++)
                if (!keep[c % keep.Length]) Array.Clear(values, (o * count + c) * inner, inner);
        FromValues<T>(values, tensor.Shape.ToArray()).CopyTo(tensor.AsWritableSpan());
        return true;
    }

    /// <summary>
    /// The importance of each of <paramref name="channels"/> channels by <paramref name="strategy"/>: the weight is laid
    /// out as a [fan-in, slices] matrix, the strategy scores every weight (with its gradient when given), and a slice's
    /// score is the mean over its column; slice <c>i</c> adds to channel <c>i % channels</c>.
    /// </summary>
    public static double[] Scores<T>(IPruningStrategy<T> strategy, ChannelWeight<T> weight, Tensor<T>? gradient, int channels)
    {
        var shape = weight.Weight.Shape.ToArray();
        var (outer, count, inner) = Split(shape, weight.Axis);
        int fan = outer * inner;
        var result = new double[channels];
        if (fan == 0 || count == 0 || count % channels != 0) return result;
        var w = Columns(Values(weight.Weight), outer, count, inner);
        Matrix<T>? g = null;
        if (gradient is not null)
        {
            if (gradient.Length != weight.Weight.Length)
                throw new ArgumentException("A gradient does not match its weight's size.", nameof(gradient));
            g = FromValues<T>(Columns(Values(gradient), outer, count, inner), new[] { fan, count }).ToMatrix();
        }
        var scores = Values(Tensor<T>.FromMatrix(strategy.ComputeImportanceScores(FromValues<T>(w, new[] { fan, count }).ToMatrix(), g)));
        for (int f = 0; f < fan; f++)
            for (int c = 0; c < count; c++) result[c % channels] += Math.Abs(scores[f * count + c]) / fan;
        return result;
    }

    /// <summary>A tensor's values laid out as a [fan-in, slices] matrix, row-major.</summary>
    private static double[] Columns(double[] values, int outer, int count, int inner)
    {
        var columns = new double[values.Length];
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < count; c++)
                for (int i = 0; i < inner; i++) columns[(o * inner + i) * count + c] = values[(o * count + c) * inner + i];
        return columns;
    }

    /// <summary>Whether an activation (<paramref name="scalar"/> or <paramref name="vector"/>) maps zero to zero; no
    /// activation does. A vector activation (softmax) mixes channels, so it never counts.</summary>
    public static bool MapsZeroToZero<T>(IActivationFunction<T>? scalar, IVectorActivationFunction<T>? vector)
    {
        if (vector is not null) return false;
        if (scalar is null) return true;
        var ops = MathHelper.GetNumericOperations<T>();
        return ops.ToDouble(scalar.Activate(ops.Zero)) == 0.0;
    }
}
