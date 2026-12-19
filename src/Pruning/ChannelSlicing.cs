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
    /// out as a matrix with one slice per column ([fan-in, slices]), or one slice per row ([slices, fan-in]) for a
    /// strategy that scores rows as its structures (<see cref="StructuredPruningStrategy{T}"/> pruning filters), the
    /// strategy scores every weight (with its gradient when given), and a slice's score is the mean over its fan-in;
    /// slice <c>i</c> adds to channel <c>i % channels</c>.
    /// </summary>
    public static double[] Scores<T>(IPruningStrategy<T> strategy, ChannelWeight<T> weight, Tensor<T>? gradient, int channels)
    {
        var shape = weight.Weight.Shape.ToArray();
        var (outer, count, inner) = Split(shape, weight.Axis);
        int fan = outer * inner;
        var result = new double[channels];
        if (fan == 0 || count == 0 || count % channels != 0) return result;
        if (gradient is not null && !gradient.Shape.ToArray().SequenceEqual(shape))
            throw new ArgumentException("A gradient does not match its weight's shape.", nameof(gradient));
        bool rows = strategy is StructuredPruningStrategy<T> { ScoresRows: true };
        double[] Layout(Tensor<T> t)
        {
            var columns = Columns(Values(t), outer, count, inner);
            return rows ? Transpose(columns, fan, count) : columns;
        }
        int[] matrixShape = rows ? new[] { count, fan } : new[] { fan, count };
        var g = gradient is null ? null : FromValues<T>(Layout(gradient), matrixShape).ToMatrix();
        var scores = Values(Tensor<T>.FromMatrix(strategy.ComputeImportanceScores(FromValues<T>(Layout(weight.Weight), matrixShape).ToMatrix(), g)));
        for (int f = 0; f < fan; f++)
            for (int c = 0; c < count; c++)
                result[c % channels] += Math.Abs(scores[rows ? c * fan + f : f * count + c]) / fan;
        return result;
    }

    /// <summary>The L2 norm of each slice of the weight's channel axis; slice <c>i</c> adds to channel
    /// <c>i % channels</c>.</summary>
    public static double[] MagnitudeScores<T>(ChannelWeight<T> weight, int channels)
    {
        var (outer, count, inner) = Split(weight.Weight.Shape.ToArray(), weight.Axis);
        var result = new double[channels];
        if (outer * inner == 0 || count == 0 || count % channels != 0) return result;
        var values = Values(weight.Weight);
        var squares = new double[count];
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < count; c++)
                for (int i = 0; i < inner; i++)
                {
                    double v = values[(o * count + c) * inner + i];
                    squares[c] += v * v;
                }
        for (int c = 0; c < count; c++) result[c % channels] += Math.Sqrt(squares[c]);
        return result;
    }

    /// <summary>A row-major [rows, cols] matrix's values transposed to [cols, rows].</summary>
    private static double[] Transpose(double[] values, int rows, int cols)
    {
        var transposed = new double[values.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) transposed[c * rows + r] = values[r * cols + c];
        return transposed;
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
