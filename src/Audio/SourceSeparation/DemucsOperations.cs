namespace AiDotNet.Audio.SourceSeparation;

/// <summary>Operations and initial weights that the Demucs networks share.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class DemucsOperations<T>
{
    // The standard deviation that Demucs moves its first weights toward (Defossez et al. 2019, Sec. 4.3).
    private const double ReferenceDeviation = 0.1;

    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The rescaled first weights of a convolution whose kernel has <paramref name="shape"/>, with its second axis read.</summary>
    internal static (Tensor<T> Kernel, Tensor<T> Bias) Convolution(Random random, int[] shape, int outputs)
    {
        double bound = 1.0 / Math.Sqrt(shape.Skip(1).Aggregate(1, (a, b) => a * b));
        double[] Uniform(int count)
        {
            var values = new double[count];
            for (int i = 0; i < count; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return values;
        }

        double[] kernel = Uniform(shape.Aggregate(1, (a, b) => a * b)), bias = Uniform(outputs);
        double mean = kernel.Average(), deviation = Math.Sqrt(kernel.Sum(v => (v - mean) * (v - mean)) / Math.Max(1, kernel.Length - 1));
        double scale = deviation > 0 ? Math.Sqrt(ReferenceDeviation / deviation) : 1;
        return (new Tensor<double>(kernel.Select(v => v * scale).ToArray(), shape).Cast<T>(),
            new Tensor<double>(bias.Select(v => v * scale).ToArray(), new[] { outputs }).Cast<T>());
    }

    /// <summary>A tensor of one value.</summary>
    internal static Tensor<T> Filled(double value, params int[] shape) => Engine.TensorAddScalar(new Tensor<T>(shape), NumOps.FromDouble(value));

    /// <summary>The exact GELU.</summary>
    internal static Tensor<T> Gelu(Tensor<T> x)
        => Engine.TensorMultiply(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(0.5)),
            Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.0 / Math.Sqrt(2.0)))), NumOps.One));

    /// <summary>A gated linear unit over the channels: one half decides how much of the other half passes.</summary>
    internal static Tensor<T> Gate(Tensor<T> x)
    {
        var half = x.Shape.ToArray();
        half[1] /= 2;
        var start = new int[half.Length];
        var value = Engine.TensorSlice(x, start, half);
        start = new int[half.Length];
        start[1] = half[1];
        return Engine.TensorMultiply(value, Engine.Sigmoid(Engine.TensorSlice(x, start, half)));
    }

    /// <summary>The tensor plus one value per channel.</summary>
    internal static Tensor<T> AddPerChannel(Tensor<T> x, Tensor<T> bias)
        => Engine.TensorAdd(x, Engine.TensorBroadcastTo(Engine.Reshape(bias, PerChannel(x, bias.Length)), x.Shape.ToArray()));

    /// <summary>The tensor times one value per channel.</summary>
    internal static Tensor<T> ScalePerChannel(Tensor<T> x, Tensor<T> gain)
        => Engine.TensorMultiply(x, Engine.TensorBroadcastTo(Engine.Reshape(gain, PerChannel(x, gain.Length)), x.Shape.ToArray()));

    /// <summary>Zero mean and unit variance over all but the first axis, then a gain and an offset per channel.</summary>
    internal static Tensor<T> Normalize(Tensor<T> x, Tensor<T> gain, Tensor<T> offset, double epsilon = 1e-5)
    {
        var shape = x.Shape.ToArray();
        var axes = Enumerable.Range(1, shape.Length - 1).ToArray();
        var centered = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(Engine.ReduceMean(x, axes, keepDims: true), shape));
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.ReduceMean(Engine.TensorSquare(centered), axes, keepDims: true), NumOps.FromDouble(epsilon)));
        return AddPerChannel(ScalePerChannel(Engine.TensorDivide(centered, Engine.TensorBroadcastTo(deviation, shape)), gain), offset);
    }

    /// <summary>Mean and sample deviation over all but the first axis, which stay as axes of length one.</summary>
    internal static (Tensor<T> Mean, Tensor<T> Deviation) Statistics(Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        var axes = Enumerable.Range(1, shape.Length - 1).ToArray();
        var mean = Engine.ReduceMean(x, axes, keepDims: true);
        var squares = Engine.ReduceSum(Engine.TensorSquare(Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, shape))), axes, keepDims: true);
        // The tiny offset only keeps the root's gradient finite for silence.
        return (mean, Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(squares, NumOps.FromDouble(1.0 / Math.Max(1, (x.Length / shape[0]) - 1))), NumOps.FromDouble(1e-20))));
    }

    private static int[] PerChannel(Tensor<T> x, int channels)
    {
        var shape = Enumerable.Repeat(1, x.Rank).ToArray();
        shape[1] = channels;
        return shape;
    }
}
