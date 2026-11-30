using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>One FP32 row times an input-major weight matrix. Each product is rounded before the
/// fixed tree adds rows. Backward uses that same tree for the transposed contraction.</summary>
internal static class RankInvariantDenseContraction<T>
{
    internal static Tensor<T> Forward(Tensor<T> input, Tensor<T> weights, IEngine engine)
    {
        if (typeof(T) != typeof(float) || input.Rank != 2 || input.Shape[0] != 1 ||
            weights.Rank != 2 || weights.Shape[0] != input.Length)
            throw new NotSupportedException("Rank-invariant dense contraction requires one FP32 feature vector.");

        var result = Contract(input, weights, transpose: false, engine);
        DifferentiableOps.RecordBinary("RankInvariantDense", result, input, weights,
            static (gradient, inputs, _, _, execution, accumulated) =>
            {
                var inputGradient = Contract(gradient, inputs[1], transpose: true, execution);
                var weightGradient = Outer(inputs[0], gradient, execution);
                DifferentiableOps.AccumulateGrad(accumulated, inputs[0], inputGradient, execution);
                DifferentiableOps.AccumulateGrad(accumulated, inputs[1], weightGradient, execution);
            });
        return result;
    }

    private static Tensor<T> Contract(Tensor<T> vector, Tensor<T> matrix, bool transpose, IEngine engine)
    {
        int rows = vector.Length, columns = matrix.Shape[transpose ? 0 : 1];
        var coefficients = (float[])(object)vector.ToArray();
        var weights = (float[])(object)matrix.ToArray();
        float[] result;
        if (GetDevice(engine) is { } device)
        {
            using var w = device.AllocateBuffer(weights);
            using var x = device.AllocateBuffer(coefficients);
            using var products = device.AllocateBuffer(weights.Length);
            using var transposed = transpose ? device.AllocateBuffer(weights.Length) : null;
            if (transposed is not null)
                device.Transpose(w, transposed, columns, rows);
            device.BroadcastMultiplyFirstAxis(transposed ?? w, x, products, rows, columns);

            // Merge rows [0, stride) with rows [stride, rows). Unpaired rows stay at
            // their existing positions. Separate launches prevent multiply/add contraction.
            using var right = device.AllocateBuffer(weights.Length);
            using var sum = device.AllocateBuffer(weights.Length);
            for (int stride = TreeStride(rows); stride > 0; stride /= 2)
            {
                int elements = checked((rows - stride) * columns);
                device.Copy(products, stride * columns, right, 0, elements);
                device.Add(products, right, sum, elements);
                device.Copy(sum, 0, products, 0, elements);
                rows = stride;
            }
            using var output = device.AllocateBuffer(columns);
            device.Copy(products, 0, output, 0, columns);
            result = device.DownloadBuffer(output);
        }
        else
        {
            var products = new float[weights.Length];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < columns; c++)
                    products[r * columns + c] = coefficients[r] * weights[transpose ? c * rows + r : r * columns + c];
            for (int stride = TreeStride(rows); stride > 0; stride /= 2)
            {
                int elements = checked((rows - stride) * columns);
                for (int i = 0; i < elements; i++) products[i] += products[stride * columns + i];
                rows = stride;
            }
            result = new float[columns];
            Array.Copy(products, result, columns);
        }
        return new Tensor<T>((T[])(object)result, [1, columns]);
    }

    private static int TreeStride(int rows)
    {
        if (rows <= 1) return 0;
        int stride = 1;
        while (stride <= (rows - 1) / 2) stride *= 2;
        return stride;
    }

    private static Tensor<T> Outer(Tensor<T> left, Tensor<T> right, IEngine engine)
    {
        var x = (float[])(object)left.ToArray();
        var y = (float[])(object)right.ToArray();
        int count = checked(x.Length * y.Length);
        float[] result;
        if (GetDevice(engine) is { } device)
        {
            using var a = device.AllocateBuffer(x);
            using var b = device.AllocateBuffer(y);
            using var products = device.AllocateBuffer(count);
            device.OuterProduct(a, b, products, x.Length, y.Length);
            result = device.DownloadBuffer(products);
        }
        else
        {
            result = new float[count];
            for (int i = 0; i < x.Length; i++)
                for (int j = 0; j < y.Length; j++)
                    result[i * y.Length + j] = x[i] * y[j];
        }
        return new Tensor<T>((T[])(object)result, [x.Length, y.Length]);
    }

    private static IDirectGpuBackend? GetDevice(IEngine engine)
    {
        if (engine is DirectGpuTensorEngine direct)
            return direct.GetBackend() ?? throw new InvalidOperationException("The requested rank-invariant GPU is unavailable.");
        if (engine.SupportsGpu)
            throw new NotSupportedException("Rank-invariant GPU arithmetic requires a direct FP32 backend.");
        return null;
    }
}
