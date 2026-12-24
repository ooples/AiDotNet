namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Takes samples out of a tensor whose first axis counts them, whatever shape a sample has.</summary>
internal static class SampleRows
{
    internal static Tensor<T> Take<T>(Tensor<T> data, IReadOnlyList<int> samples)
    {
        int size = data.Length / data.Shape[0];
        var shape = data.Shape.ToArray();
        shape[0] = samples.Count;
        var result = new Tensor<T>(shape);
        var from = data.Contiguous().AsSpan();
        var to = result.AsWritableSpan();
        for (int i = 0; i < samples.Count; i++) from.Slice(samples[i] * size, size).CopyTo(to.Slice(i * size, size));
        return result;
    }

    internal static Tensor<T> Take<T>(Tensor<T> data, int start, int count) => Take(data, Enumerable.Range(start, count).ToArray());

    /// <summary>Encodes the samples in parts and returns one row per sample.</summary>
    internal static Tensor<T> Encode<T>(Func<Tensor<T>, Tensor<T>> encode, Tensor<T> data, int batchSize = 256)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < data.Shape[0]; start += batchSize)
        {
            int count = Math.Min(batchSize, data.Shape[0] - start);
            var output = encode(Take(data, start, count)).Contiguous();
            parts.Add(output.Reshape(count, output.Length / count));
        }

        return parts.Count == 1 ? parts[0] : AiDotNetEngine.Current.TensorConcatenate(parts.ToArray(), 0);
    }
}
