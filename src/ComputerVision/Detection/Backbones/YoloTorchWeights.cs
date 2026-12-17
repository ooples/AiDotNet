using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Copies tensors from an ultralytics state dict (names such as <c>model.2.cv1.conv.weight</c>) into the YOLO blocks.
/// </summary>
/// <remarks>
/// Several blocks hold, as separate layers, what the reference computes with one convolution and then splits along
/// the output channels (C2f's <c>cv1</c>, the attention <c>qkv</c>). Convolution and batch-norm tensors all lead with
/// the output channel, so those layers load a row subset of the stored tensor.
/// </remarks>
internal static class YoloTorchWeights
{
    /// <summary>Copies the whole stored tensor <paramref name="name"/> into <paramref name="target"/>.</summary>
    internal static void Copy<T>(TorchTensorSource source, string name, Tensor<T> target)
    {
        source.CopyTo(name, target.Shape.ToArray(), target);
        AiDotNetEngine.Current.InvalidatePersistentTensor(target);
    }

    /// <summary>
    /// Copies the rows <paramref name="rows"/> (leading-axis indices) of the stored tensor <paramref name="name"/>,
    /// which has <paramref name="storedRows"/> rows and the target's trailing shape.
    /// </summary>
    internal static void CopyRows<T>(TorchTensorSource source, string name, Tensor<T> target, int storedRows, IReadOnlyList<int> rows)
    {
        var targetShape = target.Shape.ToArray();
        if (targetShape.Length == 0 || targetShape[0] != rows.Count)
            throw new ArgumentException($"'{name}': the layer holds {(targetShape.Length == 0 ? 0 : targetShape[0])} rows, but {rows.Count} were selected.");
        var storedShape = (int[])targetShape.Clone();
        storedShape[0] = storedRows;
        var all = source.Read(name, storedShape);
        int perRow = all.Length / storedRows;
        var picked = new double[rows.Count * perRow];
        for (int r = 0; r < rows.Count; r++)
        {
            if (rows[r] < 0 || rows[r] >= storedRows)
                throw new ArgumentOutOfRangeException(nameof(rows), rows[r], $"'{name}' has {storedRows} rows.");
            Array.Copy(all, rows[r] * perRow, picked, r * perRow, perRow);
        }
        TorchTensorSource.From((string _, int[] _) => picked).CopyTo(name, targetShape, target);
        AiDotNetEngine.Current.InvalidatePersistentTensor(target);
    }

    /// <summary>The contiguous rows [start, start + count).</summary>
    internal static int[] Range(int start, int count) => Enumerable.Range(start, count).ToArray();

    /// <summary>Loads <c>prefix.weight</c> and, when the layer has one, <c>prefix.bias</c> of an <c>nn.Conv2d</c>.</summary>
    internal static void Conv2d<T>(TorchTensorSource source, ConvolutionalLayer<T> layer, string prefix)
    {
        Copy(source, prefix + ".weight", layer.GetFilters());
        var bias = layer.GetBiases();
        if (bias is not null) Copy(source, prefix + ".bias", bias);
    }

    /// <summary>Loads an <c>nn.ConvTranspose2d</c> (weight <c>[in, out, k, k]</c>, as the layer stores it, and bias).</summary>
    internal static void ConvTranspose2d<T>(TorchTensorSource source, DeconvolutionalLayer<T> layer, string prefix)
    {
        // The layer registers its kernel [in, out, k, k] and then its bias [out].
        var tensors = layer.GetTrainableParameters();
        var weights = tensors.FirstOrDefault(t => t.Rank == 4)
            ?? throw new InvalidOperationException($"'{prefix}' has no materialized kernel; run a forward pass first.");
        Copy(source, prefix + ".weight", weights);
        var bias = tensors.FirstOrDefault(t => t.Rank == 1);
        if (bias is not null) Copy(source, prefix + ".bias", bias);
    }

    /// <summary>Loads the four tensors of an <c>nn.BatchNorm2d</c>, optionally a row subset of them.</summary>
    internal static void BatchNorm<T>(TorchTensorSource source, BatchNormalizationLayer<T> layer, string prefix,
        int storedRows = 0, IReadOnlyList<int>? rows = null)
    {
        void Load(string suffix, Tensor<T> target)
        {
            if (rows is null) Copy(source, prefix + suffix, target);
            else CopyRows(source, prefix + suffix, target, storedRows, rows);
        }
        Load(".weight", layer.GetGamma());
        Load(".bias", layer.GetBeta());
        Load(".running_mean", layer.GetRunningMean());
        Load(".running_var", layer.GetRunningVariance());
    }
}
