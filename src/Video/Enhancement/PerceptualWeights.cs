using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;

namespace AiDotNet.Video.Enhancement;

/// <summary>Copies torchvision's classifiers and the trained weights of LPIPS and DISTS into the loss networks.</summary>
internal static class PerceptualWeights
{
    // The convolutions' places in torchvision's vgg16.features, vgg19.features and alexnet.features.
    internal static readonly int[] Vgg16 = { 0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28 };
    internal static readonly int[] Vgg19 = { 0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34 };
    internal static readonly int[] AlexNet = { 0, 3, 6, 8, 10 };

    /// <summary>
    /// Opens the released files: a folder with torchvision's classifier and the linear weights of LPIPS, or one file with both.
    /// Only the tensors a loss network reads are kept.
    /// </summary>
    internal static TorchTensorSource Open(string path)
    {
        string[] files = Directory.Exists(path)
            ? Directory.GetFiles(path).Where(IsCheckpoint).OrderBy(file => file, StringComparer.Ordinal).ToArray()
            : new[] { path };
        TorchTensorSource? all = null;
        foreach (string file in files)
        {
            using var opened = TorchCheckpointFile.Open(file, include: IsWanted);
            var tensors = new Dictionary<string, Tensor<float>>(StringComparer.Ordinal);
            foreach (string name in Names())
            {
                if (!opened.Contains(name)) continue;
                var shape = opened.ShapeOf(name) ?? throw new InvalidDataException($"The checkpoint {file} gives no shape for '{name}'.");
                var tensor = new Tensor<float>(shape.Select(length => checked((int)length)).ToArray());
                opened.CopyTo(name, tensor.Shape.ToArray(), tensor);
                tensors[name] = tensor;
            }
            if (tensors.Count == 0) continue;
            var source = TorchTensorSource.From(tensors, file);
            all = all is null ? source : all.Or(source);
        }

        if (all is null || !all.Contains("features.0.weight") || !all.Contains("lin0.model.1.weight"))
            throw new InvalidDataException(
                $"LPIPS needs two released files, and {path} does not hold both: torchvision's vgg16-397923af.pth (tensors "
                + "\"features.N.weight\") and lpips/weights/v0.1/vgg.pth of richzhang/PerceptualSimilarity (tensors "
                + "\"linK.model.1.weight\"). Put both into one folder and give its path.");
        return all;
    }

    private static bool IsCheckpoint(string file)
        => Path.GetExtension(file).ToLowerInvariant() is ".pth" or ".pt" or ".bin" or ".safetensors";

    private static bool IsWanted(string name)
        => name.StartsWith("features.", StringComparison.Ordinal) || name.StartsWith("lin", StringComparison.Ordinal);

    private static IEnumerable<string> Names()
        => Vgg16.SelectMany(place => new[] { $"features.{place}.weight", $"features.{place}.bias" })
            .Concat(Enumerable.Range(0, 5).Select(k => $"lin{k}.model.1.weight"));

    /// <summary>Copies "features.N.weight" and "features.N.bias" into weight and bias of each convolution in turn.</summary>
    internal static void LoadConvolutions<T>(TorchTensorSource source, int[] places, IReadOnlyList<Tensor<T>> tensors)
    {
        if (tensors.Count != 2 * places.Length)
            throw new InvalidOperationException($"{places.Length} convolutions have {tensors.Count} tensors instead of a weight and a bias each.");
        for (int i = 0; i < places.Length; i++)
        {
            source.CopyTo($"features.{places[i]}.weight", tensors[2 * i].Shape.ToArray(), tensors[2 * i]);
            source.CopyTo($"features.{places[i]}.bias", tensors[2 * i + 1].Shape.ToArray(), tensors[2 * i + 1]);
        }
    }

    /// <summary>As above, for convolutions held in a model's layer list.</summary>
    internal static void LoadConvolutions<T>(TorchTensorSource source, int[] places, IReadOnlyList<ILayer<T>> layers, int first)
        => LoadConvolutions(source, places, TapeTrainingStep<T>.CollectParameters(layers.Skip(first).Take(places.Length)));

    /// <summary>Copies the linear weights of richzhang/PerceptualSimilarity (lpips/weights/v0.1), one vector per stage.</summary>
    internal static void LoadLpipsLinear<T>(TorchTensorSource source, IReadOnlyList<Tensor<T>> linear)
    {
        for (int k = 0; k < linear.Count; k++)
            source.CopyTo($"lin{k}.model.1.weight", new[] { 1, linear[k].Length, 1, 1 }, linear[k]);
    }
}
