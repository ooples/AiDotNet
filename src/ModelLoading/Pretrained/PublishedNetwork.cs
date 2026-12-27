using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// A network as its published files describe it. It is never trained or run: results that were saved without the published
/// weights are opened as copies of it, which share its weights until something writes to them.
/// </summary>
/// <remarks>Every copy keeps it alive. When the last one is gone, so is this network.</remarks>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
[InfraType(InfraType.Persistence)]
internal sealed class PublishedNetwork<T>
{
    private static readonly object Gate = new();
    private static readonly Dictionary<string, WeakReference<PublishedNetwork<T>>> Known = new(StringComparer.Ordinal);

    private readonly NeuralNetworkBase<T> _network;
    private readonly string?[] _digests;

    private PublishedNetwork(NeuralNetworkBase<T> network)
    {
        Guard.NotNull(network, nameof(network));
        _network = network;
        _digests = new string?[network.Layers.Count];
    }

    /// <summary>The network of the reference's files, which are in <paramref name="directory"/> and have the recorded content.</summary>
    internal static PublishedNetwork<T> Open(PublishedReference reference, string directory)
    {
        string key = reference.NetworkKey;
        // Two results opened at once must not load the weights twice.
        lock (Gate)
        {
            if (Known.TryGetValue(key, out var held) && held.TryGetTarget(out var known)) return known;
            foreach (string gone in Known.Where(entry => !entry.Value.TryGetTarget(out _)).Select(entry => entry.Key).ToList())
                Known.Remove(gone);

            var files = reference.Files.ToDictionary(file => file.Name, file => Path.Combine(directory, file.Name), StringComparer.Ordinal);
            var network = PretrainedLoader<T>.LoadFiles(directory, reference.ToSource(), files).Model;
            network.PrepareAsPublished();
            var opened = new PublishedNetwork<T>(network);
            Known[key] = new WeakReference<PublishedNetwork<T>>(opened);
            return opened;
        }
    }

    /// <summary>The directories the reference's files may be in.</summary>
    internal static IEnumerable<string> PlacesOf(PublishedReference reference)
    {
        if (reference.Kind != PretrainedModelKind.HuggingFace)
        {
            yield return reference.Locator;
            yield break;
        }

        // The loader creates its cache directory, which must not happen for a path of another computer.
        if (reference.CacheDirectory is { } recorded && Directory.Exists(recorded)) yield return CachePlace(reference, recorded);
        yield return CachePlace(reference, null);
    }

    private static string CachePlace(PublishedReference reference, string? cacheDirectory)
    {
        using var loader = new HuggingFaceModelLoader<T>(cacheDir: cacheDirectory);
        return loader.GetCachePath(reference.Locator, reference.Revision ?? "main");
    }

    /// <summary>A network of its own that shares these weights.</summary>
    internal NeuralNetworkBase<T> Copy()
    {
        lock (_network) return (NeuralNetworkBase<T>)_network.DeepCopy();
    }

    internal int LayerCount => _digests.Length;

    internal bool HasSameArchitecture(NeuralNetworkBase<T> other)
    {
        lock (_network)
            return _network.GetType() == other.GetType() && Describe(_network).AsSpan().SequenceEqual(Describe(other));

        static byte[] Describe(NeuralNetworkBase<T> network)
        {
            using var stream = new MemoryStream();
            using var writer = new BinaryWriter(stream);
            network.Architecture.WriteDescriptor(writer);
            writer.Flush();
            return stream.ToArray();
        }
    }

    /// <summary>The digest of a layer's values, or null for a layer without any or of another type.</summary>
    internal string? DigestOf(int index, Type layerType)
    {
        lock (_network)
        {
            var layer = _network.Layers[index];
            if (layer.GetType() != layerType || layer.ParameterCount == 0) return null;
            return _digests[index] ??= PublishedReference.DigestOf(layer);
        }
    }

    internal Vector<T> ValuesOf(int index)
    {
        lock (_network) return _network.Layers[index].GetParameters();
    }
}
