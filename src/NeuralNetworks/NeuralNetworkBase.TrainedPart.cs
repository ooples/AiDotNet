using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

// Saving a network without the layers that still have the values of its published files. Everything else is written as in
// an ordinary save, so nothing a full file holds is missing: a layer is left out only when its values are the published ones
// bit for bit, whatever changed them or did not.
public abstract partial class NeuralNetworkBase<T>
{
    /// <summary>Where the published weights came from. Losing it only means that the whole network is saved.</summary>
    [AiDotNet.Attributes.Scratch]
    internal PublishedOrigin? PublishedOrigin { get; set; }

    [AiDotNet.Attributes.Scratch]
    private bool _keepsPublishedLayers;

    /// <summary>Whether a result with this network is saved without its published weights.</summary>
    internal bool SavesTrainedPart => _keepsPublishedLayers && PublishedOrigin is not null;

    private void CopyPublishedOriginTo(NeuralNetworkBase<T> copy)
    {
        copy.PublishedOrigin = PublishedOrigin;
        copy._keepsPublishedLayers = _keepsPublishedLayers;
    }

    internal void PrepareAsPublished()
    {
        EnsureParametersReady();
        BindLayerGraphReferences();
        MaterializeParameters();
        ReconcileCanonicalNestedNetworkLayerViews();
    }

    /// <summary>
    /// Writes the network without the layers its published files hold, or returns null when it has to be saved in full: the
    /// files are gone or changed, or they no longer describe this network.
    /// </summary>
    /// <param name="withTokenizer">Whether the tokenizer of the published files is a part of what is saved.</param>
    /// <param name="reference">What opening the bytes needs.</param>
    internal byte[]? TrySerializeTrainedPart(bool withTokenizer, out PublishedReference? reference)
    {
        reference = null;
        if (!SavesTrainedPart || PublishedOrigin is not { } origin) return null;

        try
        {
            var described = PublishedReference.Describe(origin, withTokenizer);
            var published = PublishedNetwork<T>.Open(described, origin.Directory);
            PrepareAsPublished();
            if (published.LayerCount != _layers.Count || !published.HasSameArchitecture(this))
                return SavedInFull("its published files describe a network of another shape");

            var trained = LastLayerWithParameters();
            var digests = new string?[_layers.Count];
            for (int i = 0; i < digests.Length; i++)
            {
                if (_layers[i].ParameterCount == 0) continue;
                digests[i] = PublishedReference.DigestOf(_layers[i]);
                if (!ReferenceEquals(_layers[i], trained) && digests[i] == published.DigestOf(i, _layers[i].GetType()))
                    described.Layers.Add(new PublishedLayer { Index = i, Sha256 = digests[i] ?? string.Empty });
            }

            if (described.Layers.Count == 0) return SavedInFull("none of its layers has the published values");

            described.Network = GetType().Name.Split('`')[0];
            byte[] data;
            using (TrainedPartScope.Write(this, new HashSet<int>(described.Layers.Select(layer => layer.Index)))) data = Serialize();

            // A file that cannot be opened again would lose the training, so it is opened here before it replaces a full one.
            var reopened = OpenTrainedPart(described, published, origin, data);
            for (int i = 0; i < digests.Length; i++)
            {
                if (digests[i] is { } digest && PublishedReference.DigestOf(reopened._layers[i]) != digest)
                    return SavedInFull($"layer {i} did not come back as it was saved");
            }

            reference = described;
            return data;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException
            or NotSupportedException or ArgumentException or InvalidOperationException)
        {
            return SavedInFull(ex.Message);
        }
    }

    private byte[]? SavedInFull(string reason)
    {
        System.Diagnostics.Trace.TraceWarning($"{GetType().Name} is saved with its published weights: {reason}.");
        return null;
    }

    /// <summary>Opens what <see cref="TrySerializeTrainedPart"/> wrote.</summary>
    /// <param name="reference">What was saved with it.</param>
    /// <param name="configuredDirectory">Where the caller says the published files are now, if they do.</param>
    /// <param name="data">The network's bytes.</param>
    internal static NeuralNetworkBase<T> OpenTrainedPart(PublishedReference reference, string? configuredDirectory, byte[] data)
    {
        var places = PublishedNetwork<T>.PlacesOf(reference);
        string directory = reference.Locate(configuredDirectory is null ? places : new[] { configuredDirectory }.Concat(places));
        var published = PublishedNetwork<T>.Open(reference, directory);
        var origin = new PublishedOrigin(
            reference.ToSource(), directory, reference.Files.Select(file => file.Name).ToList(),
            PretrainedLoader<T>.EosTokenIdsIn(directory));
        if (reference.TokenizerFiles.Count > 0) origin.Tokenizer = PretrainedLoader<T>.TokenizerIn(directory);
        return OpenTrainedPart(reference, published, origin, data);
    }

    private static NeuralNetworkBase<T> OpenTrainedPart(
        PublishedReference reference, PublishedNetwork<T> published, PublishedOrigin origin, byte[] data)
    {
        // Not disposed after a failure: that would hand the shared weights back while other networks use them.
        var network = published.Copy();
        using (TrainedPartScope.Read(network, published, network._layers.ToArray<object>())) network.Deserialize(data);

        foreach (var layer in reference.Layers)
        {
            if (layer.Index < 0 || layer.Index >= network._layers.Count
                || PublishedReference.DigestOf(network._layers[layer.Index]) != layer.Sha256)
            {
                throw new InvalidDataException(
                    $"Layer {layer.Index} of {reference} does not have the values this result was trained with, although the "
                    + "files are the same. The library or the registered architecture reads them differently now.");
            }
        }

        network.PublishedOrigin = new PublishedOrigin(reference.ToSource(), origin.Directory, origin.Files, origin.EosTokenIds)
        {
            Tokenizer = origin.Tokenizer,
            Published = published,
        };
        network._keepsPublishedLayers = true;
        return network;
    }

    /// <summary>
    /// The layer that already holds the published values, when it is otherwise the saved one too. Its weights stay shared.
    /// </summary>
    /// <remarks>
    /// Shapes that depend on the inputs a layer has seen are not compared: like any layer of a freshly loaded network, the
    /// kept one finds them at its first input.
    /// </remarks>
    private static bool IsSavedLayer(
        LayerBase<T> held, string savedType, Dictionary<string, object>? metadata, ParameterLayoutNode? layout, Vector<T>? extras)
    {
        var type = held.GetType();
        if (savedType != DeserializationHelper.GetLayerTypeIdentity(type.IsGenericType ? type.GetGenericTypeDefinition() : type)) return false;

        var described = AiDotNet.Serialization.NestedLayerValues.Describe(held);
        if (described.Count != (metadata?.Count ?? 0)) return false;
        foreach (var entry in described)
        {
            if (metadata is null || !metadata.TryGetValue(entry.Key, out var saved)
                || !string.Equals(saved as string, entry.Value ?? string.Empty, StringComparison.Ordinal))
                return false;
        }

        var heldExtras = (held as ILayerSerializationExtras<T>)?.GetExtraParameters();
        if ((heldExtras?.Length ?? 0) != (extras?.Length ?? 0)) return false;
        for (int i = 0; heldExtras is not null && extras is not null && i < extras.Length; i++)
        {
            if (!EqualityComparer<T>.Default.Equals(heldExtras[i], extras[i])) return false;
        }

        if (layout is null) return false;
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true)) held.WriteParameterLayout(writer);
        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        return HasSameTensors(ParameterLayoutNode.Read(reader), layout);
    }

    private static bool HasSameTensors(ParameterLayoutNode held, ParameterLayoutNode saved)
        => held.OwnLength == saved.OwnLength
            && held.TensorShapes.Length == saved.TensorShapes.Length
            && held.TensorShapes.Zip(saved.TensorShapes, (a, b) => a.SequenceEqual(b)).All(same => same)
            && held.Buffers.Length == saved.Buffers.Length
            && held.Buffers.Zip(saved.Buffers, (a, b) => a.Name == b.Name && a.Shape.SequenceEqual(b.Shape)).All(same => same)
            && held.Children.Length == saved.Children.Length
            && held.Children.Zip(saved.Children, HasSameTensors).All(same => same);
}
