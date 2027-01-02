using AiDotNet.Data.Loaders;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Data.Graph;

/// <summary>
/// Loads temporal graph datasets (timestamped interactions for dynamic link prediction).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Expects CSV/TSV interaction files:
/// <code>
/// {DataPath}/
///   interactions.csv   (source, target, timestamp, label, [features...])
///   node_features.csv  (optional: node_id, feature_1, ...)
/// </code>
/// Features are interaction features Tensor[N, NodeFeatureDim + EdgeFeatureDim].
/// Labels are interaction label Tensor[N, 1].
/// </para>
/// </remarks>
public class TemporalGraphDataLoader<T> : InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>>
{
    private readonly TemporalGraphDataLoaderOptions _options;
    private readonly string _dataPath;
    private int _sampleCount;

    /// <inheritdoc />
    public override string Name => "TemporalGraph";
    /// <inheritdoc />
    public override string Description => "Temporal graph dynamic link prediction";
    /// <inheritdoc />
    public override int TotalCount => _sampleCount;
    /// <inheritdoc />
    public override int FeatureCount => _options.NodeFeatureDimension + _options.EdgeFeatureDimension;
    /// <inheritdoc />
    public override int OutputDimension => 1;

    public TemporalGraphDataLoader(TemporalGraphDataLoaderOptions? options = null)
    {
        _options = options ?? new TemporalGraphDataLoaderOptions();
        _dataPath = _options.DataPath ?? DatasetDownloader.GetDefaultDataPath("temporal_graph");
    }

    /// <inheritdoc />
    protected override async Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        // Find interactions file
        string? interactionsFile = FindDataFile("interactions", "csv", "tsv", "txt");
        if (interactionsFile == null)
            throw new FileNotFoundException($"Temporal graph interactions file not found at {_dataPath}.");

        string[] lines = await FilePolyfill.ReadAllLinesAsync(interactionsFile, cancellationToken).ConfigureAwait(false);

        int nodeFeatDim = _options.NodeFeatureDimension;
        int edgeFeatDim = _options.EdgeFeatureDimension;
        int totalFeatDim = nodeFeatDim + edgeFeatDim;

        var interactions = new List<(int src, int dst, double timestamp, int label, double[] edgeFeats)>();

        foreach (string line in lines)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var parts = line.Split(new[] { ',', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 3) continue;

            // Skip header row
            if (!int.TryParse(parts[0].Trim(), out int src)) continue;
            if (!int.TryParse(parts[1].Trim(), out int dst)) continue;

            double.TryParse(parts.Length > 2 ? parts[2].Trim() : "0",
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double timestamp);

            int label = 0;
            if (parts.Length > 3)
                int.TryParse(parts[3].Trim(), out label);

            // Parse edge features
            var edgeFeats = new double[edgeFeatDim];
            for (int f = 0; f < edgeFeatDim && f + 4 < parts.Length; f++)
            {
                double.TryParse(parts[f + 4].Trim(),
                    System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out edgeFeats[f]);
            }

            interactions.Add((src, dst, timestamp, label, edgeFeats));

            if (_options.MaxSamples.HasValue && interactions.Count >= _options.MaxSamples.Value)
                break;
        }

        // Sort by timestamp for temporal ordering
        interactions.Sort((a, b) => a.timestamp.CompareTo(b.timestamp));

        // Optionally load node features
        var nodeFeatureMap = new Dictionary<int, double[]>();
        string? nodeFile = FindDataFile("node_features", "csv", "tsv", "txt");
        if (nodeFile != null)
        {
            string[] nodeLines = await FilePolyfill.ReadAllLinesAsync(nodeFile, cancellationToken).ConfigureAwait(false);
            foreach (string line in nodeLines)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var parts = line.Split(new[] { ',', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length < 2 || !int.TryParse(parts[0].Trim(), out int nodeId)) continue;

                var feats = new double[nodeFeatDim];
                for (int f = 0; f < nodeFeatDim && f + 1 < parts.Length; f++)
                {
                    double.TryParse(parts[f + 1].Trim(),
                        System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture, out feats[f]);
                }
                nodeFeatureMap[nodeId] = feats;
            }
        }

        int totalSamples = interactions.Count;
        _sampleCount = totalSamples;
        var featuresData = new T[totalSamples * totalFeatDim];
        var labelsData = new int[totalSamples];

        // Hash embedding for unknown nodes: sin((node + 1) * (f + 1)), f = 0 .. halfNode - 1, for every
        // distinct unknown node at once as one engine outer product; rows are then copied out. It is formed
        // in double and cast to T once, like the scalar Math.Sin: in half precision the product overflows to
        // infinity (and sin to NaN) and node ids above 2048 are not exact.
        int halfNodeDim = nodeFeatDim / 2;
        var hashRow = new Dictionary<int, int>();
        var hashNodes = new List<int>();
        foreach (var interaction in interactions)
        {
            foreach (int node in new[] { interaction.src, interaction.dst })
            {
                if (!nodeFeatureMap.ContainsKey(node) && !hashRow.ContainsKey(node))
                {
                    hashRow[node] = hashNodes.Count;
                    hashNodes.Add(node + 1);
                }
            }
        }

        var hashEmbeddings = HashEmbeddings(hashNodes.ToArray(), halfNodeDim);

        // Bulk-convert loaded node features and edge features to T once outside the sample loop.
        var nodeFeatureDataMap = new Dictionary<int, T[]>(nodeFeatureMap.Count);
        if (nodeFeatureMap.Count > 0 && halfNodeDim > 0)
        {
            var nodeIds = new int[nodeFeatureMap.Count];
            var allNodeRaw = new double[nodeFeatureMap.Count * halfNodeDim];
            int idx = 0;
            foreach (var kvp in nodeFeatureMap)
            {
                nodeIds[idx] = kvp.Key;
                int copyLen = Math.Min(halfNodeDim, kvp.Value.Length);
                Array.Copy(kvp.Value, 0, allNodeRaw, idx * halfNodeDim, copyLen);
                idx++;
            }

            using var allNodeCast = AiDotNetEngine.Current.TensorCast<double, T>(
                new Tensor<double>(allNodeRaw, new[] { nodeFeatureMap.Count * halfNodeDim }));
            var allNodeData = allNodeCast.ToArray();
            for (int n = 0; n < nodeIds.Length; n++)
            {
                var row = new T[halfNodeDim];
                Array.Copy(allNodeData, n * halfNodeDim, row, 0, halfNodeDim);
                nodeFeatureDataMap[nodeIds[n]] = row;
            }
        }

        T[] edgeFeaturesAll = Array.Empty<T>();
        if (totalSamples > 0 && edgeFeatDim > 0)
        {
            var edgeRaw = new double[totalSamples * edgeFeatDim];
            for (int i = 0; i < totalSamples; i++)
            {
                Array.Copy(interactions[i].edgeFeats, 0, edgeRaw, i * edgeFeatDim, edgeFeatDim);
            }

            using var edgeCast = AiDotNetEngine.Current.TensorCast<double, T>(
                new Tensor<double>(edgeRaw, new[] { totalSamples * edgeFeatDim }));
            edgeFeaturesAll = edgeCast.ToArray();
        }

        for (int i = 0; i < totalSamples; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var (src, dst, _, label, _) = interactions[i];

            int featOff = i * totalFeatDim;

            // Node features: concatenate source and destination (split dim evenly)
            int halfNode = nodeFeatDim / 2;
            if (halfNode > 0)
            {
                if (nodeFeatureDataMap.TryGetValue(src, out var srcFeats))
                {
                    Array.Copy(srcFeats, 0, featuresData, featOff, halfNode);
                }
                else
                {
                    // Simple hash embedding for unknown nodes
                    Array.Copy(hashEmbeddings, hashRow[src] * halfNode, featuresData, featOff, halfNode);
                }

                if (nodeFeatureDataMap.TryGetValue(dst, out var dstFeats))
                {
                    Array.Copy(dstFeats, 0, featuresData, featOff + halfNode, halfNode);
                }
                else
                {
                    Array.Copy(hashEmbeddings, hashRow[dst] * halfNode, featuresData, featOff + halfNode, halfNode);
                }
            }

            // Edge features
            if (edgeFeatDim > 0)
            {
                Array.Copy(edgeFeaturesAll, i * edgeFeatDim, featuresData, featOff + nodeFeatDim, edgeFeatDim);
            }

            labelsData[i] = label;
        }

        LoadedFeatures = new Tensor<T>(featuresData, new[] { totalSamples, totalFeatDim });
        LoadedLabels = new Tensor<int>(labelsData, new[] { totalSamples, 1 }).Cast<T>();
        InitializeIndices(totalSamples);
    }

    private string? FindDataFile(string baseName, params string[] extensions)
    {
        foreach (var ext in extensions)
        {
            string path = Path.Combine(_dataPath, $"{baseName}.{ext}");
            if (File.Exists(path)) return path;
        }

        if (Directory.Exists(_dataPath))
        {
            var files = Directory.GetFiles(_dataPath, $"*{baseName}*");
            if (files.Length > 0) return files[0];
        }

        return null;
    }

    /// <inheritdoc />
    protected override void UnloadDataCore()
    {
        LoadedFeatures = default; LoadedLabels = default; Indices = null; _sampleCount = 0;
    }

    /// <inheritdoc />
    protected override (Tensor<T> Features, Tensor<T> Labels) ExtractBatch(int[] indices)
    {
        var features = LoadedFeatures ?? throw new InvalidOperationException("Features not loaded.");
        var labels = LoadedLabels ?? throw new InvalidOperationException("Labels not loaded.");
        // Clone the shape arrays — see KittiDataLoader.ExtractBatch for the
        // SplitsData regression this avoids.
        var nfs = (int[])features._shape.Clone(); nfs[0] = indices.Length;
        var nls = (int[])labels._shape.Clone(); nls[0] = indices.Length;
        var bf = new Tensor<T>(nfs);
        var bl = new Tensor<T>(nls);
        for (int i = 0; i < indices.Length; i++)
        {
            TensorCopyHelper.CopySample(features, bf, indices[i], i);
            TensorCopyHelper.CopySample(labels, bl, indices[i], i);
        }
        return (bf, bl);
    }

    /// <inheritdoc />
    public override (IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Train,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Validation,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Test) Split(
        double trainRatio = 0.7, double validationRatio = 0.15, int? seed = null)
    {
        EnsureLoaded();
        ValidateSplitRatios(trainRatio, validationRatio);
        var (trainSize, valSize, _) = ComputeSplitSizes(_sampleCount, trainRatio, validationRatio);
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        var shuffled = Enumerable.Range(0, _sampleCount).OrderBy(_ => random.Next()).ToArray();
        return (
            CreateSplit(shuffled.Take(trainSize).ToArray()),
            CreateSplit(shuffled.Skip(trainSize).Take(valSize).ToArray()),
            CreateSplit(shuffled.Skip(trainSize + valSize).ToArray())
        );
    }

    private InMemoryDataLoader<T, Tensor<T>, Tensor<T>> CreateSplit(int[] indices)
    {
        var (bf, bl) = ExtractBatch(indices);
        return new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(bf, bl);
    }

    /// <summary>
    /// Row-major <c>[nodes, halfNodeDim]</c> table of <c>sin(node * (f + 1))</c> for the given (already
    /// one-based) node values, formed in double and cast to <typeparamref name="T"/> once.
    /// </summary>
    internal static T[] HashEmbeddings(int[] nodesPlusOne, int halfNodeDim)
    {
        if (halfNodeDim <= 0 || nodesPlusOne.Length == 0) return new T[0];

        var engine = AiDotNetEngine.Current;
        var ramp = new Tensor<int>(Enumerable.Range(1, halfNodeDim).ToArray(), new[] { halfNodeDim }).Cast<double>();
        var nodes = new Tensor<int>(nodesPlusOne, new[] { nodesPlusOne.Length }).Cast<double>();
        return engine.TensorSin(engine.TensorOuter(nodes, ramp)).Cast<T>().Contiguous().AsSpan().ToArray();
    }
}
