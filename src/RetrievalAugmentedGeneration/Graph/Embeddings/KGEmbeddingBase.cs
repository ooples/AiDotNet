using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.RetrievalAugmentedGeneration.Graph.Embeddings;

/// <summary>
/// Abstract base class for knowledge graph embedding models providing shared training infrastructure.
/// </summary>
/// <typeparam name="T">The numeric type used for embedding calculations.</typeparam>
/// <remarks>
/// <para>
/// This base class implements the common training loop with mini-batch SGD and negative sampling.
/// Subclasses only need to implement scoring, gradient computation, and post-epoch normalization.
/// </para>
/// <para><b>For Beginners:</b> This class handles the "plumbing" of training:
/// 1. Builds entity/relation vocabularies from the graph
/// 2. Initializes random embedding vectors
/// 3. For each epoch, shuffles triples into mini-batches
/// 4. For each positive triple, generates corrupted (negative) triples
/// 5. Computes loss and gradients, then updates embeddings via SGD
/// 6. Subclasses define how to score triples and compute gradients
/// </para>
/// </remarks>
public abstract class KGEmbeddingBase<T> : IKnowledgeGraphEmbedding<T>
{
    private protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private protected static IEngine Engine => AiDotNetEngine.Current;

    private protected T[][] _entityEmbeddings = [];
    private protected T[][] _relationEmbeddings = [];
    private protected Dictionary<string, int> _entityIndex = [];
    private protected Dictionary<string, int> _relationIndex = [];
    private protected string[] _entityIds = [];

    private int _embeddingDimension;

    /// <inheritdoc />
    public bool IsTrained { get; private protected set; }

    /// <inheritdoc />
    public abstract bool IsDistanceBased { get; }

    /// <inheritdoc />
    public int EmbeddingDimension => _embeddingDimension;

    /// <inheritdoc />
    public KGEmbeddingTrainingResult Train(KnowledgeGraph<T> graph, KGEmbeddingOptions? options = null)
    {
        if (graph == null) throw new ArgumentNullException(nameof(graph));

        var opts = options ?? new KGEmbeddingOptions();
        _embeddingDimension = opts.GetEffectiveEmbeddingDimension();

        var stopwatch = Stopwatch.StartNew();

        // Build vocabularies
        var triples = BuildVocabularyAndTriples(graph);
        if (triples.Count == 0)
            throw new InvalidOperationException("Knowledge graph contains no edges to train on.");

        var rng = opts.GetEffectiveSeed() is int seedVal
            ? RandomHelper.CreateSeededRandom(seedVal)
            : RandomHelper.CreateSecureRandom();

        // Initialize embeddings
        InitializeEmbeddings(rng);
        OnInitialize(opts, rng, graph);

        // Training loop
        var epochs = opts.GetEffectiveEpochs();
        var batchSize = opts.GetEffectiveBatchSize();
        var lr = opts.GetEffectiveLearningRate();
        var negSamples = opts.GetEffectiveNegativeSamples();
        var l2Reg = opts.GetEffectiveL2Regularization();
        var epochLosses = new List<double>(epochs);

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            Shuffle(triples, rng);
            double epochLoss = 0.0;
            int batchCount = 0;

            for (int batchStart = 0; batchStart < triples.Count; batchStart += batchSize)
            {
                int batchEnd = Math.Min(batchStart + batchSize, triples.Count);
                double batchLoss = 0.0;
                OnBatchStart();

                for (int i = batchStart; i < batchEnd; i++)
                {
                    var (h, r, t) = triples[i];

                    for (int n = 0; n < negSamples; n++)
                    {
                        // Corrupt head or tail uniformly
                        int nh, nt;
                        if (rng.NextDouble() < 0.5)
                        {
                            nh = rng.Next(_entityEmbeddings.Length);
                            nt = t;
                        }
                        else
                        {
                            nh = h;
                            nt = rng.Next(_entityEmbeddings.Length);
                        }

                        batchLoss += ComputeLossAndUpdateGradients(h, r, t, nh, nt, lr, opts);
                    }
                }

                // Apply L2 regularization if configured
                if (l2Reg > 0.0)
                {
                    ApplyL2Regularization(lr, l2Reg);
                }

                batchCount++;
                epochLoss += batchLoss;
            }

            OnPostEpoch(epoch);
            epochLosses.Add(batchCount > 0 ? epochLoss / ((double)triples.Count * negSamples) : 0.0);
        }

        IsTrained = true;
        stopwatch.Stop();

        return new KGEmbeddingTrainingResult
        {
            EpochLosses = epochLosses,
            TotalEpochs = epochs,
            EntityCount = _entityEmbeddings.Length,
            RelationCount = _relationEmbeddings.Length,
            TripleCount = triples.Count,
            TrainingDuration = stopwatch.Elapsed
        };
    }

    /// <inheritdoc />
    public T[]? GetEntityEmbedding(string entityId)
    {
        if (!IsTrained || !_entityIndex.TryGetValue(entityId, out var idx))
            return null;
        int size = GetEntityEmbeddingSize();
        var copy = new T[size];
        Array.Copy(_entityEmbeddings[idx], copy, size);
        return copy;
    }

    /// <inheritdoc />
    public T[]? GetRelationEmbedding(string relationType)
    {
        if (!IsTrained || !_relationIndex.TryGetValue(relationType, out var idx))
            return null;
        int size = GetRelationEmbeddingSize();
        var copy = new T[size];
        Array.Copy(_relationEmbeddings[idx], copy, size);
        return copy;
    }

    /// <inheritdoc />
    public T ScoreTriple(string headId, string relationType, string tailId)
    {
        if (!IsTrained)
            throw new InvalidOperationException("Model must be trained before scoring triples.");

        if (!_entityIndex.TryGetValue(headId, out var h) ||
            !_relationIndex.TryGetValue(relationType, out var r) ||
            !_entityIndex.TryGetValue(tailId, out var t))
        {
            // Distance-based: higher = worse, so return MaxValue
            // Semantic: lower = worse, so return MinValue
            return NumOps.FromDouble(IsDistanceBased ? double.MaxValue : double.MinValue);
        }

        return ScoreTripleInternal(h, r, t);
    }

    /// <summary>
    /// Gets the size of entity embedding vectors. Override for models that use different sizes (e.g., complex-valued with real+imaginary parts).
    /// </summary>
    private protected virtual int GetEntityEmbeddingSize() => _embeddingDimension;

    /// <summary>
    /// Gets the size of relation embedding vectors. Override for models that use different sizes (e.g., complex-valued).
    /// </summary>
    private protected virtual int GetRelationEmbeddingSize() => _embeddingDimension;

    /// <summary>
    /// Called after embedding arrays are allocated but before the training loop begins.
    /// Subclasses can initialize additional arrays or perform model-specific setup.
    /// The graph is provided so models can extract metadata (e.g., temporal ranges).
    /// </summary>
    private protected virtual void OnInitialize(KGEmbeddingOptions options, Random rng, KnowledgeGraph<T> graph) { }

    /// <summary>
    /// Called after each epoch. Subclasses can perform normalization (e.g., TransE normalizes entities to unit ball).
    /// </summary>
    private protected virtual void OnPostEpoch(int epoch) { }

    /// <summary>
    /// Called before each mini-batch is processed (Bordes et al. 2013, Algorithm 1 renormalizes entities here).
    /// </summary>
    private protected virtual void OnBatchStart() { }

    /// <summary>Views an embedding row as a vector without copying.</summary>
    private protected static Vector<T> Row(T[] values) => Vector<T>.Wrap(values);

    /// <summary>Views <paramref name="length"/> entries of an embedding row starting at <paramref name="offset"/>.</summary>
    private protected static Vector<T> Row(T[] values, int offset, int length) => Vector<T>.Wrap(values, offset, length);

    /// <summary>Writes <paramref name="value"/> into <paramref name="target"/> starting at <paramref name="offset"/>.</summary>
    private protected static void Store(Vector<T> value, T[] target, int offset = 0)
        => value.AsSpan().CopyTo(target.AsSpan(offset, value.Length));

    /// <summary>target += delta, reading the row's current contents (so aliased rows accumulate).</summary>
    private protected static void AddTo(T[] target, Vector<T> delta, int offset = 0)
        => Store(Engine.Add(Row(target, offset, delta.Length), delta), target, offset);

    /// <summary>target -= delta, reading the row's current contents (so aliased rows accumulate).</summary>
    private protected static void SubtractFrom(T[] target, Vector<T> delta, int offset = 0)
        => Store(Engine.Subtract(Row(target, offset, delta.Length), delta), target, offset);

    /// <summary>diff / ||diff||, or the zero vector when the norm is zero (the L2 norm's subgradient at 0).</summary>
    private protected static Vector<T> UnitDirection(Vector<T> diff, T norm)
        => NumOps.GreaterThan(norm, NumOps.Zero) ? Engine.Divide(diff, norm) : new Vector<T>(diff.Length);

    /// <summary>
    /// Computes the score for a triple given entity/relation indices.
    /// </summary>
    private protected abstract T ScoreTripleInternal(int headIdx, int relationIdx, int tailIdx);

    /// <summary>
    /// Computes loss for a positive triple vs. a negative triple and applies gradient updates in-place.
    /// Returns the loss contribution.
    /// </summary>
    private protected abstract double ComputeLossAndUpdateGradients(
        int posHead, int relation, int posTail,
        int negHead, int negTail,
        double learningRate, KGEmbeddingOptions options);

    // --- Shared helpers ---

    /// <summary>
    /// Loads fixed embeddings (entities named "e0", "e1", ..., relations "r0", ...) so a single scoring or
    /// SGD step can be checked against the paper's formulas.
    /// </summary>
    internal void LoadEmbeddings(T[][] entities, T[][] relations, int embeddingDimension)
    {
        _embeddingDimension = embeddingDimension;
        _entityEmbeddings = entities;
        _relationEmbeddings = relations;
        _entityIds = Enumerable.Range(0, entities.Length).Select(i => "e" + i).ToArray();
        _entityIndex = Enumerable.Range(0, entities.Length).ToDictionary(i => "e" + i, i => i);
        _relationIndex = Enumerable.Range(0, relations.Length).ToDictionary(i => "r" + i, i => i);
        IsTrained = true;
    }

    /// <summary>Runs one loss / SGD step on a positive and a corrupted triple of the loaded embeddings.</summary>
    internal double TrainingStep(int posHead, int relation, int posTail, int negHead, int negTail,
        double learningRate, KGEmbeddingOptions options)
        => ComputeLossAndUpdateGradients(posHead, relation, posTail, negHead, negTail, learningRate, options);

    private List<(int head, int relation, int tail)> BuildVocabularyAndTriples(KnowledgeGraph<T> graph)
    {
        _entityIndex = [];
        _relationIndex = [];
        var triples = new List<(int, int, int)>();

        foreach (var node in graph.GetAllNodes())
        {
            if (!_entityIndex.ContainsKey(node.Id))
                _entityIndex[node.Id] = _entityIndex.Count;
        }

        foreach (var edge in graph.GetAllEdges())
        {
            if (!_entityIndex.ContainsKey(edge.SourceId))
                _entityIndex[edge.SourceId] = _entityIndex.Count;
            if (!_entityIndex.ContainsKey(edge.TargetId))
                _entityIndex[edge.TargetId] = _entityIndex.Count;
            if (!_relationIndex.ContainsKey(edge.RelationType))
                _relationIndex[edge.RelationType] = _relationIndex.Count;

            triples.Add((_entityIndex[edge.SourceId], _relationIndex[edge.RelationType], _entityIndex[edge.TargetId]));
        }

        _entityIds = new string[_entityIndex.Count];
        foreach (var kvp in _entityIndex)
            _entityIds[kvp.Value] = kvp.Key;

        return triples;
    }

    private void InitializeEmbeddings(Random rng)
    {
        int entityCount = _entityIndex.Count;
        int relationCount = _relationIndex.Count;
        int entDim = GetEntityEmbeddingSize();
        int relDim = GetRelationEmbeddingSize();

        double scale = 6.0 / Math.Sqrt(_embeddingDimension);

        _entityEmbeddings = new T[entityCount][];
        for (int i = 0; i < entityCount; i++)
        {
            var values = new double[entDim];
            for (int d = 0; d < entDim; d++)
            {
                values[d] = (rng.NextDouble() * 2.0 - 1.0) * scale;
            }
            _entityEmbeddings[i] = ConversionsHelper.FromDoubles<T>(values);
            NormalizeL2(_entityEmbeddings[i]);
        }

        _relationEmbeddings = new T[relationCount][];
        for (int i = 0; i < relationCount; i++)
        {
            var values = new double[relDim];
            for (int d = 0; d < relDim; d++)
            {
                values[d] = (rng.NextDouble() * 2.0 - 1.0) * scale;
            }
            _relationEmbeddings[i] = ConversionsHelper.FromDoubles<T>(values);
        }
    }

    private protected static void NormalizeL2(T[] vector)
    {
        var vec = Row(vector);
        T norm = Engine.Norm(vec);
        if (!NumOps.GreaterThan(norm, NumOps.Zero)) return;

        Store(Engine.Divide(vec, norm), vector);
    }

    private void ApplyL2Regularization(double learningRate, double l2Reg)
    {
        double factor = 1.0 - learningRate * l2Reg;
        T scaleFactor = NumOps.FromDouble(factor);

        foreach (var emb in _entityEmbeddings)
        {
            Store(Engine.Multiply(Row(emb), scaleFactor), emb);
        }

        foreach (var emb in _relationEmbeddings)
        {
            Store(Engine.Multiply(Row(emb), scaleFactor), emb);
        }
    }

    private static void Shuffle<TItem>(List<TItem> list, Random rng)
    {
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }
}
