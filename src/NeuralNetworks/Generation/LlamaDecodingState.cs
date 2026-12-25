using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>
/// A <see cref="LlamaNetwork{T}"/> that writes after a prompt given as embeddings, so the prompt can mix text with image or
/// audio features. The prompt is read once; every row and every restart reuses its keys and values.
/// </summary>
internal sealed class LlamaDecodingState<T> : IDecodingState
{
    private readonly LlamaNetwork<T> _network;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _nextPosition;
    private readonly bool _keepHidden;
    private readonly LlamaCache<T> _promptCache;
    private readonly double[] _promptLogits;
    private readonly Tensor<T>? _promptHidden;
    private readonly List<Tensor<T>> _hidden = new();
    private LlamaCache<T> _cache;
    private int _written;

    /// <param name="network">The decoder, with a token table and a head.</param>
    /// <param name="engine">The engine its layers run on.</param>
    /// <param name="prompt">The prompt's embeddings <c>[1, length, hidden]</c>.</param>
    /// <param name="positionIds">Their rotary positions <c>[1, length]</c>; null counts from 0.</param>
    /// <param name="nextPosition">The position of the first written token; null follows the prompt's length.</param>
    /// <param name="axisPositions">The prompt's positions <c>[3, 1, length]</c> in time, height and width, for a decoder with
    /// <see cref="LlamaConfiguration.RotarySections"/>; null for text alone.</param>
    /// <param name="keepHidden">Whether to keep the hidden states for <see cref="HiddenStates"/>.</param>
    public LlamaDecodingState(LlamaNetwork<T> network, IEngine engine, Tensor<T> prompt, int[,]? positionIds = null,
        int? nextPosition = null, bool keepHidden = false, int[,,]? axisPositions = null)
    {
        if (prompt.Rank != 3 || prompt.Shape[0] != 1 || prompt.Shape[1] == 0)
            throw new ArgumentException($"The prompt must be [1, length, hidden]; got [{string.Join(", ", prompt.Shape.ToArray())}].", nameof(prompt));
        _network = network;
        _constructionEngine = engine;
        _nextPosition = nextPosition ?? prompt.Shape[1];
        _keepHidden = keepHidden;
        _promptCache = new LlamaCache<T>();
        using (new NoGradScope<T>())
        {
            var (hidden, logits) = network.Forward(prompt, attentionMask: null, positionIds, _promptCache, lastLogitsOnly: true, axisPositions: axisPositions);
            _promptLogits = Rows(logits)[0];
            if (keepHidden) _promptHidden = Last(hidden);
        }
        _cache = _promptCache;
        Logits = Array.Empty<double[]>();
        Restart();
    }

    /// <inheritdoc/>
    public IReadOnlyList<double[]> Logits { get; private set; }

    /// <inheritdoc/>
    public void Restart()
    {
        _cache = _promptCache;
        _written = 0;
        Logits = new[] { _promptLogits };
        _hidden.Clear();
        if (_promptHidden is not null) _hidden.Add(_promptHidden);
    }

    /// <inheritdoc/>
    public void Advance(IReadOnlyList<int> sources, IReadOnlyList<int> tokens)
    {
        int rows = sources.Count;
        using var _ = new NoGradScope<T>();
        // Always a copy of the list: the forward pass replaces its entries, and the prompt's must stay.
        var cache = new LlamaCache<T> { Length = _cache.Length };
        bool same = rows == Logits.Count && sources.Select((source, i) => source == i).All(unchanged => unchanged);
        var index = same ? null : new Tensor<int>(sources.ToArray(), new[] { rows });
        foreach (var layer in _cache.Layers)
            cache.Layers.Add(layer is { } held && index is not null
                ? (_engine.TensorIndexSelect(held.Keys, index, 0), _engine.TensorIndexSelect(held.Values, index, 0))
                : layer);
        var ids = new int[rows, 1];
        var positions = new int[rows, 1];
        for (int row = 0; row < rows; row++)
        {
            ids[row, 0] = tokens[row];
            positions[row, 0] = _nextPosition + _written;
        }
        var (hidden, logits) = _network.Forward(_network.Embed(ids), attentionMask: null, positions, cache, lastLogitsOnly: true);
        _cache = cache;
        _written++;
        Logits = Rows(logits);
        if (_keepHidden) _hidden.Add(Last(hidden));
    }

    /// <summary>
    /// The decoder's normalized hidden state <c>[tokens, hidden]</c> behind each token of a sequence just written: row i is
    /// the state that token i was chosen from. The state after reading token i is row i + 1.
    /// </summary>
    public Tensor<T> HiddenStates(GeneratedSequence sequence)
    {
        if (!_keepHidden) throw new InvalidOperationException("The hidden states were not kept.");
        using var _ = new NoGradScope<T>();
        return _engine.TensorConcatenate(sequence.Rows.Select((row, step) => _engine.TensorNarrow(_hidden[step], 0, row, 1)).ToArray(), 0);
    }

    private Tensor<T> Last(Tensor<T> hidden) =>
        _engine.Reshape(_engine.TensorNarrow(hidden, 1, hidden.Shape[1] - 1, 1), new[] { hidden.Shape[0], hidden.Shape[2] });

    private static double[][] Rows(Tensor<T>? logits)
    {
        if (logits is null) throw new InvalidOperationException("The decoder has no language-model head, so it cannot write text.");
        int rows = logits.Shape[0], vocabulary = logits.Shape[2];
        var values = logits.Cast<double>().ToArray();
        var split = new double[rows][];
        for (int row = 0; row < rows; row++)
        {
            split[row] = new double[vocabulary];
            Array.Copy(values, row * vocabulary, split[row], 0, vocabulary);
        }
        return split;
    }
}
