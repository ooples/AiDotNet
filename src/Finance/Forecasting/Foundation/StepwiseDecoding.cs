using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The keys and values an attention layer has computed so far, so that decoding the next position does not compute the
/// earlier ones again. One instance serves one layer in one forecast.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class AttentionCache<T>
{
    private Tensor<T>? _keys;
    private Tensor<T>? _values;

    /// <summary>The number of positions held.</summary>
    public int Length => _keys is null ? 0 : _keys.Shape[1];

    /// <summary>Keys of all positions, <c>[batch * heads, length, headDimension]</c>.</summary>
    public Tensor<T> Keys => _keys ?? throw new InvalidOperationException("The attention cache is empty.");

    /// <summary>Values of all positions, in the shape of <see cref="Keys"/>.</summary>
    public Tensor<T> Values => _values ?? throw new InvalidOperationException("The attention cache is empty.");

    /// <summary>Adds the keys and values of the positions that follow.</summary>
    public void Append(Tensor<T> keys, Tensor<T> values)
    {
        var engine = AiDotNetEngine.Current;
        _keys = _keys is null ? keys : engine.TensorConcatenate(new[] { _keys, keys }, 1);
        _values = _values is null ? values : engine.TensorConcatenate(new[] { _values, values }, 1);
    }

    /// <summary>Turns every series' entries into <paramref name="copies"/> adjacent copies, one per sampled path.</summary>
    public void Repeat(int batch, int copies)
    {
        if (copies == 1 || _keys is null || _values is null) return;
        _keys = Repeat(_keys, batch, copies);
        _values = Repeat(_values, batch, copies);
    }

    private static Tensor<T> Repeat(Tensor<T> rows, int batch, int copies)
    {
        var engine = AiDotNetEngine.Current;
        var tiled = engine.TensorTile(engine.Reshape(rows, new[] { batch, 1, rows.Length / batch }), new[] { 1, copies, 1 });
        return engine.Reshape(tiled, new[] { rows.Shape[0] * copies, rows.Shape[1], rows.Shape[2] });
    }
}

/// <summary>
/// Runs a stack of rotary decoder blocks step by step, with a cache per block for as long as <see cref="StepWindow"/> lets
/// one step continue another.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class RotaryDecodeSession<T>
{
    private readonly RotaryDecoderBlockLayer<T>[] _blocks;
    private readonly int _capacity;
    private RotaryTables<T>? _tables;
    private AttentionCache<T>[] _caches = Array.Empty<AttentionCache<T>>();

    /// <param name="blocks">The blocks, in order.</param>
    /// <param name="capacity">The most positions a window can hold in this forecast.</param>
    public RotaryDecodeSession(IEnumerable<RotaryDecoderBlockLayer<T>> blocks, int capacity)
    {
        _blocks = blocks.ToArray();
        _capacity = capacity;
    }

    /// <summary>
    /// The blocks' output for <paramref name="hidden"/>: the one new position when the window continues, and the whole window
    /// otherwise.
    /// </summary>
    public Tensor<T> Run(Tensor<T> hidden, StepWindow window)
    {
        if (!window.Continues)
        {
            _caches = window.NextContinues ? _blocks.Select(_ => new AttentionCache<T>()).ToArray() : Array.Empty<AttentionCache<T>>();
            if (_caches.Length == 0)
            {
                foreach (var block in _blocks) hidden = block.Forward(hidden);
                return hidden;
            }
        }

        if (_caches.Length != _blocks.Length || _blocks.Length == 0)
            throw new InvalidOperationException("The decoding window continues, but no step before it filled the caches.");
        var tables = _tables ??= RotaryTables<T>.Build(_capacity, _blocks[0].HeadDimension);
        for (int i = 0; i < _blocks.Length; i++) hidden = _blocks[i].Continue(hidden, tables, _caches[i]);
        return hidden;
    }

    /// <summary>Gives every sampled path its own copy of its series' cache.</summary>
    public void Repeat(int batch, int copies)
    {
        foreach (var cache in _caches) cache.Repeat(batch, copies);
    }
}
