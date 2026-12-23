using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>
/// A T5 that writes about what its encoder read. The encoder runs once; every row and every restart reuses what the decoder reads
/// of it.
/// </summary>
internal sealed class T5DecodingState<T> : IDecodingState
{
    private readonly T5Seq2Seq<T> _network;
    private readonly IEngine _engine;
    private readonly List<(Tensor<T> Keys, Tensor<T> Values)> _memory, _firstPast = new();
    private readonly double[][] _firstLogits;
    private List<(Tensor<T> Keys, Tensor<T> Values)> _past;
    private int _written;

    /// <param name="network">The encoder and decoder.</param>
    /// <param name="engine">The engine their layers run on.</param>
    /// <param name="states">What the encoder made of the prompt, <c>[length, ModelDim]</c>.</param>
    public T5DecodingState(T5Seq2Seq<T> network, IEngine engine, Tensor<T> states)
    {
        _network = network;
        _engine = engine;
        using (new NoGradScope<T>())
        {
            _memory = network.MemoryKeysAndValues(states);
            _firstLogits = Rows(network.DecodeNext(new[] { network.Configuration.DecoderStartTokenId }, 0, _firstPast, _memory));
        }
        _past = _firstPast;
        Logits = Array.Empty<double[]>();
        Restart();
    }

    /// <inheritdoc/>
    public IReadOnlyList<double[]> Logits { get; private set; }

    /// <inheritdoc/>
    public void Restart()
    {
        _past = _firstPast;
        _written = 0;
        Logits = _firstLogits;
    }

    /// <inheritdoc/>
    public void Advance(IReadOnlyList<int> sources, IReadOnlyList<int> tokens)
    {
        using var _ = new NoGradScope<T>();
        bool same = sources.Count == Logits.Count && sources.Select((source, i) => source == i).All(unchanged => unchanged);
        var index = new Tensor<int>(sources.ToArray(), new[] { sources.Count });
        // Always a copy of the list: decoding replaces its entries, and the first token's must stay.
        var past = _past.Select(held => same ? held
            : (_engine.TensorIndexSelect(held.Keys, index, 0), _engine.TensorIndexSelect(held.Values, index, 0))).ToList();
        Logits = Rows(_network.DecodeNext(tokens, ++_written, past, _memory));
        _past = past;
    }

    private static double[][] Rows(Tensor<T> logits)
    {
        int vocabulary = logits.Shape[1];
        var values = logits.Cast<double>().ToArray();
        return Enumerable.Range(0, logits.Shape[0]).Select(row => values.AsSpan(row * vocabulary, vocabulary).ToArray()).ToArray();
    }
}
