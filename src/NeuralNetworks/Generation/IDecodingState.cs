namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>
/// A decoder that has read a prompt and continues it, one token per row and step. Every row is a text of its own that
/// began with the same prompt.
/// </summary>
internal interface IDecodingState
{
    /// <summary>The scores (logits) of each row's next token; one row after <see cref="Restart"/>.</summary>
    IReadOnlyList<double[]> Logits { get; }

    /// <summary>Returns to the end of the prompt, with one row.</summary>
    void Restart();

    /// <summary>
    /// Replaces the rows: new row i is the old row <paramref name="sources"/>[i] followed by <paramref name="tokens"/>[i].
    /// A source may be named several times or not at all.
    /// </summary>
    void Advance(IReadOnlyList<int> sources, IReadOnlyList<int> tokens);
}
