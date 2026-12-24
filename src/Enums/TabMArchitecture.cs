namespace AiDotNet.Enums;

/// <summary>How the members of a TabM ensemble share their weights.</summary>
/// <remarks>
/// <para>Gorishniy et al. 2024, "TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling".</para>
/// <para>
/// <b>For Beginners:</b> TabM trains many small networks at once and averages their answers. Sharing most weights makes that
/// almost as cheap as one network. Keep <see cref="BatchEnsemble"/> unless you want to compare.
/// </para>
/// </remarks>
public enum TabMArchitecture
{
    /// <summary>
    /// The members share the matrix of every layer. Each has its own scales for a layer's inputs and outputs, and its own bias.
    /// The authors call it <c>tabm</c>.
    /// </summary>
    BatchEnsemble,

    /// <summary>
    /// The members share all layers except the last. Each only scales the features in its own way first. Trains faster. The
    /// authors call it <c>tabm-mini</c>.
    /// </summary>
    Mini,

    /// <summary>The members share nothing. Slower and usually weaker. The authors call it <c>tabm-packed</c>.</summary>
    Packed,
}
