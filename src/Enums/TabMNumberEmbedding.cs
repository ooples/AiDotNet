namespace AiDotNet.Enums;

/// <summary>What TabM turns each numeric column into before the first layer.</summary>
/// <remarks>
/// <para>
/// Gorishniy et al. 2022, "On Embeddings for Numerical Features in Tabular Deep Learning", as in the authors'
/// <c>rtdl_num_embeddings</c> package.
/// </para>
/// <para>
/// <b>For Beginners:</b> A network treats a single number in a very simple way. Turning it into several numbers first often
/// makes the predictions better. The authors usually get the best results with <see cref="PiecewiseLinear"/> or
/// <see cref="Periodic"/>.
/// </para>
/// </remarks>
public enum TabMNumberEmbedding
{
    /// <summary>The numbers enter the network as they are.</summary>
    None,

    /// <summary>A linear layer of its own for each column, then ReLU.</summary>
    LinearReLU,

    /// <summary>Cosines and sines with trained frequencies, a linear layer for each column, then ReLU.</summary>
    Periodic,

    /// <summary>
    /// A linear layer for each column, plus a trained line that bends at the column's quantiles. The quantiles come from the
    /// training table.
    /// </summary>
    PiecewiseLinear,
}
