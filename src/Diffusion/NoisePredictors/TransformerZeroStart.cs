namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The layers of a diffusion transformer whose weights and biases start at zero.
/// </summary>
/// <remarks>
/// <para>
/// A diffusion transformer trains better when each block starts as the identity function (Peebles and Xie, "Scalable
/// Diffusion Models with Transformers", Sec. 3.2, adaLN-Zero). A block does that when everything it adds to its input is
/// multiplied by a gate of zero, and the gates are part of the output of the block's modulation layer.
/// </para>
/// <para>
/// Architectures that share a network don't all share this choice, so each one names its own set.
/// </para>
/// <para>
/// A model whose official code sets start values follows that code. Where only this library's shared network has a
/// cross-attention without a gate, its output starts at zero too if the official block starts as the identity. Models
/// without such code keep the start described for DiT, which is an assumption.
/// </para>
/// </remarks>
[Flags]
internal enum TransformerZeroStart
{
    /// <summary>Every layer starts with its usual random weights.</summary>
    None = 0,

    /// <summary>The layer in each block that regresses shift, scale and gate from the conditioning vector.</summary>
    BlockModulation = 1,

    /// <summary>
    /// The output projection of each block's cross-attention. That branch has no gate, so a block with cross-attention
    /// only starts as the identity when this projection is zero too.
    /// </summary>
    CrossAttentionOutput = 2,

    /// <summary>The layer that regresses shift and scale for the normalization after the last block.</summary>
    FinalModulation = 4,

    /// <summary>The last linear layer, which turns each token into the predicted patch.</summary>
    OutputProjection = 8,

    /// <summary>The second linear layer of each block's feed-forward network.</summary>
    FeedForwardOutput = 16,

    /// <summary>
    /// The start described for DiT: every block is the identity and the final linear layer is zero (Sec. 3.2 and 4).
    /// The paper's adaLN-Zero block has no cross-attention; zeroing that projection keeps its identity property in the
    /// text-conditioned network. The paper names no special start for the final modulation, so it isn't included.
    /// </summary>
    IdentityBlocksAndZeroOutput = BlockModulation | CrossAttentionOutput | OutputProjection
}
