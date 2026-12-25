namespace AiDotNet.Enums;

/// <summary>
/// The activation of the feed-forward part of a tabular transformer block.
/// </summary>
/// <remarks>
/// <para>
/// The gated variants split the first projection into two halves and multiply one half by the activated other half, so
/// that projection is twice as wide as the hidden size.
/// </para>
/// <para><b>For Beginners:</b> Keep the default of the model you use. A gated activation lets the network decide, per
/// value, how much information passes on.</para>
/// </remarks>
public enum TabularFeedForwardActivation
{
    /// <summary><c>max(0, x)</c>.</summary>
    ReLU,

    /// <summary>The exact Gaussian error linear unit, <c>x * Phi(x)</c>.</summary>
    GELU,

    /// <summary><c>a * ReLU(b)</c>, the activation of FT-Transformer (Gorishniy et al. 2021).</summary>
    ReGLU,

    /// <summary><c>a * GELU(b)</c>, the activation of SAINT (Somepalli et al. 2021).</summary>
    GEGLU,
}
