namespace AiDotNet.Enums;

/// <summary>
/// The linear projections of a decoder block's feed-forward network, each of which can carry its own adapter.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> after attention, a block widens each word's numbers, decides which of them to let
/// through, and narrows them again. Each of those steps has its own table of weights.</para>
/// </remarks>
public enum FeedForwardProjection
{
    /// <summary>The gate projection (<c>gate_proj</c>); only gated blocks have one.</summary>
    Gate,

    /// <summary>The up projection (<c>up_proj</c>).</summary>
    Up,

    /// <summary>The down projection (<c>down_proj</c>).</summary>
    Down
}
