namespace AiDotNet.Enums;

/// <summary>
/// The linear projections of an attention layer, each of which can carry its own adapter.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> attention turns every word into a question, a label and some content, compares
/// questions with labels, and mixes the content. Each of those steps has its own table of weights.</para>
/// </remarks>
public enum AttentionProjection
{
    /// <summary>The query projection (<c>q_proj</c>).</summary>
    Query,

    /// <summary>The key projection (<c>k_proj</c>).</summary>
    Key,

    /// <summary>The value projection (<c>v_proj</c>).</summary>
    Value,

    /// <summary>The output projection (<c>o_proj</c>).</summary>
    Output
}
