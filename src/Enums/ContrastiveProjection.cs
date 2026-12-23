namespace AiDotNet.Enums;

/// <summary>
/// How contrastive pre-training maps the two views of a row before it compares them.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The comparison runs on a smaller summary of each view. This says which small network makes the
/// summary. It is thrown away after pre-training.
/// </para>
/// </remarks>
public enum ContrastiveProjection
{
    /// <summary>Each view has a projection of its own.</summary>
    Separate,

    /// <summary>Both views share one projection.</summary>
    Shared,

    /// <summary>The views are compared as they are.</summary>
    None,
}
