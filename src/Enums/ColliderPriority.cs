namespace AiDotNet.Enums;

/// <summary>
/// What the PC algorithm does when two colliders x -&gt; y &lt;- z contradict each other, because they give an edge opposite
/// directions. The values are those of causal-learn's <c>uc_priority</c>.
/// </summary>
public enum ColliderPriority
{
    /// <summary>The later collider replaces the arrow of the earlier one.</summary>
    Overwrite = 0,

    /// <summary>Both arrows are kept, so the edge is two-headed.</summary>
    Bidirected = 1,

    /// <summary>The earlier collider is kept and the later one is left out.</summary>
    KeepExisting = 2,

    /// <summary>As <see cref="KeepExisting"/>, but in order of evidence: first the collider whose outer variables are
    /// the least independent given sets with the middle one (the smallest maximal p-value).</summary>
    StrongestFirst = 3,

    /// <summary>As <see cref="KeepExisting"/>, but in order of evidence: first the collider whose outer variables are
    /// the most independent given sets without the middle one (the largest maximal p-value).</summary>
    StrongestFirstByPValue = 4
}
