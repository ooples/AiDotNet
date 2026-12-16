namespace AiDotNet.Enums;

/// <summary>
/// The kind of causal graph a <see cref="AiDotNet.CausalDiscovery.CausalGraph{T}"/> represents, inferred from
/// its edge marks.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Some algorithms can tell the direction of every edge (a DAG). Others, from
/// observational data alone, can only give the class of equally good DAGs (a CPDAG, where some edges are
/// undirected), or allow for hidden common causes (a PAG, where some edge ends are uncertain).
/// </para>
/// </remarks>
public enum CausalGraphKind
{
    /// <summary>Every edge is directed (Tail at the cause, Arrow at the effect).</summary>
    Dag,

    /// <summary>
    /// A completed partially directed acyclic graph: edges are directed or undirected (Tail at both ends),
    /// with no Circle marks.
    /// </summary>
    Cpdag,

    /// <summary>
    /// A partial ancestral graph: at least one edge has a Circle mark or is bidirected (Arrow at both ends).
    /// </summary>
    Pag
}
