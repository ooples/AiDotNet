namespace AiDotNet.Enums;

/// <summary>
/// The kind of causal graph a <see cref="AiDotNet.CausalDiscovery.CausalGraph{T}"/> represents, inferred from
/// its edge marks.
/// </summary>
/// <remarks>
/// <para>
/// Inference order (the first that applies wins): any Circle mark gives <see cref="Pag"/>; otherwise any
/// bidirected edge (Arrow at both ends) gives <see cref="Admg"/>, even when undirected edges are also present;
/// otherwise any undirected edge (Tail at both ends) or Conflict mark gives <see cref="Cpdag"/>, even when the directed edges
/// contain a cycle; otherwise a directed cycle (a 2-cycle i -&gt; j -&gt; i included) gives
/// <see cref="Cyclic"/>; otherwise <see cref="Dag"/>.
/// </para>
/// </remarks>
public enum CausalGraphKind
{
    /// <summary>Every edge is directed (Tail at the cause, Arrow at the effect) and there is no directed cycle.</summary>
    Dag,

    /// <summary>
    /// A completed partially directed acyclic graph: edges are directed or undirected (Tail at both ends),
    /// with no Circle marks. Edges with a Conflict mark, whose direction is undecided, count as undirected here.
    /// </summary>
    Cpdag,

    /// <summary>
    /// A partial ancestral graph: at least one edge has a Circle mark.
    /// </summary>
    Pag,

    /// <summary>
    /// An acyclic directed mixed graph: no Circle marks and at least one bidirected edge (Arrow at both ends),
    /// meaning a latent common cause of the two variables.
    /// </summary>
    Admg,

    /// <summary>
    /// Every edge is directed and the directed edges contain a cycle, for example the 2-cycle X -&gt; Y -&gt; X
    /// of a time-series summary graph with feedback across lags.
    /// </summary>
    Cyclic
}
