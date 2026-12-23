namespace AiDotNet.Enums;

/// <summary>
/// The mark at one end of an edge in a causal graph (DAG, CPDAG or PAG).
/// </summary>
/// <remarks>
/// <para>
/// An edge between variables i and j has one mark at each end. <c>GetEndpoints(i, j)</c> on a
/// <see cref="AiDotNet.CausalDiscovery.CausalGraph{T}"/> is the mark at the j end. A directed edge i -&gt; j is
/// Tail at i and Arrow at j; an undirected CPDAG edge i — j is Tail at both ends; a PAG edge i o-&gt; j is
/// Circle at i and Arrow at j; a bidirected edge i &lt;-&gt; j (a latent common cause) is Arrow at both ends.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of an edge as a line with a symbol at each end. An arrowhead at a variable
/// means "this variable is not a cause of the other one", a tail means "this variable is a cause", and a
/// circle means "the data cannot tell which".
/// </para>
/// </remarks>
public enum EdgeEndpoint
{
    /// <summary>No edge between the two variables.</summary>
    None,

    /// <summary>A tail: the variable at this end is a cause (ancestor) of the variable at the other end.</summary>
    Tail,

    /// <summary>An arrowhead: the variable at this end is not a cause (ancestor) of the variable at the other end.</summary>
    Arrow,

    /// <summary>A circle (PAG only): the data do not determine whether this end is a tail or an arrowhead.</summary>
    Circle,

    /// <summary>
    /// A conflict: tests of the method gave contradicting orientations for this end, so it is left undecided.
    /// </summary>
    Conflict
}
