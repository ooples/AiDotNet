namespace AiDotNet.Enums;

/// <summary>
/// How a graph's connection weights are scaled before a graph layer uses them.
/// </summary>
/// <remarks>
/// <para>
/// The degree of a node is the sum of the weights of the connections it collects from, including its self-loop if one was
/// added.
/// </para>
/// <para><b>For Beginners:</b> Without scaling, a node with many neighbours gets much larger values than a node with few.
/// Scaling by the number of connections keeps them comparable.</para>
/// </remarks>
public enum GraphNormalization
{
    /// <summary>The weights are used as they are.</summary>
    None = 0,

    /// <summary>Each weight is divided by the square roots of both nodes' degrees (Kipf and Welling 2017).</summary>
    Symmetric = 1,

    /// <summary>Each weight is divided by the degree of the collecting node, which gives a mean (Cluster-GCN).</summary>
    Row = 2,

    /// <summary>The weights are scaled by an <see cref="AiDotNet.Interfaces.IGraphNormalization{T}"/> supplied by the user.</summary>
    Custom = 3,
}
