namespace AiDotNet.Interfaces;

/// <summary>
/// A user's own scaling of a graph's connection weights.
/// </summary>
/// <remarks>
/// <para>
/// It runs once for each graph, outside the gradient. A saved model stores the name of the class only, so the object has to
/// be set again after loading.
/// </para>
/// <para><b>For Beginners:</b> Implement this when none of the built-in ways to scale connections fits your graph.</para>
/// </remarks>
/// <typeparam name="T">The numeric type of the graph.</typeparam>
/// <example>
/// <code>
/// public class HalfWeights : IGraphNormalization&lt;double&gt;
/// {
///     public Tensor&lt;double&gt; Normalize(Tensor&lt;double&gt; adjacency)
///         =&gt; AiDotNetEngine.Current.TensorMultiplyScalar(adjacency, 0.5);
/// }
/// </code>
/// </example>
public interface IGraphNormalization<T>
{
    /// <summary>Scales the connections of one graph.</summary>
    /// <param name="adjacency">
    /// The [nodes, nodes] weights after self-loops were added: row i lists the nodes that node i collects from.
    /// </param>
    /// <returns>A new matrix of the same shape. The argument must not be changed.</returns>
    Tensor<T> Normalize(Tensor<T> adjacency);
}
