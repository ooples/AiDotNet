namespace AiDotNet.Interfaces;

/// <summary>
/// A potential function <c>Phi(s)</c> over states, for potential-based reward shaping (Ng, Harada and Russell 1999).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>Any function of the state works; shaping with it never changes which policy is optimal. A good potential (a
/// teacher's value estimate) makes learning faster.</para>
/// <para><b>For Beginners:</b> A potential is a "how promising is this situation" score. Rewarding the agent for moving
/// to more promising situations speeds learning without changing what the best behaviour is.</para>
/// </remarks>
public interface IStatePotential<T>
{
    /// <summary>
    /// Evaluates the potential of a batch of states.
    /// </summary>
    /// <param name="observations">The states' observable features, <c>[rows, features]</c>.</param>
    /// <param name="privileged">Privileged features of the same states, <c>[rows, privileged]</c>, or null when the
    /// potential needs none.</param>
    /// <returns>One potential per row, <c>[rows]</c>.</returns>
    Tensor<T> Evaluate(Tensor<T> observations, Tensor<T>? privileged = null);
}
