namespace AiDotNet.Interfaces;

/// <summary>
/// Rewrites a batch of transition rewards before an agent learns from them.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks><para><b>For Beginners:</b> A reward shaper adds hints to the environment's rewards to speed learning.</para></remarks>
internal interface IRewardShaper<T>
{
    /// <summary>
    /// Returns the shaped rewards of a batch of transitions <c>(s, a, r, s', done)</c>.
    /// </summary>
    /// <param name="rewards">The environment rewards, <c>[rows]</c>.</param>
    /// <param name="observations">The states <c>s</c>, <c>[rows, features]</c>.</param>
    /// <param name="nextObservations">The next states <c>s'</c>, <c>[rows, features]</c>.</param>
    /// <param name="dones">1 where <c>s'</c> is terminal, else 0, <c>[rows]</c>.</param>
    /// <param name="privileged">Privileged features of <c>s</c>, or null.</param>
    /// <param name="nextPrivileged">Privileged features of <c>s'</c>, or null.</param>
    /// <returns>The shaped rewards, <c>[rows]</c>.</returns>
    Tensor<T> Shape(
        Tensor<T> rewards,
        Tensor<T> observations,
        Tensor<T> nextObservations,
        Tensor<T> dones,
        Tensor<T>? privileged = null,
        Tensor<T>? nextPrivileged = null);
}
