using AiDotNet.Models.Results;

namespace AiDotNet.Interfaces;

/// <summary>
/// Implemented by an <see cref="IFunctionOptimizer{T}"/> that can also minimize with an L1 penalty, within bounds, or
/// both.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A model calls this interface instead of <see cref="IFunctionOptimizer{T}"/> whenever the optimizer implements it, so
/// that the optimizer can also report how the search went. It refuses a problem with an L1 penalty or bounds that the
/// optimizer does not declare support for.
/// </para>
/// <para><b>For Beginners:</b> You need this only when you write your own solver. An L1 penalty sets unhelpful
/// coefficients to exactly zero; bounds keep coefficients inside a range you choose.
/// </para>
/// </remarks>
public interface IConstrainedFunctionOptimizer<T>
{
    /// <summary>Gets whether the optimizer can minimize with an L1 penalty.</summary>
    bool SupportsL1Penalty { get; }

    /// <summary>Gets whether the optimizer can keep the parameters within bounds.</summary>
    bool SupportsBounds { get; }

    /// <summary>
    /// Minimizes <c>f(p) + sum over j of l1Penalties[j] * |p[j]|</c> over the parameters within their bounds.
    /// </summary>
    /// <param name="initialParameters">The starting point, which is within the bounds.</param>
    /// <param name="smoothObjectiveAndGradient">
    /// Computes <c>f</c>, the smooth part of the objective, and its gradient. The L1 penalty is not in it.
    /// </param>
    /// <param name="l1Penalties">The L1 strength of every parameter, zero where there is none.</param>
    /// <param name="lowerBounds">The smallest value of every parameter, or null when there are no bounds.</param>
    /// <param name="upperBounds">The largest value of every parameter, or null when there are no bounds.</param>
    /// <param name="maxIterations">The most iterations.</param>
    /// <param name="tolerance">The largest violation of the optimality conditions to accept.</param>
    /// <param name="onIteration">
    /// Call this after every iteration with its number, starting at zero, and the full objective, penalties included.
    /// When it returns false, stop and return the parameters so far, with <see cref="SolverStopReason.StoppedByCallback"/>.
    /// Null when nobody is watching. An optimizer that never calls it cannot be watched or stopped early.
    /// </param>
    /// <returns>The parameters found and, as far as the optimizer knows, how the search went.</returns>
    FunctionMinimizationResult<T> Minimize(
        Vector<T> initialParameters,
        Func<Vector<T>, (T objective, Vector<T> gradient)> smoothObjectiveAndGradient,
        Vector<T> l1Penalties,
        Vector<T>? lowerBounds,
        Vector<T>? upperBounds,
        int maxIterations,
        T tolerance,
        Func<int, T, bool>? onIteration = null);
}
