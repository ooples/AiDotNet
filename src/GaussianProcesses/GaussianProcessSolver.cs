using AiDotNet.Enums;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// The linear system of a fitted Gaussian process, factored once on first use and then solved for any right-hand side.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// Factoring takes O(n³) and each solve O(n²) for n training rows, so predictions must not factor the system again. The
/// factor follows from the saved system: it is not saved itself, but rebuilt by the first prediction after loading.
/// </remarks>
internal sealed class GaussianProcessSolver<T>
{
    private readonly Matrix<T> _system;
    private readonly Vector<T> _targets;
    private readonly Lazy<Func<Vector<T>, Vector<T>>> _solve;
    private readonly Lazy<Func<Vector<T>, Vector<T>>>? _solveBySvd;
    private readonly Lazy<Vector<T>> _weights;

    /// <param name="system">The covariance of the training rows, which must not change afterwards.</param>
    /// <param name="targets">The right-hand side that <see cref="Weights"/> solves for.</param>
    /// <param name="decomposition">How to factor the system.</param>
    /// <param name="fallBackToSvd">Whether to solve by SVD whenever the chosen method gives values that are not finite.</param>
    internal GaussianProcessSolver(
        Matrix<T> system, Vector<T> targets, MatrixDecompositionType decomposition, bool fallBackToSvd)
    {
        _system = system;
        _targets = targets;
        _solve = new Lazy<Func<Vector<T>, Vector<T>>>(() => MatrixSolutionHelper.Factor(system, decomposition));
        if (fallBackToSvd && decomposition != MatrixDecompositionType.Svd)
        {
            _solveBySvd = new Lazy<Func<Vector<T>, Vector<T>>>(
                () => MatrixSolutionHelper.Factor(system, MatrixDecompositionType.Svd));
        }

        _weights = new Lazy<Vector<T>>(() => Solve(targets));
    }

    /// <summary>The solution for the targets, whose product with the kernel values of a point is its mean.</summary>
    internal Vector<T> Weights => _weights.Value;

    /// <summary>Whether this solver was made for exactly these objects; a fit or a load replaces them.</summary>
    internal bool IsFor(Matrix<T> system, Vector<T> targets)
        => ReferenceEquals(_system, system) && ReferenceEquals(_targets, targets);

    /// <summary>Solves the system for one right-hand side.</summary>
    internal Vector<T> Solve(Vector<T> rightHandSide)
    {
        var solution = _solve.Value(rightHandSide);
        return _solveBySvd is null || GaussianProcessEngineOps.AllFinite(solution)
            ? solution
            : _solveBySvd.Value(rightHandSide);
    }
}
