namespace AiDotNet.Enums;

/// <summary>
/// The method that finds the coefficients of a logistic regression. Every method reaches the same minimum.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Keep <see cref="Auto"/>. The choice changes how long training takes, not the result.
/// </para>
/// </remarks>
public enum LogisticSolverType
{
    /// <summary>Picks a method by the size of the data, the penalty and the bounds.</summary>
    Auto = 0,

    /// <summary>
    /// Limited-memory BFGS. Needs little memory, so it suits many features. Supports bounds, but no L1 penalty.
    /// </summary>
    Lbfgs = 1,

    /// <summary>
    /// Newton steps from a Cholesky factorization. The fastest and most exact choice for up to a few hundred features.
    /// Supports neither an L1 penalty nor bounds.
    /// </summary>
    NewtonCholesky = 2,

    /// <summary>
    /// Newton steps found one coefficient at a time, over the features in use. Supports every penalty and bounds.
    /// </summary>
    CoordinateDescent = 3,

    /// <summary>
    /// Stochastic average gradient: one random row per step, for data with very many rows. Supports neither an L1
    /// penalty nor bounds.
    /// </summary>
    Sag = 4,

    /// <summary>The variant of <see cref="Sag"/> that supports every penalty and bounds.</summary>
    Saga = 5,

    /// <summary>
    /// The solver set in <see cref="AiDotNet.Models.Options.LogisticRegressionOptions{T}.Solver"/>. Supports neither an
    /// L1 penalty nor bounds.
    /// </summary>
    Custom = 6,
}
