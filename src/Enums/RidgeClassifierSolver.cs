namespace AiDotNet.Enums;

/// <summary>How <c>RidgeClassifier</c> solves its equations.</summary>
/// <remarks>
/// <para>All of them have the same solution. They differ in speed and in how well they cope with columns that are nearly
/// copies of each other.</para>
/// <para><b>For Beginners:</b> Keep Auto unless you have thousands of rows and thousands of columns; then ConjugateGradient can
/// be faster.</para>
/// </remarks>
public enum RidgeClassifierSolver
{
    /// <summary>Cholesky, or singular values when the equations are too close to having no single solution.</summary>
    Auto = 0,

    /// <summary>One factorization, with one equation per row or per column, whichever is less.</summary>
    Cholesky = 1,

    /// <summary>Singular values. The slowest and the most accurate for nearly equal columns, also with Alpha = 0.</summary>
    Svd = 2,

    /// <summary>Approaches the solution step by step without building the equations. Uses MaxIterations and Tolerance.</summary>
    ConjugateGradient = 3,
}
