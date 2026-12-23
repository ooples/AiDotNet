namespace AiDotNet.Preprocessing.DimensionalityReduction;

/// <summary>
/// How <see cref="PCA{T}"/> computes its components.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Leave this at Auto. Every solver finds the same components; they differ in speed for
/// different shapes of data, and the randomized one is approximate.</para>
/// </remarks>
public enum PCASolver
{
    /// <summary>
    /// Chooses by the shape of the data, as scikit-learn does: CovarianceEigen for up to 1000 features with at least ten
    /// rows per feature; otherwise Full when neither side is above 500; otherwise Randomized when fewer than 80% of the
    /// components are asked for, else Full.
    /// </summary>
    Auto = 0,

    /// <summary>Singular value decomposition of the centered data.</summary>
    Full = 1,

    /// <summary>
    /// Eigendecomposition of the covariance matrix. Fast for many rows and few features; components with very little
    /// variance are less accurate, because forming the covariance squares the condition number.
    /// </summary>
    CovarianceEigen = 2,

    /// <summary>
    /// Randomized singular value decomposition (Halko, Martinsson and Tropp 2011). Fast when few components are wanted
    /// from large data; approximate, and dependent on the seed.
    /// </summary>
    Randomized = 3
}
