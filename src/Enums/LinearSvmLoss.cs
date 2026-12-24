namespace AiDotNet.Enums;

/// <summary>
/// What a linear support vector classifier charges for a row that is on the wrong side of its margin.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Both punish mistakes. The squared version punishes large mistakes much harder than small ones,
/// so single outliers move the boundary more.
/// </para>
/// </remarks>
public enum LinearSvmLoss
{
    /// <summary>The square of the hinge loss, max(0, 1 - margin)^2. The default of LIBLINEAR and scikit-learn.</summary>
    SquaredHinge = 0,

    /// <summary>The hinge loss, max(0, 1 - margin), of the classic support vector machine.</summary>
    Hinge = 1,
}
