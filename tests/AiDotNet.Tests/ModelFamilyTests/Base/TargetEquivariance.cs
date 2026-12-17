namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// How closely a regression model's predictions must follow an affine change of its training targets, and why
/// (issue #2809). <see cref="RegressionModelTestBase{T}"/> uses one for a shift of every target by a constant and one
/// for a rescaling of every target.
/// </summary>
/// <remarks>
/// <para>
/// The tolerance is two-sided and relative: the shifted (or rescaled) model's prediction must equal the original
/// prediction moved by exactly the same affine map, to within the tolerance. A wide band, such as "within 30% of the
/// shift" or "between 0.5x and 2x the scale", is not used: an estimator fitting the wrong algorithm, for example a
/// penalty that is n times weaker than documented, still lands inside such a band.
/// </para>
/// <para>
/// A model whose algorithm does not commute with the map uses <see cref="NotEquivariant"/>, naming the part of the
/// algorithm that breaks it. That opts the model out of the invariant, so it must be checked against a reference
/// answer instead (<c>RegressionReferenceCoverageTests</c> enforces this).
/// </para>
/// </remarks>
public sealed class TargetEquivariance
{
    private TargetEquivariance(double? relativeTolerance, string reason)
    {
        RelativeTolerance = relativeTolerance;
        Reason = reason;
    }

    /// <summary>
    /// The model commutes with the map; the two fits differ only by floating-point rounding. The tolerance, 1e-6
    /// relative, is far above double rounding on these well-conditioned designs and far below what any change of
    /// algorithm produces.
    /// </summary>
    public static TargetEquivariance Exact { get; } = new(
        1e-6,
        "exact: the fit commutes with an affine map of the targets, so only floating-point rounding separates the two fits");

    /// <summary>
    /// The model commutes with the map in exact arithmetic, but it stops an iterative solver early, so the two fits
    /// agree only to that solver's stopping tolerance. <paramref name="reason"/> must name the stopping rule.
    /// </summary>
    public static TargetEquivariance WithinSolverTolerance(double relativeTolerance, string reason)
    {
        if (!(relativeTolerance > 0.0) || relativeTolerance > 0.05)
        {
            throw new ArgumentOutOfRangeException(
                nameof(relativeTolerance),
                "A solver tolerance must be positive and at most 5%; a looser bound no longer tests the invariant.");
        }

        return new TargetEquivariance(relativeTolerance, RequireReason(reason));
    }

    /// <summary>
    /// The model's algorithm does not commute with the map (a prior or penalty at a fixed absolute scale, a fixed
    /// number of steps at a fixed learning rate, a target transformation). <paramref name="reason"/> must say which.
    /// </summary>
    public static TargetEquivariance NotEquivariant(string reason) => new(null, RequireReason(reason));

    /// <summary>The relative tolerance, or <c>null</c> when the model is not equivariant under the map.</summary>
    public double? RelativeTolerance { get; }

    /// <summary>Why the tolerance has this value, or why the model is not equivariant.</summary>
    public string Reason { get; }

    private static string RequireReason(string reason)
    {
        if (string.IsNullOrWhiteSpace(reason) || reason.Trim().Length < 30)
        {
            throw new ArgumentException(
                "State the reason in a sentence: which part of the algorithm sets the tolerance or breaks the invariant.",
                nameof(reason));
        }

        return reason;
    }
}
