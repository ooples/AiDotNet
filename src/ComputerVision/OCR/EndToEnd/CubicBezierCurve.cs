using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>
/// A cubic Bezier curve over four control points, and the least-squares fit that recovers those
/// control points from annotated polygon vertices.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This is the first of ABCNet's two contributions (Liu et al., CVPR 2020, arXiv:2002.10200): a text
/// instance's boundary is carried by TWO cubic Bezier curves, one along the top edge and one along the
/// bottom, so an arbitrarily curved instance is described by 8 control points — 16 numbers — instead of
/// a long polygon. That compactness is what lets the detector regress the shape directly, with only a
/// handful of extra output channels over an ordinary box head.
/// </para>
/// <para>
/// A cubic is used rather than a higher order or a spline, and that is a real constraint rather than an
/// arbitrary choice: the paper's own measurement is that a cubic already covers the overwhelming
/// majority of real curved text, and a higher order would add parameters the detector must regress
/// while making the fit less stable.
/// </para>
/// <para><b>For Beginners:</b> A Bezier curve is a smooth line whose shape is set by a few "control
/// points" that pull it around, like bending a wire with four handles. Describing curved text by two
/// such curves — one for its top edge, one for its bottom — is far more compact than listing dozens of
/// points along its outline.</para>
/// </remarks>
public readonly struct CubicBezierCurve<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The number of control points in a cubic Bezier curve.</summary>
    public const int ControlPointCount = 4;

    private readonly double[] _x;
    private readonly double[] _y;

    /// <summary>
    /// Creates a curve from its four control points, ordered from the curve's start to its end.
    /// </summary>
    /// <param name="controlPoints">Exactly four (x, y) control points.</param>
    public CubicBezierCurve(IReadOnlyList<(double X, double Y)> controlPoints)
    {
        if (controlPoints is null) throw new ArgumentNullException(nameof(controlPoints));
        if (controlPoints.Count != ControlPointCount)
        {
            throw new ArgumentException(
                $"A cubic Bezier curve needs exactly {ControlPointCount} control points; got {controlPoints.Count}.",
                nameof(controlPoints));
        }

        _x = new double[ControlPointCount];
        _y = new double[ControlPointCount];
        for (int i = 0; i < ControlPointCount; i++)
        {
            _x[i] = controlPoints[i].X;
            _y[i] = controlPoints[i].Y;
        }
    }

    /// <summary>Gets the control point at <paramref name="index"/>.</summary>
    public (double X, double Y) ControlPoint(int index)
    {
        if (_x is null) throw new InvalidOperationException("This curve was default-constructed and has no control points.");
        if (index < 0 || index >= ControlPointCount)
            throw new ArgumentOutOfRangeException(nameof(index), index, $"index must be in [0, {ControlPointCount - 1}].");
        return (_x[index], _y[index]);
    }

    /// <summary>
    /// The cubic Bernstein basis at <paramref name="t"/>:
    /// <c>[(1-t)^3, 3t(1-t)^2, 3t^2(1-t), t^3]</c>.
    /// </summary>
    /// <remarks>
    /// Exposed because it is what the least-squares fit builds its design matrix from, and because a
    /// basis that does not sum to 1 at every t is the single most likely way this gets silently wrong —
    /// which is directly checkable against this method.
    /// </remarks>
    public static double[] BernsteinBasis(double t)
    {
        double u = 1.0 - t;
        return new[] { u * u * u, 3.0 * t * u * u, 3.0 * t * t * u, t * t * t };
    }

    /// <summary>
    /// Evaluates the curve at <paramref name="t"/> in <c>[0, 1]</c>.
    /// </summary>
    public (double X, double Y) Evaluate(double t)
    {
        if (_x is null) throw new InvalidOperationException("This curve was default-constructed and has no control points.");
        if (t is < 0.0 or > 1.0)
            throw new ArgumentOutOfRangeException(nameof(t), t, "t must be in [0, 1].");

        var b = BernsteinBasis(t);
        double x = 0.0, y = 0.0;
        for (int i = 0; i < ControlPointCount; i++)
        {
            x += b[i] * _x[i];
            y += b[i] * _y[i];
        }
        return (x, y);
    }

    /// <summary>Evaluates the curve and converts the result to <typeparamref name="T"/>.</summary>
    public (T X, T Y) EvaluateNumeric(double t)
    {
        var (x, y) = Evaluate(t);
        return (NumOps.FromDouble(x), NumOps.FromDouble(y));
    }

    /// <summary>
    /// Fits a cubic Bezier curve to <paramref name="points"/> by least squares.
    /// </summary>
    /// <param name="points">
    /// At least two points, in order along the intended curve — one edge of an annotated text polygon.
    /// </param>
    /// <returns>The fitted curve.</returns>
    /// <remarks>
    /// <para>
    /// Parameterization is by CUMULATIVE CHORD LENGTH, not by uniform index spacing. Uniform spacing is
    /// the tempting simplification and it distorts every unevenly-annotated polygon: real annotations
    /// bunch vertices where the text curves and spread them where it is straight, so treating the
    /// vertices as equally spaced in t pulls the fitted curve toward the densely-annotated stretch.
    /// </para>
    /// <para>
    /// The first and the last point are the curve's end control points, as in ABCNet's paper (Liu et al. 2020, Sec. 2.1.1); least squares
    /// finds the two between them.
    /// </para>
    /// <para>
    /// WHAT THIS DOES NOT PROMISE, because chord length is a heuristic for the unknown true parameter:
    /// feeding back points sampled from a known cubic at uniform <c>t</c> does NOT return that cubic's
    /// control points. For a curved cubic, arc length is not proportional to <c>t</c>, so the chord-length
    /// parameters differ from the ones the samples were generated at and the recovered control points
    /// differ correspondingly (a few percent in practice). What IS guaranteed is the thing that matters
    /// here: the curve passes close to the supplied points, and the result depends on the boundary's
    /// GEOMETRY rather than on how densely it happened to be annotated. Exact recovery does hold where
    /// chord length is proportional to <c>t</c> — a straight edge, which is the common rectangular case.
    /// </para>
    /// <para>
    /// Two or three points do not determine both inner control points. Of the curves that fit them equally well, the result is the one
    /// whose inner control points are nearest to the thirds of the straight line between the ends; for two points that is the line.
    /// </para>
    /// </remarks>
    public static CubicBezierCurve<T> Fit(IReadOnlyList<(double X, double Y)> points)
    {
        if (points is null) throw new ArgumentNullException(nameof(points));
        if (points.Count < 2)
            throw new ArgumentException("At least two points are needed to fit a curve.", nameof(points));

        var t = ChordLengthParameters(points);

        // Normal equations of the inner control points, for their offsets from the thirds of the straight line between the ends. A tiny
        // ridge keeps them solvable where the points leave the offsets open, and pulls those to zero.
        var (first, last) = (points[0], points[points.Count - 1]);
        var one = (X: first.X + ((last.X - first.X) / 3), Y: first.Y + ((last.Y - first.Y) / 3));
        var two = (X: first.X + ((last.X - first.X) * 2 / 3), Y: first.Y + ((last.Y - first.Y) * 2 / 3));
        const double ridge = 1e-9;
        double a11 = ridge, a12 = 0, a22 = ridge, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (int i = 0; i < points.Count; i++)
        {
            var b = BernsteinBasis(t[i]);
            double x = points[i].X - (b[0] * first.X) - (b[1] * one.X) - (b[2] * two.X) - (b[3] * last.X);
            double y = points[i].Y - (b[0] * first.Y) - (b[1] * one.Y) - (b[2] * two.Y) - (b[3] * last.Y);
            a11 += b[1] * b[1];
            a12 += b[1] * b[2];
            a22 += b[2] * b[2];
            x1 += b[1] * x;
            x2 += b[2] * x;
            y1 += b[1] * y;
            y2 += b[2] * y;
        }
        double determinant = (a11 * a22) - (a12 * a12);
        return new CubicBezierCurve<T>(new[]
        {
            first, (one.X + (((a22 * x1) - (a12 * x2)) / determinant), one.Y + (((a22 * y1) - (a12 * y2)) / determinant)),
            (two.X + (((a11 * x2) - (a12 * x1)) / determinant), two.Y + (((a11 * y2) - (a12 * y1)) / determinant)), last,
        });
    }

    private static double[] ChordLengthParameters(IReadOnlyList<(double X, double Y)> points)
    {
        var cumulative = new double[points.Count];
        cumulative[0] = 0.0;
        for (int i = 1; i < points.Count; i++)
        {
            double dx = points[i].X - points[i - 1].X;
            double dy = points[i].Y - points[i - 1].Y;
            cumulative[i] = cumulative[i - 1] + Math.Sqrt((dx * dx) + (dy * dy));
        }

        double total = cumulative[points.Count - 1];
        var t = new double[points.Count];
        if (total <= 0.0)
        {
            // Every point coincides, so chord length carries no ordering information. Uniform spacing
            // is the only defensible fallback here — and unlike the general case it distorts nothing,
            // because all the points are at the same place.
            for (int i = 0; i < points.Count; i++) t[i] = i / (double)(points.Count - 1);
            return t;
        }

        for (int i = 0; i < points.Count; i++) t[i] = cumulative[i] / total;
        return t;
    }

    /// <summary>
    /// Solves a 4x4 system by Gaussian elimination with partial pivoting.
    /// </summary>
    /// <remarks>
    /// Written out rather than routed through a general solver because the size is fixed at four and
    /// partial pivoting is what keeps the fit stable when a text instance is nearly straight — the case
    /// where the interior basis columns become close to collinear.
    /// </remarks>
}
