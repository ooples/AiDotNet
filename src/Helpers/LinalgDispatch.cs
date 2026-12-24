using System.Reflection;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Exposes the tensor library's dense linear-algebra kernels (<see cref="Linalg"/>) to code whose element
/// type <typeparamref name="T"/> is unconstrained. <see cref="Linalg"/> constrains its element type to
/// <c>unmanaged</c>, which a generic decomposition cannot state; each kernel is bound once per
/// <typeparamref name="T"/> by closing the generic method over the runtime type, so the call stays generic
/// and runs the library's own (device-dispatched) implementation.
/// </summary>
internal static class LinalgDispatch<T>
{
    private static Func<Tensor<T>, bool, (Tensor<T>, Tensor<int>)>? _choleskyEx;
    private static Func<Tensor<T>, Tensor<T>>? _det;
    private static Func<Tensor<T>, Tensor<T>>? _inv;
    private static Func<Tensor<T>, bool, (Tensor<T>, Tensor<T>)>? _eigh;
    private static Func<Tensor<T>, (Tensor<T>, Tensor<T>)>? _eig;
    private static Func<Tensor<T>, Tensor<T>, (Tensor<T>, Tensor<int>)>? _solveEx;
    private static Func<Tensor<T>, string, (Tensor<T>, Tensor<T>)>? _qr;
    private static Func<Tensor<T>, (Tensor<T>, Tensor<T>, Tensor<T>)>? _lu;
    private static Func<Tensor<T>, Tensor<T>, bool, bool, Tensor<T>>? _solveTriangular;
    private static Func<Tensor<T>, bool, (Tensor<T>, Tensor<T>, Tensor<T>)>? _svd;
    private static Func<Tensor<T>, int, int, int, Tensor<T>>? _diagonal;
    private static Func<Tensor<T>, Tensor<T>, bool, Tensor<T>>? _choleskySolve;
    private static Func<Tensor<T>, bool, Tensor<T>>? _choleskyInverse;
    private static Func<Tensor<T>, Tensor<T>, Tensor<T>>? _solve;
    private static Func<Tensor<T>, (Tensor<T>, Tensor<int>)>? _luFactor;
    private static Func<Tensor<T>, Tensor<int>, Tensor<T>, Tensor<T>>? _luSolve;

    // The library's kernels run in float and double only (Cholesky, for one, rejects Decimal at run time). Every other
    // element type is computed in double and converted back, as the element loops these calls replaced handled any T.
    private static readonly bool Native = typeof(T) == typeof(float) || typeof(T) == typeof(double);

    // Element types that hold no fractions. A factorization's factors are fractional in general, so they cannot be
    // carried in such a T: [[2,1],[1,1]] has the multiplier 0.5, which an int factor would hold as 0.
    private static readonly bool Integral = typeof(T) == typeof(sbyte) || typeof(T) == typeof(byte)
        || typeof(T) == typeof(short) || typeof(T) == typeof(ushort) || typeof(T) == typeof(int)
        || typeof(T) == typeof(uint) || typeof(T) == typeof(long) || typeof(T) == typeof(ulong);

    private static Tensor<double> Wide(Tensor<T> value) => value.Cast<double>();

    // An integral T takes the nearest integer: the double kernels leave round-off on exact integer results (the LU
    // determinant of [[9,5,1],[2,2,1],[8,1,5]] is 56.99999999999999, not 57), which a plain cast truncates.
    private static Tensor<T> Narrow(Tensor<double> value)
        => Integral ? AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorRound(value).Cast<T>() : value.Cast<T>();

    // A factorization's factors are fractional in general, so an integral T cannot carry them.
    internal static void RefuseIntegralFactors(string operation)
    {
        if (Integral)
            throw new NotSupportedException(
                $"A {operation} of a {typeof(T).Name} matrix has fractional factors, which {typeof(T).Name} cannot "
                + "hold; use a floating-point or decimal element type, or Solve, which returns only the solution.");
    }

    /// <summary>Cholesky factor with per-matrix failure info (<c>Linalg.CholeskyEx</c>).</summary>
    internal static (Tensor<T> L, Tensor<int> Info) CholeskyEx(Tensor<T> input, bool upper = false)
    {
        if (Native)
            return (_choleskyEx ??= Bind<Func<Tensor<T>, bool, (Tensor<T>, Tensor<int>)>>(
                nameof(Linalg.CholeskyEx), 2))(input, upper);
        RefuseIntegralFactors("Cholesky factorization");
        var (l, info) = LinalgDispatch<double>.CholeskyEx(Wide(input), upper);
        return (Narrow(l), info);
    }

    /// <summary>Determinant (<c>Linalg.Det</c>).</summary>
    internal static Tensor<T> Det(Tensor<T> input)
        => Native
            ? (_det ??= Bind<Func<Tensor<T>, Tensor<T>>>(nameof(Linalg.Det), 1))(input)
            : Narrow(LinalgDispatch<double>.Det(Wide(input)));

    /// <summary>Matrix inverse (<c>Linalg.Inv</c>).</summary>
    internal static Tensor<T> Inv(Tensor<T> input)
        => Native
            ? (_inv ??= Bind<Func<Tensor<T>, Tensor<T>>>(nameof(Linalg.Inv), 1))(input)
            : Narrow(LinalgDispatch<double>.Inv(Wide(input)));

    /// <summary>Symmetric eigendecomposition (<c>Linalg.Eigh</c>).</summary>
    internal static (Tensor<T> Values, Tensor<T> Vectors) Eigh(Tensor<T> input, bool upper = false)
    {
        if (Native)
            return (_eigh ??= Bind<Func<Tensor<T>, bool, (Tensor<T>, Tensor<T>)>>(
                nameof(Linalg.Eigh), 2))(input, upper);
        RefuseIntegralFactors("symmetric eigendecomposition");
        var (values, vectors) = LinalgDispatch<double>.Eigh(Wide(input), upper);
        return (Narrow(values), Narrow(vectors));
    }

    /// <summary>General eigendecomposition (<c>Linalg.Eig</c>).</summary>
    internal static (Tensor<T> Values, Tensor<T> Vectors) Eig(Tensor<T> input)
    {
        if (Native)
            return (_eig ??= Bind<Func<Tensor<T>, (Tensor<T>, Tensor<T>)>>(nameof(Linalg.Eig), 1))(input);
        RefuseIntegralFactors("eigendecomposition");
        var (values, vectors) = LinalgDispatch<double>.Eig(Wide(input));
        return (Narrow(values), Narrow(vectors));
    }

    /// <summary>Linear solve with per-system failure info (<c>Linalg.SolveEx</c>).</summary>
    internal static (Tensor<T> Result, Tensor<int> Info) SolveEx(Tensor<T> a, Tensor<T> b)
    {
        if (Native)
            return (_solveEx ??= Bind<Func<Tensor<T>, Tensor<T>, (Tensor<T>, Tensor<int>)>>(
                nameof(Linalg.SolveEx), 2))(a, b);
        var (result, info) = LinalgDispatch<double>.SolveEx(Wide(a), Wide(b));
        return (Narrow(result), info);
    }

    /// <summary>QR decomposition (<c>Linalg.QR</c>); <paramref name="mode"/> is "reduced" or "complete".</summary>
    internal static (Tensor<T> Q, Tensor<T> R) QR(Tensor<T> input, string mode = "reduced")
    {
        if (Native)
            return (_qr ??= Bind<Func<Tensor<T>, string, (Tensor<T>, Tensor<T>)>>(nameof(Linalg.QR), 2))(input, mode);
        RefuseIntegralFactors("QR decomposition");
        var (q, r) = LinalgDispatch<double>.QR(Wide(input), mode);
        return (Narrow(q), Narrow(r));
    }

    /// <summary>LU decomposition with partial pivoting (<c>Linalg.LU</c>).</summary>
    internal static (Tensor<T> P, Tensor<T> L, Tensor<T> U) LU(Tensor<T> input)
    {
        if (Native)
            return (_lu ??= Bind<Func<Tensor<T>, (Tensor<T>, Tensor<T>, Tensor<T>)>>(nameof(Linalg.LU), 1))(input);
        RefuseIntegralFactors("LU decomposition");
        var (permutation, lower, upper) = LinalgDispatch<double>.LU(Wide(input));
        return (Narrow(permutation), Narrow(lower), Narrow(upper));
    }

    /// <summary>Triangular solve (<c>Linalg.SolveTriangular</c>).</summary>
    internal static Tensor<T> SolveTriangular(Tensor<T> a, Tensor<T> b, bool upper, bool unitDiagonal = false)
        => Native
            ? (_solveTriangular ??= Bind<Func<Tensor<T>, Tensor<T>, bool, bool, Tensor<T>>>(
                nameof(Linalg.SolveTriangular), 4))(a, b, upper, unitDiagonal)
            : Narrow(LinalgDispatch<double>.SolveTriangular(Wide(a), Wide(b), upper, unitDiagonal));

    /// <summary>Singular value decomposition (<c>Linalg.Svd</c>).</summary>
    internal static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) Svd(Tensor<T> input, bool fullMatrices = true)
    {
        if (Native)
            return (_svd ??= Bind<Func<Tensor<T>, bool, (Tensor<T>, Tensor<T>, Tensor<T>)>>(
                nameof(Linalg.Svd), 2))(input, fullMatrices);
        RefuseIntegralFactors("singular value decomposition");
        var (u, singular, vh) = LinalgDispatch<double>.Svd(Wide(input), fullMatrices);
        return (Narrow(u), Narrow(singular), Narrow(vh));
    }

    /// <summary>Diagonal extraction (<c>Linalg.Diagonal</c>).</summary>
    internal static Tensor<T> Diagonal(Tensor<T> input, int offset = 0, int dim1 = -2, int dim2 = -1)
    {
        if (Native)
            return (_diagonal ??= Bind<Func<Tensor<T>, int, int, int, Tensor<T>>>(
                nameof(Linalg.Diagonal), 4))(input, offset, dim1, dim2);

        // A copy needs no arithmetic: the main diagonal of a matrix is taken in T, so an integer or decimal entry
        // keeps every digit (9007199254740993L does not survive a round trip through double). Other diagonals and
        // batched inputs go through the double kernel.
        if (input.Rank == 2 && offset == 0 && (dim1 == -2 || dim1 == 0) && (dim2 == -1 || dim2 == 1))
            return AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorDiagonal(input);
        return Narrow(LinalgDispatch<double>.Diagonal(Wide(input), offset, dim1, dim2));
    }

    /// <summary>Solve from a Cholesky factor (<c>Linalg.CholeskySolve</c>).</summary>
    internal static Tensor<T> CholeskySolve(Tensor<T> b, Tensor<T> factor, bool upper = false)
        => Native
            ? (_choleskySolve ??= Bind<Func<Tensor<T>, Tensor<T>, bool, Tensor<T>>>(
                nameof(Linalg.CholeskySolve), 3))(b, factor, upper)
            : Narrow(LinalgDispatch<double>.CholeskySolve(Wide(b), Wide(factor), upper));

    /// <summary>Inverse from a Cholesky factor (<c>Linalg.CholeskyInverse</c>).</summary>
    internal static Tensor<T> CholeskyInverse(Tensor<T> factor, bool upper = false)
        => Native
            ? (_choleskyInverse ??= Bind<Func<Tensor<T>, bool, Tensor<T>>>(
                nameof(Linalg.CholeskyInverse), 2))(factor, upper)
            : Narrow(LinalgDispatch<double>.CholeskyInverse(Wide(factor), upper));

    /// <summary>Linear solve (<c>Linalg.Solve</c>).</summary>
    internal static Tensor<T> Solve(Tensor<T> a, Tensor<T> b)
        => Native
            ? (_solve ??= Bind<Func<Tensor<T>, Tensor<T>, Tensor<T>>>(nameof(Linalg.Solve), 2))(a, b)
            : Narrow(LinalgDispatch<double>.Solve(Wide(a), Wide(b)));

    /// <summary>
    /// Solves <c>a x = b</c>, and where <paramref name="a"/> is singular returns the least-squares solution of smallest norm,
    /// as numpy.linalg.lstsq does. For normal equations that is the usual answer when columns depend on each other.
    /// </summary>
    /// <param name="a">One matrix <c>[n, n]</c> or a batch <c>[..., n, n]</c>.</param>
    /// <param name="b">The right-hand sides, <c>[n, k]</c> or <c>[..., n, k]</c>.</param>
    /// <remarks>
    /// <see cref="Solve"/> throws on a singular matrix or returns NaN, depending on the version of AiDotNet.Tensors; this
    /// does neither. Input that isn't finite gives a result that isn't finite. No gradient is recorded.
    /// </remarks>
    internal static Tensor<T> SolveOrMinimumNorm(Tensor<T> a, Tensor<T> b)
    {
        var (solution, info) = SolveEx(a, b);
        int[] pivots = info.ToArray();
        if (Array.TrueForAll(pivots, pivot => pivot == 0)) return solution;

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int n = a.Shape[a.Rank - 1], batch = pivots.Length, columns = b.Shape[b.Rank - 1];
        var matrices = engine.Reshape(Wide(a), new[] { batch, n, n });
        if (double.IsNaN(engine.TensorSum(engine.TensorMultiplyScalar(matrices, 0.0)))) return solution;

        var fitted = MinimumNorm(matrices, engine.Reshape(Wide(b), new[] { batch, n, columns }));
        var failed = new Tensor<double>(Array.ConvertAll(pivots, pivot => pivot == 0 ? 0.0 : 1.0), new[] { batch, 1, 1 });
        var merged = engine.TensorWhere(engine.TensorBroadcastTo(failed, new[] { batch, n, columns }), fitted,
            engine.Reshape(Wide(solution), new[] { batch, n, columns }));
        return Narrow(engine.Reshape(merged, solution.Shape.ToArray()));
    }

    /// <summary>
    /// The least-squares solution of smallest norm of <c>a x = b</c> from the singular value decomposition, for
    /// <paramref name="a"/> <c>[m, n]</c> of any shape and rank and <paramref name="b"/> <c>[m, k]</c>. As in
    /// numpy.linalg.lstsq, a singular value counts as zero below max(m, n) times the precision of T times the largest one.
    /// </summary>
    internal static Tensor<T> LeastSquares(Tensor<T> a, Tensor<T> b)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int m = a.Shape[0], n = a.Shape[1], columns = b.Shape[1];
        var solution = MinimumNorm(engine.Reshape(Wide(a), new[] { 1, m, n }), engine.Reshape(Wide(b), new[] { 1, m, columns }));
        return Narrow(engine.Reshape(solution, new[] { n, columns }));
    }

    // [batch, m, n] and [batch, m, k] to [batch, n, k]. In double, so that a GPU engine's single-precision kernels don't
    // decide which singular values count as zero.
    private static Tensor<double> MinimumNorm(Tensor<double> a, Tensor<double> b)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int batch = a.Shape[0], columns = b.Shape[2], count = Math.Min(a.Shape[1], a.Shape[2]);
        double precision = typeof(T) == typeof(float) ? Math.Pow(2.0, -23) : typeof(T) == typeof(Half) ? Math.Pow(2.0, -10) : Math.Pow(2.0, -52);

        var (u, singular, vh) = LinalgDispatch<double>.Svd(a, false);
        var ones = engine.TensorOnesLike(singular);
        var smallest = engine.TensorMultiplyScalar(engine.ReduceMax(singular, new[] { 1 }, true), Math.Max(a.Shape[1], a.Shape[2]) * precision);
        var kept = engine.TensorGreaterThan(singular, engine.TensorBroadcastTo(smallest, new[] { batch, count }));
        var inverse = engine.TensorMultiply(kept, engine.TensorDivide(ones, engine.TensorWhere(kept, singular, ones)));
        var projected = engine.TensorMultiply(
            engine.TensorBatchMatMul(engine.TensorPermute(u, new[] { 0, 2, 1 }), b),
            engine.TensorBroadcastTo(engine.Reshape(inverse, new[] { batch, count, 1 }), new[] { batch, count, columns }));
        return engine.TensorBatchMatMul(engine.TensorPermute(vh, new[] { 0, 2, 1 }), projected);
    }

    /// <summary>The inverse, or the Moore-Penrose pseudoinverse of a singular matrix <c>[n, n]</c>.</summary>
    internal static Tensor<T> InverseOrPseudoinverse(Tensor<T> a)
        => SolveOrMinimumNorm(a, AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorEye<T>(a.Shape[0]));

    /// <summary>Packed LU factor with its pivots (<c>Linalg.LuFactor</c>, LAPACK getrf form); the
    /// diagonal of the packed factor is the diagonal of U.</summary>
    internal static (Tensor<T> LU, Tensor<int> Pivots) LuFactor(Tensor<T> input)
    {
        if (Native)
            return (_luFactor ??= Bind<Func<Tensor<T>, (Tensor<T>, Tensor<int>)>>(nameof(Linalg.LuFactor), 1))(input);
        RefuseIntegralFactors("LU factorization");
        var (lu, pivots) = LinalgDispatch<double>.LuFactor(Wide(input));
        return (Narrow(lu), pivots);
    }

    /// <summary>Solve <c>AX = B</c> from a <see cref="LuFactor"/> result (<c>Linalg.LuSolve</c>).</summary>
    internal static Tensor<T> LuSolve(Tensor<T> lu, Tensor<int> pivots, Tensor<T> b)
        => Native
            ? (_luSolve ??= Bind<Func<Tensor<T>, Tensor<int>, Tensor<T>, Tensor<T>>>(
                nameof(Linalg.LuSolve), 3))(lu, pivots, b)
            : Narrow(LinalgDispatch<double>.LuSolve(Wide(lu), pivots, Wide(b)));

    private static TDelegate Bind<TDelegate>(string name, int parameterCount) where TDelegate : Delegate
    {
        var method = typeof(Linalg).GetMethods(BindingFlags.Public | BindingFlags.Static)
            .FirstOrDefault(m => m.Name == name && m.IsGenericMethodDefinition
                && m.GetGenericArguments().Length == 1 && m.GetParameters().Length == parameterCount);
        if (method is null)
            throw new MissingMethodException(typeof(Linalg).FullName, name);

        MethodInfo closed;
        try
        {
            closed = method.MakeGenericMethod(typeof(T));
        }
        catch (ArgumentException ex)
        {
            throw new NotSupportedException(
                $"Linalg.{name} requires an unmanaged numeric element type; {typeof(T).Name} is not supported.", ex);
        }

        return (TDelegate)Delegate.CreateDelegate(typeof(TDelegate), closed);
    }
}
