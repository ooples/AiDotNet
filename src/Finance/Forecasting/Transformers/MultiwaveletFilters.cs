using AiDotNet.Enums;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// The filters of the multiwavelet transform (Gupta et al. 2021) that FEDformer's wavelet blocks use, for a basis of
/// <c>order</c> orthogonal polynomials on [0, 1].
/// </summary>
/// <remarks>
/// <para>
/// The scaling functions φ are the basis polynomials; the wavelets ψ are piecewise polynomials on [0, ½] and [½, 1],
/// orthonormal to the φ and to each other (Gram-Schmidt on √2·φ(2x), which lives on the left half). H0, H1 hold the
/// projections of φ's two halves on φ, G0, G1 those of ψ's.
/// </para>
/// <para>
/// Everything is evaluated at quadrature nodes instead of through polynomial coefficients. For Legendre the rule is exact;
/// for Chebyshev it is the 2·order-point Chebyshev rule the reference code uses, whose value is part of the definition there.
/// </para>
/// </remarks>
internal sealed class MultiwaveletFilters
{
    private const double Zero = 1e-8;

    /// <summary>[2·order, order]: an (even, odd) pair of coefficients to the coarser scaling coefficients.</summary>
    internal double[,] ToSmooth { get; }

    /// <summary>[2·order, order]: an (even, odd) pair of coefficients to the coarser wavelet coefficients.</summary>
    internal double[,] ToDetail { get; }

    /// <summary>[2·order, 2·order]: (scaling, wavelet) coefficients to the (even, odd) pair of the finer level.</summary>
    internal double[,] Merge { get; }

    internal MultiwaveletFilters(MultiwaveletBasis basis, int order)
    {
        if (order < 1) throw new ArgumentOutOfRangeException(nameof(order), order, "The order must be at least 1.");
        bool legendre = basis == MultiwaveletBasis.Legendre;
        var (nodes, weights) = legendre ? GaussLegendre(order) : Chebyshev(2 * order);
        int n = nodes.Length;

        // The points where φ and ψ are needed: 0..n-1 are x / 2, n..2n-1 are (x + 1) / 2 and, for Chebyshev, 2n..3n-1 the
        // nodes themselves, where that basis takes its inner products. Legendre takes them on the two halves.
        var points = new double[legendre ? 2 * n : 3 * n];
        for (int m = 0; m < n; m++)
        {
            points[m] = nodes[m] / 2;
            points[n + m] = (nodes[m] + 1) / 2;
            if (!legendre) points[2 * n + m] = nodes[m];
        }

        int from = legendre ? 0 : 2 * n;
        double Weight(int p) => legendre ? weights[p % n] / 2 : weights[p - from];
        bool Left(int p) => p < n || (p >= 2 * n && points[p] <= 0.5);

        var phi = new double[order, points.Length];
        var psi = new double[order, points.Length];
        for (int i = 0; i < order; i++)
            for (int p = 0; p < points.Length; p++)
                phi[i, p] = Basis(legendre, i, points[p]);

        for (int i = 0; i < order; i++)
        {
            var start = new double[points.Length];
            for (int p = 0; p < points.Length; p++)
            {
                start[p] = Left(p) ? Math.Sqrt(2) * Basis(legendre, i, 2 * points[p]) : 0;
                psi[i, p] = start[p];
            }

            void Remove(double[,] functions, int j)
            {
                double projection = 0;
                for (int p = from; p < points.Length; p++) projection += Weight(p) * start[p] * functions[j, p];
                for (int p = 0; p < points.Length; p++) psi[i, p] -= projection * functions[j, p];
            }

            for (int j = 0; j < order; j++) Remove(phi, j);
            for (int j = 0; j < i; j++) Remove(psi, j);
            double norm = 0;
            for (int p = from; p < points.Length; p++) norm += Weight(p) * psi[i, p] * psi[i, p];
            for (int p = 0; p < points.Length; p++) psi[i, p] /= Math.Sqrt(norm);
        }

        double[,] h0 = new double[order, order], h1 = new double[order, order], g0 = new double[order, order], g1 = new double[order, order];
        for (int i = 0; i < order; i++)
            for (int j = 0; j < order; j++)
                for (int m = 0; m < n; m++)
                {
                    double w = weights[m] * Basis(legendre, j, nodes[m]) / Math.Sqrt(2);
                    h0[i, j] += w * phi[i, m];
                    g0[i, j] += w * psi[i, m];
                    h1[i, j] += w * phi[i, n + m];
                    g1[i, j] += w * psi[i, n + m];
                }

        foreach (var filter in new[] { h0, h1, g0, g1 }) Clean(filter);
        ToSmooth = Stack(Transpose(h0), Transpose(h1));
        ToDetail = Stack(Transpose(g0), Transpose(g1));

        // The Chebyshev polynomials are orthogonal under their weight only, so the way back needs their Gram matrices on
        // the two halves; for Legendre those are the identity.
        var even = Stack(h0, g0);
        var odd = Stack(h1, g1);
        if (!legendre)
        {
            var gram0 = new double[order, order];
            var gram1 = new double[order, order];
            for (int i = 0; i < order; i++)
                for (int j = 0; j < order; j++)
                    for (int m = 0; m < n; m++)
                    {
                        if (nodes[m] <= 0.5)
                            gram0[i, j] += 2 * weights[m] * Basis(false, i, 2 * nodes[m]) * Basis(false, j, 2 * nodes[m]);
                        else
                            gram1[i, j] += 2 * weights[m] * Basis(false, i, 2 * nodes[m] - 1) * Basis(false, j, 2 * nodes[m] - 1);
                    }

            Clean(gram0);
            Clean(gram1);
            even = Multiply(even, gram0);
            odd = Multiply(odd, gram1);
            Clean(even);
            Clean(odd);
        }

        Merge = new double[2 * order, 2 * order];
        for (int i = 0; i < 2 * order; i++)
            for (int j = 0; j < order; j++)
            {
                Merge[i, j] = even[i, j];
                Merge[i, order + j] = odd[i, j];
            }
    }

    // The orthonormal basis polynomial of a degree at x in [0, 1], by the three-term recurrences.
    private static double Basis(bool legendre, int degree, double x)
    {
        double t = 2 * x - 1, previous = 1, current = t;
        double scale = legendre ? Math.Sqrt(2 * degree + 1) : degree == 0 ? Math.Sqrt(2 / Math.PI) : 2 / Math.Sqrt(Math.PI);
        if (degree == 0) return scale;
        for (int n = 1; n < degree; n++)
            (previous, current) = (current, legendre ? ((2 * n + 1) * t * current - n * previous) / (n + 1) : 2 * t * current - previous);
        return scale * current;
    }

    // Gauss-Legendre nodes and weights on [0, 1], by Newton's method from the usual cosine guess.
    private static (double[] Nodes, double[] Weights) GaussLegendre(int count)
    {
        double[] nodes = new double[count], weights = new double[count];
        for (int i = 0; i < count; i++)
        {
            double t = -Math.Cos(Math.PI * (i + 0.75) / (count + 0.5)), slope = 1;
            for (int iteration = 0; iteration < 100; iteration++)
            {
                double previous = 1, current = t;
                for (int n = 1; n < count; n++) (previous, current) = (current, ((2 * n + 1) * t * current - n * previous) / (n + 1));
                slope = count * (t * current - previous) / (t * t - 1);
                double step = current / slope;
                t -= step;
                if (Math.Abs(step) < 1e-16) break;
            }

            nodes[i] = (t + 1) / 2;
            weights[i] = 1 / ((1 - t * t) * slope * slope);
        }

        return (nodes, weights);
    }

    // The Chebyshev nodes on [0, 1]; every weight is π / (2·count), for the measure the basis is orthonormal under.
    private static (double[] Nodes, double[] Weights) Chebyshev(int count)
    {
        double[] nodes = new double[count], weights = new double[count];
        for (int i = 0; i < count; i++)
        {
            nodes[i] = (1 - Math.Cos(Math.PI * (2 * i + 1) / (2 * count))) / 2;
            weights[i] = Math.PI / count / 2;
        }

        return (nodes, weights);
    }

    // The reference sets rounding residue to zero.
    private static void Clean(double[,] m)
    {
        for (int i = 0; i < m.GetLength(0); i++)
            for (int j = 0; j < m.GetLength(1); j++)
                if (Math.Abs(m[i, j]) < Zero) m[i, j] = 0;
    }

    private static double[,] Transpose(double[,] m)
    {
        var result = new double[m.GetLength(1), m.GetLength(0)];
        for (int i = 0; i < m.GetLength(0); i++)
            for (int j = 0; j < m.GetLength(1); j++) result[j, i] = m[i, j];
        return result;
    }

    private static double[,] Stack(double[,] top, double[,] bottom)
    {
        int rows = top.GetLength(0), columns = top.GetLength(1);
        var result = new double[2 * rows, columns];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++)
            {
                result[i, j] = top[i, j];
                result[rows + i, j] = bottom[i, j];
            }

        return result;
    }

    private static double[,] Multiply(double[,] a, double[,] b)
    {
        var result = new double[a.GetLength(0), b.GetLength(1)];
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < b.GetLength(1); j++)
                for (int k = 0; k < b.GetLength(0); k++) result[i, j] += a[i, k] * b[k, j];
        return result;
    }
}
