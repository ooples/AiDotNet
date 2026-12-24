namespace AiDotNet.WaveletFunctions;

/// <summary>
/// Evaluates the wavelet that a pair of synthesis filters defines.
/// </summary>
/// <remarks>
/// <para>
/// The scaling function solves <c>phi(x) = sqrt(2) * sum_k low[k] * phi(2x - k)</c> and the wavelet is
/// <c>psi(x) = sqrt(2) * sum_k high[k] * phi(2x - k)</c>. Reading the binary digits of <c>x</c> turns the first equation into
/// a product of small matrices (Daubechies and Lagarias, 1992) that starts from the values at the integers, so the result is
/// exact up to rounding: a floating-point number has finitely many binary digits.
/// </para>
/// </remarks>
internal sealed class CompactWavelet
{
    // Enough for every digit of a double in [0, 1) that can still change a continuous scaling function.
    private const int MaxDigits = 80;

    // The level PyWavelets' wavefun uses by default; the wavelet itself is the first of these refinements.
    private const int DrawnRefinements = 7;

    private readonly double[] _low;
    private readonly double[] _high;
    private readonly int _start;
    private readonly bool _continuous;
    private readonly double[] _first;

    /// <summary>
    /// Creates the evaluator.
    /// </summary>
    /// <param name="low">The low-pass synthesis filter; its values add up to the square root of 2.</param>
    /// <param name="high">The high-pass synthesis filter, with the same first index as <paramref name="low"/>.</param>
    /// <param name="continuous">
    /// Whether the scaling function is continuous (or a box). Otherwise it has no value at a point, and the function is
    /// drawn as PyWavelets does: by eight refinements, which are constant on steps of 1/256.
    /// </param>
    internal CompactWavelet(double[] low, double[] high, bool continuous = true)
    {
        int first = Array.FindIndex(low, v => v != 0.0);
        int last = Array.FindLastIndex(low, v => v != 0.0);
        _start = first;
        _low = low.Skip(first).Take(last - first + 1).Select(v => v * Math.Sqrt(2.0)).ToArray();
        _high = high.Select(v => v * Math.Sqrt(2.0)).ToArray();
        _continuous = continuous;
        _first = continuous ? ValuesAtIntegers(_low) : new double[Math.Max(1, _low.Length - 1)];
        if (!continuous) _first[0] = 1.0;
    }

    /// <summary>
    /// The value of the wavelet at <paramref name="x"/>.
    /// </summary>
    internal double Value(double x)
    {
        if (double.IsNaN(x)) return double.NaN;

        // Every phi(2x - k) with a nonzero weight is zero outside these bounds.
        if (x < 0.0 || 2.0 * x > _high.Length + _start + _low.Length) return 0.0;

        double whole = Math.Floor(2.0 * x);
        double[] phi = Scaling(2.0 * x - whole);
        double sum = 0.0;
        for (int i = 0; i < phi.Length; i++)
        {
            int k = (int)whole - _start - i;
            if (k >= 0 && k < _high.Length) sum += _high[k] * phi[i];
        }

        return sum;
    }

    /// <summary>
    /// The scaling function at <c>start + fraction, start + fraction + 1, ...</c> over its whole support.
    /// </summary>
    private double[] Scaling(double fraction)
    {
        var digits = new int[_continuous ? MaxDigits : DrawnRefinements];
        int count = 0;
        while (count < digits.Length && (fraction > 0.0 || !_continuous))
        {
            fraction *= 2.0;
            digits[count] = fraction >= 1.0 ? 1 : 0;
            fraction -= digits[count++];
        }

        var values = (double[])_first.Clone();
        var next = new double[values.Length];
        while (count > 0)
        {
            int digit = digits[--count];
            for (int i = 0; i < next.Length; i++)
            {
                double sum = 0.0;
                int top = 2 * i + digit;
                for (int j = Math.Max(0, top - _low.Length + 1); j <= Math.Min(top, values.Length - 1); j++)
                {
                    sum += _low[top - j] * values[j];
                }

                next[i] = sum;
            }

            (values, next) = (next, values);
        }

        return values;
    }

    /// <summary>
    /// Solves <c>v[i] = sum_j low[2i - j] * v[j]</c> with <c>sum(v) = 1</c>, the scaling function at the integers.
    /// </summary>
    private static double[] ValuesAtIntegers(double[] low)
    {
        int n = Math.Max(1, low.Length - 1);
        var rows = new double[n][];
        for (int i = 0; i < n; i++)
        {
            rows[i] = new double[n + 1];
            for (int j = 0; j < n; j++)
            {
                // The equations are dependent (their sum is zero), so the first one gives way to the sum of the values.
                int k = 2 * i - j;
                rows[i][j] = i == 0 ? 1.0 : (k >= 0 && k < low.Length ? low[k] : 0.0) - (i == j ? 1.0 : 0.0);
            }
        }

        rows[0][n] = 1.0;
        for (int column = 0; column < n; column++)
        {
            int pivot = column;
            for (int i = column + 1; i < n; i++)
            {
                if (Math.Abs(rows[i][column]) > Math.Abs(rows[pivot][column])) pivot = i;
            }

            (rows[column], rows[pivot]) = (rows[pivot], rows[column]);
            for (int i = 0; i < n; i++)
            {
                double factor = i == column ? 0.0 : rows[i][column] / rows[column][column];
                if (factor == 0.0) continue;
                for (int j = column; j <= n; j++) rows[i][j] -= factor * rows[column][j];
            }
        }

        return rows.Select((row, i) => row[n] / row[i]).ToArray();
    }
}
