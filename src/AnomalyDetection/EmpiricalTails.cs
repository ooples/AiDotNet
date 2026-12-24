using AiDotNet.Tensors.Helpers;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// The outlier scores of ECOD and COPOD, which rank every value among a sample of its column.
/// </summary>
internal static class EmpiricalTails
{
    // PyOD's smallest tail probability
    private const double SmallestTail = 1e-10;

    /// <summary>
    /// The sum over the columns of the largest tail term, as PyOD computes it. With left = -log(#{v &lt;= x} / N) and
    /// right = -log(#{v &gt;= x} / N), and skew the tail on the side the column is skewed to (left + right when it is not
    /// skewed), ECOD takes max(left, right, skew) and COPOD max((left + right) / 2, skew).
    /// </summary>
    /// <param name="sample">The training values of every column, in ascending order.</param>
    /// <param name="rows">The rows to score ([n, d]).</param>
    /// <param name="includeRows">Whether the rows join the sample, as in PyOD's decision_function.</param>
    /// <param name="copula">Whether to combine the tails as COPOD does.</param>
    internal static Vector<T> Score<T>(Vector<T>[] sample, Matrix<T> rows, bool includeRows, bool copula)
    {
        int n = rows.Rows;
        int d = rows.Columns;
        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(rows), "X");
        var terms = new double[d][];
        CpuParallelSettings.ParallelForOrSerial(0, d, (long)d * (n + sample[0].Length) * 16, j =>
        {
            var column = new double[n];
            var order = new int[n];
            for (int i = 0; i < n; i++)
            {
                column[i] = values[i * d + j];
                order[i] = i;
            }

            Array.Sort(column, order);
            terms[j] = Terms(AnomalyTensorOps.ToDoubles(sample[j].AsTensor()), column, order, includeRows, copula);
        });

        var scores = new double[n];
        foreach (var column in terms)
        {
            for (int i = 0; i < n; i++) scores[i] += column[i];
        }

        return RowDistances.ToVector<T>(scores);
    }

    // The terms of one column, by row; sample and column are in ascending order.
    private static double[] Terms(double[] sample, double[] column, int[] order, bool includeRows, bool copula)
    {
        int n = column.Length;
        double size = sample.Length + (includeRows ? n : 0);
        int skew = SkewSign(sample, includeRows ? column : Array.Empty<double>());
        var terms = new double[n];
        int below = 0;
        int atMost = 0;
        for (int start = 0; start < n;)
        {
            double value = column[start];
            int end = start + 1;
            while (end < n && column[end] == value) end++;
            while (below < sample.Length && sample[below] < value) below++;
            atMost = Math.Max(atMost, below);
            while (atMost < sample.Length && sample[atMost] <= value) atMost++;

            double left = -Math.Log(Math.Max((atMost + (includeRows ? end : 0)) / size, SmallestTail));
            double right = -Math.Log(Math.Max((size - below - (includeRows ? start : 0)) / size, SmallestTail));
            double skewed = skew < 0 ? left : skew > 0 ? right : left + right;
            double term = Math.Max(skewed, copula ? (left + right) / 2.0 : Math.Max(left, right));
            for (; start < end; start++) terms[order[start]] = term;
        }

        return terms;
    }

    // The sign of the skewness, which is that of the third central moment.
    private static int SkewSign(double[] sample, double[] rows)
    {
        // Both arrays are sorted. Scale by a power of two so the mean and the sum of
        // cubes stay finite without introducing new rounding errors for symmetric data.
        double largest = Math.Max(Math.Abs(sample[0]), Math.Abs(sample[sample.Length - 1]));
        if (rows.Length != 0) largest = Math.Max(largest, Math.Max(Math.Abs(rows[0]), Math.Abs(rows[rows.Length - 1])));
        if (largest == 0.0) return 0;
        const long exponentMask = 0x7ff0000000000000L;
        double scale = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(largest) & exponentMask);
        if (scale == 0.0) scale = double.Epsilon; // Subnormal inputs

        double sum = 0.0;
        foreach (double value in sample) sum += value / scale;
        foreach (double value in rows) sum += value / scale;
        double mean = sum / (sample.Length + (double)rows.Length);
        static double Cube(double x) => x * x * x;
        double cubes = 0.0;
        foreach (double value in sample) cubes += Cube(value / scale - mean);
        foreach (double value in rows) cubes += Cube(value / scale - mean);
        return Math.Sign(cubes);
    }
}
