using System.Threading.Tasks;
using Lanes = System.Numerics.Vector<double>;

namespace AiDotNet.Regression;

/// <summary>
/// The locally weighted straight-line fits of many query rows (Cleveland and Devlin 1988): tricube weights over the nearest
/// share of the training rows, solved through the normal equations.
/// </summary>
/// <remarks>Every query row is worked out by one thread alone, so an answer depends neither on the thread count nor on the other rows.</remarks>
internal static class LocalLinearFit
{
    // A pivot that lost more digits than this has no meaning left; the row is then solved from the design itself.
    private const double SmallestPivot = 1e-11;

    /// <summary>How the fit of one query row ended.</summary>
    internal enum Outcome
    {
        /// <summary>The coefficients are filled in.</summary>
        Solved,

        /// <summary>No training row has a weight.</summary>
        NoWeight,

        /// <summary>The normal equations are (nearly) singular.</summary>
        Singular
    }

    /// <summary>Fits every query row: the intercept, then one coefficient per column, row after row.</summary>
    /// <param name="query">The query rows, row after row.</param>
    /// <param name="training">The training rows, row after row.</param>
    /// <param name="targets">One target per training row.</param>
    /// <param name="columns">Values per row.</param>
    /// <param name="bandwidth">The kernel's radius, or 0 to take the distance of the <paramref name="neighbours"/>-th nearest row.</param>
    /// <param name="neighbours">The training rows a fit reaches.</param>
    /// <param name="smallestBandwidth">Used when that distance is 0.</param>
    /// <param name="smallestWeight">Below this sum of weights there is no fit.</param>
    internal static (double[] Coefficients, Outcome[] Outcomes) Solve(double[] query, double[] training, double[] targets,
        int columns, double bandwidth, int neighbours, double smallestBandwidth, double smallestWeight)
    {
        int m = query.Length / columns, n = targets.Length, size = columns + 1;
        var coefficients = new double[m * size];
        var outcomes = new Outcome[m];

        // Column after column for the distances; with a leading 1 and the target behind every row for the sums.
        var byColumn = new double[training.Length];
        var design = new double[n * (size + 1)];
        for (int i = 0; i < n; i++)
        {
            int at = i * (size + 1);
            design[at] = 1;
            for (int c = 0; c < columns; c++) design[at + 1 + c] = byColumn[(c * n) + i] = training[(i * columns) + c];
            design[at + size] = targets[i];
        }

        Parallel.For(0, m, () => (Distances: new double[n], Sorted: new double[n], Sums: new double[size * (size + 1)]), (row, _, work) =>
        {
            BuildCancellation.ThrowIfRequested();
            var (distances, sorted, sums) = work;
            Array.Clear(distances, 0, n);
            for (int c = 0; c < columns; c++) AddSquares(distances, byColumn, c * n, query[(row * columns) + c]);
            double radius = bandwidth;
            if (!(radius > 0))
            {
                Array.Copy(distances, sorted, n);
                Array.Sort(sorted);
                radius = Math.Sqrt(sorted[neighbours - 1]);
            }

            if (!(radius > 0)) radius = smallestBandwidth;
            Array.Clear(sums, 0, sums.Length);
            double total = 0;
            for (int i = 0; i < n; i++)
            {
                double u = Math.Sqrt(distances[i]) / radius;
                if (!(u < 1)) continue;
                double rest = 1 - (u * u * u), weight = rest * rest * rest;
                total += weight;
                int at = i * (size + 1);

                // The upper triangle of X^T W X with X^T W y as its last column
                for (int j = 0; j < size; j++) Add(sums, (j * (size + 1)) + j, design, at + j, weight * design[at + j], size + 1 - j);
            }

            outcomes[row] = total < smallestWeight ? Outcome.NoWeight
                : SolveNormal(sums, size, coefficients, row * size) ? Outcome.Solved : Outcome.Singular;
            return work;
        }, _ => { });
        return (coefficients, outcomes);
    }

    // Gaussian elimination of a symmetric positive definite system (LDL^T); the right-hand side is the last column.
    private static bool SolveNormal(double[] a, int size, double[] solution, int to)
    {
        int width = size + 1;
        var diagonal = new double[size];
        for (int j = 0; j < size; j++) diagonal[j] = a[(j * width) + j];
        for (int j = 0; j < size; j++)
        {
            double pivot = a[(j * width) + j];
            if (!(pivot > SmallestPivot * diagonal[j])) return false;
            for (int i = j + 1; i < size; i++)
                Add(a, (i * width) + i, a, (j * width) + i, -a[(j * width) + i] / pivot, width - i);
        }

        for (int j = size - 1; j >= 0; j--)
        {
            double value = a[(j * width) + size];
            for (int i = j + 1; i < size; i++) value -= a[(j * width) + i] * solution[to + i];
            value /= a[(j * width) + j];
            if (double.IsNaN(value) || double.IsInfinity(value)) return false;
            solution[to + j] = value;
        }

        return true;
    }

    private static void AddSquares(double[] sums, double[] values, int offset, double value)
    {
        var all = new Lanes(value);
        int i = 0;
        for (; i <= sums.Length - Lanes.Count; i += Lanes.Count)
        {
            var difference = all - new Lanes(values, offset + i);
            (new Lanes(sums, i) + (difference * difference)).CopyTo(sums, i);
        }

        for (; i < sums.Length; i++)
        {
            double difference = value - values[offset + i];
            sums[i] += difference * difference;
        }
    }

    // target += factor * source
    private static void Add(double[] target, int to, double[] source, int from, double factor, int length)
    {
        var factors = new Lanes(factor);
        int i = 0;
        for (; i <= length - Lanes.Count; i += Lanes.Count)
            (new Lanes(target, to + i) + (factors * new Lanes(source, from + i))).CopyTo(target, to + i);
        for (; i < length; i++) target[to + i] += factor * source[from + i];
    }
}
