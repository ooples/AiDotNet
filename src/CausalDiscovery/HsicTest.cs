using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// The Hilbert-Schmidt independence test with a gamma approximation (Gretton et al. 2008), as in <c>lingam.hsic</c>:
/// Gaussian kernels whose width is the median distance between the first 100 samples.
/// </summary>
internal static class HsicTest
{
    /// <summary>The variance of the statistic is only positive from this number of samples on.</summary>
    public const int MinimumSamples = 6;

    private const int WidthSamples = 100;

    /// <summary>Up to this number of samples a kernel keeps its values; above it computes them again for every test.</summary>
    private const int StoredSamples = 2000;

    /// <summary>The p-value of the hypothesis that two variables are independent; 1 when one of them is constant.</summary>
    public static double PValue(Kernel first, Kernel second)
    {
        if (first.IsConstant || second.IsConstant) return 1;
        int n = first.Samples;
        double offDiagonal = 0, squares = 0, diagonal = 0;
        for (int i = 0; i < n; i++)
        {
            var (a, startA) = first.Row(i);
            var (b, startB) = second.Row(i);
            double shiftA = first.Mean - first.RowMeans[i], shiftB = second.Mean - second.RowMeans[i];
            for (int j = 0; j < i; j++)
            {
                double product = (a[startA + j] + shiftA - first.RowMeans[j]) * (b[startB + j] + shiftB - second.RowMeans[j]);
                offDiagonal += product;
                squares += product * product;
            }

            diagonal += (1 + shiftA - first.RowMeans[i]) * (1 + shiftB - second.RowMeans[i]);
        }

        double count = n;
        double statistic = ((2 * offDiagonal) + diagonal) / count;
        double variance = 2 * squares / 36 / count / (count - 1)
            * 72 * (count - 4) * (count - 5) / count / (count - 1) / (count - 2) / (count - 3);
        double meanA = first.OffDiagonalMean, meanB = second.OffDiagonalMean;
        double mean = (1 + (meanA * meanB) - meanA - meanB) / count;
        return variance > 0 && mean > 0
            ? StatisticalSpecialFunctions.RegularizedGammaQ(mean * mean / variance,
                Math.Max(0, statistic) * mean / (variance * count))
            : 1;
    }

    /// <summary>The Gaussian kernel of one variable, or of several variables together.</summary>
    internal sealed class Kernel
    {
        private readonly double[][] _columns;
        private readonly double _factor;
        private readonly double[]? _stored;
        private readonly double[] _buffer;

        public Kernel(params double[][] columns)
        {
            _columns = columns;
            Samples = columns[0].Length;
            RowMeans = new double[Samples];
            _buffer = Array.Empty<double>();
            IsConstant = columns.All(column => column.All(value => value == column[0]));
            if (IsConstant) return;

            double median = MedianDistance();
            if (!(median > 0) || double.IsInfinity(median) || double.IsInfinity(1 / median))
                throw new InvalidOperationException("Cannot estimate a finite HSIC bandwidth. Rescale the data.");
            _factor = -1 / median;
            bool store = Samples <= StoredSamples;
            var stored = store ? new double[Samples * (Samples - 1) / 2] : Array.Empty<double>();
            if (!store) _buffer = new double[Samples];
            double sum = 0;
            for (int i = 0; i < Samples; i++)
            {
                var row = store ? stored : _buffer;
                int start = store ? Start(i) : 0;
                Fill(i, row, start);
                RowMeans[i] += 1;
                for (int j = 0; j < i; j++)
                {
                    double value = row[start + j];
                    RowMeans[i] += value;
                    RowMeans[j] += value;
                    sum += value;
                }
            }

            for (int i = 0; i < Samples; i++) RowMeans[i] /= Samples;
            Mean = ((2 * sum) + Samples) / Samples / Samples;
            OffDiagonalMean = 2 * sum / Samples / (Samples - 1);
            if (store) _stored = stored;
        }

        public int Samples { get; }

        /// <summary>Whether the variable is constant on the samples that decide the width of the kernel.</summary>
        public bool IsConstant { get; }

        public double[] RowMeans { get; }

        public double Mean { get; }

        public double OffDiagonalMean { get; }

        /// <summary>The kernel values of sample <paramref name="i"/> with all earlier samples, from an offset on.</summary>
        public (double[] Values, int Start) Row(int i)
        {
            if (_stored is not null) return (_stored, Start(i));
            Fill(i, _buffer, 0);
            return (_buffer, 0);
        }

        private static int Start(int i) => i * (i - 1) / 2;

        private void Fill(int i, double[] row, int start)
        {
            for (int j = 0; j < i; j++) row[start + j] = Math.Exp(_factor * Distance(i, j));
        }

        private double Distance(int i, int j)
        {
            double sum = 0;
            foreach (var column in _columns)
            {
                double difference = column[i] - column[j];
                sum += difference * difference;
            }

            return sum;
        }

        private double MedianDistance()
        {
            var distances = new List<double>();
            for (int i = 0; i < Math.Min(Samples, WidthSamples); i++)
                for (int j = 0; j < i; j++)
                    if (Distance(i, j) is > 0 and var distance) distances.Add(distance);
            // A constant prefix says nothing about the remaining observations. In that case use distances
            // from the first sample to every other sample to obtain a bandwidth in linear time.
            if (distances.Count == 0)
            {
                for (int i = WidthSamples; i < Samples; i++)
                    if (Distance(i, 0) is > 0 and var distance) distances.Add(distance);
                if (distances.Count == 0) return 0;
            }
            distances.Sort();
            int middle = distances.Count / 2;
            return distances.Count % 2 == 1 ? distances[middle] : (distances[middle - 1] / 2) + (distances[middle] / 2);
        }
    }
}

/// <summary>A conditional independence test on one data set.</summary>
internal interface IIndependenceTest
{
    /// <summary>Number of variables.</summary>
    int Variables { get; }

    /// <summary>
    /// The p-value of the hypothesis that <paramref name="i"/> and <paramref name="j"/> are independent given the first
    /// <paramref name="count"/> entries of <paramref name="given"/>.
    /// </summary>
    double PValue(int i, int j, int[] given, int count);
}
