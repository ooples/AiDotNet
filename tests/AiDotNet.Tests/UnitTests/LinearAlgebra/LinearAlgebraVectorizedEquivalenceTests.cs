using System;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LinearAlgebra;

/// <summary>
/// The confusion-matrix summaries now sum through engine reductions and the FFT runs on the engine's transform.
/// These compare them with direct double computations, for float and double.
/// </summary>
public class LinearAlgebraVectorizedEquivalenceTests
{
    // counts[predicted, actual]
    private static readonly int[,] Counts = { { 7, 2, 1 }, { 3, 9, 2 }, { 0, 4, 6 } };

    [Fact]
    public void ConfusionMatrixSummaries_Double_MatchReference() => AssertSummaries<double>(1e-12);

    [Fact]
    public void ConfusionMatrixSummaries_Float_MatchReference() => AssertSummaries<float>(1e-5);

    [Theory]
    [InlineData(8)]
    [InlineData(6)]
    public void FftRoundTrip_Double_MatchesDft(int n) => AssertFft<double>(n, v => v, 1e-9);

    [Theory]
    [InlineData(8)]
    [InlineData(6)]
    public void FftRoundTrip_Float_MatchesDft(int n) => AssertFft<float>(n, v => (float)v, 1e-4);

    private static void AssertSummaries<T>(double tolerance)
    {
        var matrix = new ConfusionMatrix<T>(3);
        for (int p = 0; p < 3; p++)
            for (int a = 0; a < 3; a++)
                for (int c = 0; c < Counts[p, a]; c++) matrix.Increment(p, a);

        double total = 0, trace = 0;
        var rows = new double[3];
        var cols = new double[3];
        for (int p = 0; p < 3; p++)
        {
            for (int a = 0; a < 3; a++)
            {
                total += Counts[p, a];
                rows[p] += Counts[p, a];
                cols[a] += Counts[p, a];
                if (p == a) trace += Counts[p, a];
            }
        }

        double sumPkTk = 0, sumPk2 = 0, sumTk2 = 0, expected = 0;
        for (int k = 0; k < 3; k++)
        {
            sumPkTk += rows[k] * cols[k];
            sumPk2 += rows[k] * rows[k];
            sumTk2 += cols[k] * cols[k];
            expected += rows[k] * cols[k] / total;
        }

        double accuracy = trace / total;
        double mcc = (trace * total - sumPkTk) / Math.Sqrt((total * total - sumPk2) * (total * total - sumTk2));
        double pe = expected / total;
        double kappa = (accuracy - pe) / (1 - pe);

        Assert.Equal(accuracy, Convert.ToDouble(matrix.GetAccuracy()), tolerance);
        Assert.Equal(mcc, Convert.ToDouble(matrix.GetMatthewsCorrelationCoefficient()), tolerance);
        Assert.Equal(kappa, Convert.ToDouble(matrix.GetCohenKappa()), tolerance);
        Assert.Equal(rows[0] - Counts[0, 0], Convert.ToDouble(matrix.GetFalsePositives(0)), tolerance);
        Assert.Equal(cols[1] - Counts[1, 1], Convert.ToDouble(matrix.GetFalseNegatives(1)), tolerance);
        Assert.Equal(total - rows[2] - cols[2] + Counts[2, 2], Convert.ToDouble(matrix.GetTrueNegatives(2)), tolerance);
    }

    private static void AssertFft<T>(int n, Func<double, T> convert, double tolerance)
    {
        var rng = new Random(2490);
        var signal = new double[n];
        for (int i = 0; i < n; i++) signal[i] = rng.NextDouble() * 2 - 1;

        var fft = new FastFourierTransform<T>();
        var spectrum = fft.Forward(new Vector<T>(Array.ConvertAll(signal, v => convert(v))));
        for (int k = 0; k < n; k++)
        {
            double re = 0, im = 0;
            for (int t = 0; t < n; t++)
            {
                double angle = -2 * Math.PI * k * t / n;
                re += signal[t] * Math.Cos(angle);
                im += signal[t] * Math.Sin(angle);
            }

            Assert.Equal(re, Convert.ToDouble(spectrum[k].Real), tolerance);
            Assert.Equal(im, Convert.ToDouble(spectrum[k].Imaginary), tolerance);
        }

        var restored = fft.Inverse(spectrum);
        for (int i = 0; i < n; i++) Assert.Equal(signal[i], Convert.ToDouble(restored[i]), tolerance);
    }
}
