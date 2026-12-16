using System.Threading.Tasks;
using System;
using AiDotNet.UncertaintyQuantification.Calibration;
using Xunit;

namespace AiDotNet.Tests.UnitTests.UncertaintyQuantification;

/// <summary>
/// Issue #2917: TemperatureScaling.Calibrate must minimize the validation NLL to convergence with its default
/// arguments (Guo et al. 2017), not stop after 100 fixed small steps.
/// </summary>
public class TemperatureScalingConvergenceTests
{
    private static (Matrix<double> Logits, int[] Labels) Data(int n, int k, double trueTemperature, int seed)
    {
        var random = new Random(seed);
        var logits = new Matrix<double>(n, k);
        var labels = new int[n];
        var p = new double[k];
        for (int i = 0; i < n; i++)
        {
            double max = double.NegativeInfinity;
            for (int c = 0; c < k; c++)
            {
                double u1 = 1.0 - random.NextDouble();
                double u2 = random.NextDouble();
                logits[i, c] = 3.0 * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
                max = Math.Max(max, logits[i, c] / trueTemperature);
            }

            double sum = 0;
            for (int c = 0; c < k; c++)
            {
                p[c] = Math.Exp(logits[i, c] / trueTemperature - max);
                sum += p[c];
            }

            double r = random.NextDouble() * sum;
            int label = k - 1;
            for (int c = 0; c < k; c++)
            {
                r -= p[c];
                if (r <= 0)
                {
                    label = c;
                    break;
                }
            }

            labels[i] = label;
        }

        return (logits, labels);
    }

    private static double Nll(Matrix<double> logits, int[] labels, double temperature)
    {
        double total = 0;
        for (int i = 0; i < logits.Rows; i++)
        {
            double max = double.NegativeInfinity;
            for (int c = 0; c < logits.Columns; c++) max = Math.Max(max, logits[i, c] / temperature);
            double sum = 0;
            for (int c = 0; c < logits.Columns; c++) sum += Math.Exp(logits[i, c] / temperature - max);
            total += max + Math.Log(sum) - logits[i, labels[i]] / temperature;
        }

        return total / logits.Rows;
    }

    /// <summary>Golden-section search for the NLL minimizer (as scipy.optimize.minimize_scalar), the reference.</summary>
    private static double GoldenSection(Func<double, double> f, double a, double b)
    {
        double g = (Math.Sqrt(5) - 1) / 2;
        double c = b - g * (b - a), d = a + g * (b - a);
        while (b - a > 1e-10)
        {
            if (f(c) < f(d)) b = d; else a = c;
            c = b - g * (b - a);
            d = a + g * (b - a);
        }

        return (a + b) / 2;
    }

    [Fact(Timeout = 120000)]
    public async Task Calibrate_DefaultArguments_ReachesNllMinimizer()
    {
        await Task.Yield();
        var (logits, labels) = Data(3000, 4, 3.0, 11);
        double reference = GoldenSection(t => Nll(logits, labels, t), 0.05, 20.0);

        var scaling = new TemperatureScaling<double>();
        scaling.Calibrate(logits, new Vector<int>(labels));

        Assert.InRange(reference, 2.5, 3.7);
        Assert.Equal(reference, scaling.Temperature, 5);
        Assert.True(Nll(logits, labels, scaling.Temperature) <= Nll(logits, labels, reference) + 1e-10);
    }

    [Fact(Timeout = 120000)]
    public async Task Calibrate_OverconfidentAndUnderconfident_BothConverge()
    {
        await Task.Yield();
        foreach (double trueTemperature in new[] { 0.5, 6.0 })
        {
            var (logits, labels) = Data(2000, 5, trueTemperature, 3);
            double reference = GoldenSection(t => Nll(logits, labels, t), 0.05, 50.0);
            var scaling = new TemperatureScaling<double>();
            scaling.Calibrate(logits, new Vector<int>(labels));
            Assert.Equal(reference, scaling.Temperature, 4);
        }
    }

    [Theory(Timeout = 60000)]
    [InlineData(0.0, -50.0, 45.511961)]                    // near-flat curvature: the Newton step overshoots beta = 0
    [InlineData(100000000.125, 100000000.0, 0.11377990)]   // large common offset: moments must be centered
    [InlineData(0.125, 0.0, 0.11377990)]
    public async Task Calibrate_HardCases_ReachScipyMinimizer(double first, double second, double expected)
    {
        await Task.Yield();
        var logits = new Matrix<double>(4, 2);
        for (int i = 0; i < 4; i++)
        {
            logits[i, 0] = first;
            logits[i, 1] = second;
        }

        // Reference: scipy.optimize.minimize_scalar on the mean NLL in log T.
        var scaling = new TemperatureScaling<double>();
        scaling.Calibrate(logits, new Vector<int>(new[] { 0, 0, 0, 1 }));
        Assert.Equal(expected, scaling.Temperature, 4);
    }
}
