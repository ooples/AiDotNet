using System.Diagnostics;
using AiDotNet.GaussianProcesses;
using AiDotNet.Helpers;
using AiDotNet.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.GaussianProcesses;

/// <summary>
/// Verifies that Gaussian Process models cooperatively observe <see cref="BuildCancellation"/>
/// and cancel promptly during fitting.
/// </summary>
public class GaussianProcessCancellationTests
{
    private static (Matrix<double> X, Vector<double> y) CreateDataset(int rows, int cols = 3)
    {
        var rng = new Random(42);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int r = 0; r < rows; r++)
        {
            double sum = 0;
            for (int c = 0; c < cols; c++)
            {
                double val = (rng.NextDouble() * 4.0) - 2.0;
                x[r, c] = val;
                sum += val;
            }

            y[r] = Math.Sin(sum) + (0.05 * (rng.NextDouble() - 0.5));
        }

        return (x, y);
    }

    private static void AssertCancelsPromptly(Action action, CancellationToken token, double maxSeconds = 2.0)
    {
        var sw = Stopwatch.StartNew();
        var error = Record.Exception(action);
        sw.Stop();

        Assert.True(
            error is OperationCanceledException ||
            (error is AggregateException agg && BuildCancellation.Caused(agg, token)),
            $"Expected cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
        Assert.True(
            sw.Elapsed.TotalSeconds < maxSeconds,
            $"Cancellation took {sw.Elapsed.TotalSeconds:F2}s (limit {maxSeconds:F2}s).");
    }

    [Fact]
    public void StandardGaussianProcess_CancelsPromptly_WhenCancelled()
    {
        var (x, y) = CreateDataset(400);
        var gp = new StandardGaussianProcess<double>(new GaussianKernel<double>(1.0));

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
    }

    [Fact]
    public void StudentTGaussianProcess_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(80);
        var gp = new StudentTGaussianProcess<double>(
            new GaussianKernel<double>(1.0),
            maxIterations: 200);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
    }

    [Fact]
    public void HeteroscedasticGaussianProcess_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(120);
        var gp = new HeteroscedasticGaussianProcess<double>(
            new GaussianKernel<double>(1.0),
            maxIterations: 200);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
    }

    [Fact]
    public void VariationalGaussianProcess_Gaussian_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(250);
        var gp = new VariationalGaussianProcess<double>(
            new GaussianKernel<double>(1.0),
            likelihood: VGPLikelihood.Gaussian);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
    }

    [Fact]
    public void VariationalGaussianProcess_Bernoulli_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, rawY) = CreateDataset(80);
        var y = new Vector<double>(rawY.Length);
        for (int i = 0; i < rawY.Length; i++)
        {
            y[i] = rawY[i] > 0 ? 1.0 : 0.0;
        }

        var gp = new VariationalGaussianProcess<double>(
            new GaussianKernel<double>(1.0),
            likelihood: VGPLikelihood.Bernoulli,
            maxIterations: 5000);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
    }
}
