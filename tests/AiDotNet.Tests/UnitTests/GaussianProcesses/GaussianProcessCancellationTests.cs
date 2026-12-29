using System.Diagnostics;
using AiDotNet.GaussianProcesses;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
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

    private sealed class CancellingKernel : IKernelFunction<double>
    {
        private readonly GaussianKernel<double> _inner = new GaussianKernel<double>(1.0);
        private readonly CancellationTokenSource _source;
        private int _remaining;

        public CancellingKernel(CancellationTokenSource source, int cancelAfter = 3)
        {
            _source = source;
            _remaining = cancelAfter;
        }

        public double Calculate(Vector<double> x1, Vector<double> x2)
        {
            double value = _inner.Calculate(x1, x2);
            if (Interlocked.Decrement(ref _remaining) == 0)
                _source.Cancel();
            return value;
        }

        public void AssertCheckpointReached() => Assert.True(_remaining <= 0 && _source.IsCancellationRequested);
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
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new StudentTGaussianProcess<double>(
            kernel,
            maxIterations: 200);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
    }

    [Fact]
    public void HeteroscedasticGaussianProcess_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(250);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new HeteroscedasticGaussianProcess<double>(
            kernel,
            maxIterations: 200);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
        Assert.Throws<InvalidOperationException>(() => gp.Predict(x.GetRow(0)));
    }

    [Fact]
    public void VariationalGaussianProcess_Gaussian_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(250);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new VariationalGaussianProcess<double>(
            kernel,
            likelihood: VGPLikelihood.Gaussian);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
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

        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new VariationalGaussianProcess<double>(
            kernel,
            likelihood: VGPLikelihood.Bernoulli,
            maxIterations: 5000);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
    }

    [Fact]
    public void SparseGaussianProcess_CancelsPromptly_WhenCancelled()
    {
        var (x, y) = CreateDataset(400);
        var gp = new SparseGaussianProcess<double>(new GaussianKernel<double>(1.0));

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
    }

    [Fact]
    public void SparseVariationalGaussianProcess_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(120);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new SparseVariationalGaussianProcess<double>(
            kernel,
            numInducingPoints: 30,
            maxIterations: 1000);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
    }

    [Fact]
    public void GaussianProcessClassifier_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, rawY) = CreateDataset(300);
        var y = new Vector<double>(rawY.Length);
        for (int i = 0; i < rawY.Length; i++)
        {
            y[i] = rawY[i] > 0 ? 1.0 : 0.0;
        }

        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gpc = new GaussianProcessClassifier<double>(
            kernel,
            maxIterations: 500);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gpc.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
        Assert.Throws<InvalidOperationException>(() => gpc.Predict(x.GetRow(0)));
        Assert.Throws<InvalidOperationException>(() => gpc.PredictProbabilities(x));
    }

    [Fact]
    public void MultiOutputGaussianProcess_CancelsPromptly_WhenCancelled()
    {
        var (x, y) = CreateDataset(200);
        var Y = new Matrix<double>(y.Length, 2);
        for (int i = 0; i < y.Length; i++)
        {
            Y[i, 0] = y[i];
            Y[i, 1] = -y[i];
        }

        var gp = new MultiOutputGaussianProcess<double>(new GaussianKernel<double>(1.0));

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(() => gp.FitMultiOutput(x, Y), cts.Token);
    }

    [Fact]
    public void MultiTaskGaussianProcess_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(80);
        var Y = new Matrix<double>(y.Length, 2);
        for (int i = 0; i < y.Length; i++)
        {
            Y[i, 0] = y[i];
            Y[i, 1] = y[i] * 0.5;
        }

        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new MultiTaskGaussianProcess<double>(
            kernel,
            numTasks: 2,
            hyperparameterOptimizationSteps: 500);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, Y), cts.Token);
        kernel.AssertCheckpointReached();
    }

    [Fact]
    public void DeepGaussianProcess_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(100);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new DeepGaussianProcess<double>(
            kernel,
            numLayers: 2,
            hiddenWidth: 3,
            numInducingPoints: 20);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
        Assert.Throws<InvalidOperationException>(() => gp.Predict(x.GetRow(0)));
    }

    [Fact]
    public void GPWithMCMC_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, y) = CreateDataset(60);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gp = new GPWithMCMC<double>(
            kernel,
            numSamples: 500,
            burnIn: 200,
            thinning: 2,
            seed: 42);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);
        kernel.AssertCheckpointReached();
    }

    [Fact]
    public void BayesianGPLVM_CancelsPromptly_WhenCancelledMidFit()
    {
        var (x, _) = CreateDataset(80, cols: 5);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);
        var gplvm = new BayesianGPLVM<double>(
            kernel,
            latentDimensions: 2,
            numInducingPoints: 15,
            maxIterations: 500);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gplvm.Fit(x), cts.Token);
        kernel.AssertCheckpointReached();
        Assert.False(gplvm.IsFitted);
        Assert.Throws<InvalidOperationException>(() => gplvm.Transform(x));
    }

    [Fact]
    public void GPWithMCMC_CancelledDuringFinalSample_RejectsPredictionUntilRefit()
    {
        const int rows = 8;
        var (x, y) = CreateDataset(rows);
        using var cts = new CancellationTokenSource();
        // Each fit evaluates one upper triangle for the base kernel and one for the only sample.
        var kernel = new CancellingKernel(cts, cancelAfter: 4 * rows * (rows + 1) / 2);
        var gp = new GPWithMCMC<double>(kernel, numSamples: 1, burnIn: 1, thinning: 1, seed: 42);
        gp.Fit(x, y);
        Assert.True(gp.IsTrained);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.Fit(x, y), cts.Token);

        kernel.AssertCheckpointReached();
        Assert.False(gp.IsTrained);
        Assert.Throws<InvalidOperationException>(() => gp.Predict(x.GetRow(0)));
        gp.Fit(x, y);
        Assert.True(gp.IsTrained);
        _ = gp.Predict(x.GetRow(0));
    }

    [Fact]
    public void SparseGaussianProcess_CancelledKernelUpdate_RejectsPrediction()
    {
        var (x, y) = CreateDataset(12);
        var gp = new SparseGaussianProcess<double>(new GaussianKernel<double>(1.0));
        gp.Fit(x, y);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.UpdateKernel(kernel), cts.Token);

        kernel.AssertCheckpointReached();
        Assert.Throws<InvalidOperationException>(() => gp.Predict(x.GetRow(0)));
    }

    [Fact]
    public void GaussianProcessClassifier_CancelledBeforeKernelUpdate_PreservesFit()
    {
        var (x, _) = CreateDataset(6);
        var y = new Vector<double>(new[] { 0.0, 1.0, 0.0, 1.0, 0.0, 1.0 });
        var gp = new GaussianProcessClassifier<double>(new GaussianKernel<double>(1.0), maxIterations: 3);
        gp.Fit(x, y);
        var expected = gp.Predict(x.GetRow(0));
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.UpdateKernel(new GaussianKernel<double>(0.1)), cts.Token);

        Assert.Equal(expected, gp.Predict(x.GetRow(0)));
    }

    [Fact]
    public void MultiOutputGaussianProcess_CancelledKernelUpdate_RejectsPrediction()
    {
        var (x, _) = CreateDataset(8);
        var (targets, _) = CreateDataset(8, cols: 2);
        var gp = new MultiOutputGaussianProcess<double>(new GaussianKernel<double>(1.0),
            noiseVariance: 0.01, hyperparameterOptimizationSteps: 0);
        gp.FitMultiOutput(x, targets);
        using var cts = new CancellationTokenSource();
        var kernel = new CancellingKernel(cts);

        using (BuildCancellation.Enter(cts.Token))
            AssertCancelsPromptly(() => gp.UpdateKernel(kernel), cts.Token);

        kernel.AssertCheckpointReached();
        Assert.Throws<InvalidOperationException>(() => gp.PredictMultiOutput(x.GetRow(0)));
    }

    [Fact]
    public void HyperparameterOptimizer_GridSearch_CancelsPromptly_WhenCancelled()
    {
        var optimizer = new HyperparameterOptimizer<double>(maxIterations: 1000);
        var grid = new Dictionary<string, double[]>
        {
            ["lengthScale"] = new[] { 0.1, 0.5, 1.0, 2.0, 5.0 },
            ["noise"] = new[] { 0.01, 0.1, 1.0 }
        };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelsPromptly(
            () => optimizer.GridSearch(grid, _ => 0.0),
            cts.Token);
    }
}
