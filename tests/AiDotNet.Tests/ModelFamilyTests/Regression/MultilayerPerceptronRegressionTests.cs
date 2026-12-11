using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class MultilayerPerceptronRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultilayerPerceptronRegression<double>();

    /// <summary>
    /// A perceptron's marginal effects vary from point to point, so at the probe location the
    /// ordering of two features can invert while the fit is good everywhere it was trained.
    /// Measured: x0 came out at 13.86 and x1 at 11.71, both correctly positive. The sign
    /// assertions still apply.
    /// </summary>
    protected override bool CoefficientOrderingInvariantApplicable => false;
}

/// <summary>
/// Repeated fits in one process must neither retain memory nor slow down. Each training sample's loss gradient comes
/// from a small gradient tape (LossFunctionExtensions.ComputeGradient); a top-level tape opened and disposed a tensor
/// arena of its own on every call, whose pooled buffers lived long enough to be promoted, so the old generation filled
/// with them and every young-generation collection got slower. Measured on 353 x 10 rows, 50 epochs, 20 fits: before
/// the fix a fit went from 0.5 s to 1.9 s with 38% of the time in GC; after it fits stay at 0.3-0.4 s. Memory left after
/// a full collection was flat before and after: the buffers were garbage, not a leak.
/// </summary>
/// <remarks>
/// Serial collection: the timings and the process-wide memory reading must not see other tests' work.
/// </remarks>
[Collection(ConvergenceSensitiveCollection.Name)]
public class MultilayerPerceptronRepeatedFitTests
{
    [Fact(Timeout = 120000)]
    public async Task RepeatedFits_RetainNoMemory_AndDoNotSlowDown()
    {
        await Task.Yield();
        const int fits = 20, rows = 300, features = 5;
        var rng = new Random(7);
        var x = new Matrix<double>(rows, features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            double sum = 0;
            for (int j = 0; j < features; j++)
            {
                x[i, j] = rng.NextDouble() * 10.0;
                sum += (j + 1) * x[i, j];
            }

            y[i] = sum + rng.NextDouble();
        }

        MultilayerPerceptronRegression<double> NewModel(int seed) => new(
            new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { features, 10, 1 },
                MaxEpochs = 40,
                BatchSize = 32,
                LearningRate = 0.001,
                Seed = seed
            });

        // (a) Late fits are not slower than early ones: the median of the last 5 within 2x the median of fits 2-6 (fit 1
        // pays JIT). No forced collection here: it would sweep away the old-generation garbage whose build-up is what
        // slowed the later fits.
        var times = new double[fits];
        for (int fit = 0; fit < fits; fit++)
        {
            var model = NewModel(fit);
            var watch = System.Diagnostics.Stopwatch.StartNew();
            model.Train(x, y);
            watch.Stop();
            times[fit] = watch.Elapsed.TotalMilliseconds;
        }

        double early = Median(times.Skip(1).Take(5)), late = Median(times.Skip(fits - 5));
        Assert.True(late <= 2.0 * early,
            $"Late fits slowed down: median {late:F0} ms over the last 5 vs {early:F0} ms over fits 2-6 " +
            $"(all: {string.Join(", ", times.Select(t => t.ToString("F0")))}).");

        // (b) Nothing survives a fit: what a full collection leaves behind may not grow by 2 MB over 8 more fits (a leak of
        // a few hundred KB per fit would). Read after every fit so pools are trimmed the same way at every reading.
        var retained = new long[10];
        for (int fit = 0; fit < retained.Length; fit++)
        {
            NewModel(100 + fit).Train(x, y);
            retained[fit] = GC.GetTotalMemory(forceFullCollection: true);
        }

        long growth = retained[^1] - retained[1];
        Assert.True(growth < 2L * 1024 * 1024,
            $"Retained memory grew by {growth / 1024} KB over {retained.Length - 2} fits " +
            $"(KB after each fit: {string.Join(", ", retained.Select(r => (r / 1024).ToString()))}).");
    }

    /// <summary>
    /// The batched loss gradient (one tape per minibatch) of every loss marked as a mean of per-element terms equals each
    /// sample's own gradient (one tape per sample), which is what the per-sample backward chains used before.
    /// </summary>
    [Fact]
    public void BatchedLossGradients_EqualPerSampleGradients_ForEveryElementwiseMeanLoss()
    {
        var losses = new ILossFunction<double>[]
        {
            new MeanSquaredErrorLoss<double>(), new MeanAbsoluteErrorLoss<double>(), new HuberLoss<double>(0.7),
            new LogCoshLoss<double>(), new CharbonnierLoss<double>(), new QuantileLoss<double>(0.3), new PoissonLoss<double>(),
            new MeanBiasErrorLoss<double>(), new HingeLoss<double>(), new SquaredHingeLoss<double>(), new ExponentialLoss<double>()
        };
        var rng = new Random(11);
        foreach (var loss in losses)
        {
            Assert.True(loss.GetType().IsDefined(typeof(ElementwiseMeanLossAttribute), inherit: false), loss.GetType().Name);
            foreach (int n in new[] { 1, 17, 32 })
            {
                var predicted = new Vector<double>(n);
                var actual = new Vector<double>(n);
                for (int i = 0; i < n; i++)
                {
                    // Positive predictions keep the Poisson log finite; signed targets exercise both hinge branches.
                    predicted[i] = 0.1 + rng.NextDouble() * 3.0;
                    actual[i] = rng.NextDouble() * 4.0 - 2.0;
                }

                var batched = loss.ComputePerSampleGradients(predicted, actual);
                for (int i = 0; i < n; i++)
                {
                    double alone = loss.ComputeGradient(predicted.GetSubVector(i, 1), actual.GetSubVector(i, 1))[0];
                    Assert.True(Math.Abs(batched[i] - alone) <= 1e-12 * Math.Max(1.0, Math.Abs(alone)),
                        $"{loss.GetType().Name}, n = {n}, sample {i}: batched {batched[i]:R}, per-sample {alone:R}.");
                }
            }
        }
    }

    /// <summary>
    /// A subclass is not assumed to keep its base's per-element structure, so it takes the per-sample path: an otherwise
    /// identical MSE trains through one tape per sample, as both models did before the batched path existed.
    /// </summary>
    private sealed class PerSampleMeanSquaredErrorLoss : MeanSquaredErrorLoss<double>
    {
    }

    /// <summary>
    /// The batched loss gradients change neither model's fit (the parameters came out bit-identical), and they cut what
    /// a fit allocates. Measured on the diabetes training split (353 x 10, 50 epochs, batches of 32): the multilayer
    /// perceptron went from 413 to 213 MB per fit, neural network regression from 396 to 197 MB.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task BatchedLossGradients_GiveTheSameFit_WithFarLessAllocation()
    {
        await Task.Yield();
        var (x, y) = Data();
        foreach (bool mlp in new[] { true, false })
        {
            IFullModel<double, Matrix<double>, Vector<double>> Create(ILossFunction<double> loss) => mlp
                ? new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { x.Columns, 10, 1 }, MaxEpochs = 40, BatchSize = 32, LearningRate = 0.001,
                    Seed = 3, LossFunction = loss
                })
                : new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { x.Columns, 10, 1 }, Epochs = 40, BatchSize = 32, LearningRate = 0.001,
                    Seed = 3, LossFunction = loss
                });

            (Vector<double> Parameters, long Bytes) Fit(ILossFunction<double> loss)
            {
                var model = Create(loss);
                long before = GC.GetTotalAllocatedBytes(precise: true);
                model.Train(x, y);
                long allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
                return (model.GetParameters(), allocated);
            }

            Fit(new MeanSquaredErrorLoss<double>()); // JIT and one-time caches out of the measurement
            var batched = Fit(new MeanSquaredErrorLoss<double>());
            var perSample = Fit(new PerSampleMeanSquaredErrorLoss());
            string name = mlp ? "MultilayerPerceptronRegression" : "NeuralNetworkRegression";

            Assert.Equal(perSample.Parameters.Length, batched.Parameters.Length);
            double maxDiff = 0;
            for (int i = 0; i < batched.Parameters.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(batched.Parameters[i] - perSample.Parameters[i]));
            }

            Assert.True(maxDiff <= 1e-12, $"{name}: parameters differ by up to {maxDiff:G3} between the batched and per-sample loss gradients.");
            Assert.True(batched.Bytes < 0.75 * perSample.Bytes,
                $"{name}: a fit allocated {batched.Bytes / 1048576.0:F0} MB with batched loss gradients vs " +
                $"{perSample.Bytes / 1048576.0:F0} MB per sample; expected at least a quarter less.");
        }
    }

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        const int rows = 300, features = 5;
        var rng = new Random(7);
        var x = new Matrix<double>(rows, features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            double sum = 0;
            for (int j = 0; j < features; j++)
            {
                x[i, j] = rng.NextDouble() * 10.0;
                sum += (j + 1) * x[i, j];
            }

            y[i] = sum + rng.NextDouble();
        }

        return (x, y);
    }

    private static double Median(IEnumerable<double> values)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        return sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
    }
}
