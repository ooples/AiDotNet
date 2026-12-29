using System.Diagnostics;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Helpers;

public class StopTypesCancellationTests
{
    private readonly ITestOutputHelper _output;

    public StopTypesCancellationTests(ITestOutputHelper output) => _output = output;

    private static Matrix<double> MakeRows(int rows, int cols, int seed = 42)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        for (int r = 0; r < rows; r++)
        {
            double center = (r % 3) * 5.0;
            for (int c = 0; c < cols; c++)
                x[r, c] = center + rng.NextDouble();
        }
        return x;
    }

    private static Vector<double> MakeTargets(Matrix<double> x)
    {
        var y = new Vector<double>(x.Rows);
        for (int r = 0; r < x.Rows; r++)
            y[r] = x[r, 0] - 2.0 * x[r, 1] + 0.5 * x[r, 2];
        return y;
    }

    private static bool IsCancelled(Exception? ex, CancellationToken token)
        => ex is OperationCanceledException || (ex is AggregateException agg && BuildCancellation.Caused(agg, token));

    private async Task<(bool Cancelled, double Seconds, string Note)> MeasureCancelLatencyAsync(Action work, int delayMs = 50)
    {
        using var cts = new CancellationTokenSource();
        var sw = new Stopwatch();
        Exception? caught = null;

        var task = Task.Run(() =>
        {
            using var scope = BuildCancellation.Enter(cts.Token);
            try
            {
                work();
            }
            catch (Exception ex)
            {
                caught = ex;
            }
        });

        var finishedBeforeDelay = await Task.WhenAny(task, Task.Delay(delayMs)) == task;
        if (!finishedBeforeDelay)
        {
            sw.Start();
            cts.Cancel();
            var completed = await Task.WhenAny(task, Task.Delay(TimeSpan.FromSeconds(60))) == task;
            sw.Stop();
            if (!completed)
            {
                return (false, sw.Elapsed.TotalSeconds, "TIMEOUT (>60s after cancel)");
            }
            if (IsCancelled(caught, cts.Token))
            {
                return (true, sw.Elapsed.TotalSeconds, "mid-run cancel");
            }
            if (caught is not null)
            {
                return (false, sw.Elapsed.TotalSeconds, $"finished without cancel ({caught.GetType().Name})");
            }
            // Worker completed normally during the delay/cancel race; fall through to pre-cancel verification.
        }
        else if (caught is not null)
        {
            return (false, sw.Elapsed.TotalSeconds, $"failed before cancellation: {caught}");
        }

        // Work finished before cancellation took effect; verify pre-cancelled token stops immediately
        using var preCts = new CancellationTokenSource();
        preCts.Cancel();
        sw.Restart();
        Exception? preEx = null;
        using (BuildCancellation.Enter(preCts.Token))
        {
            try { work(); } catch (Exception ex) { preEx = ex; }
        }
        sw.Stop();
        bool preCancelled = IsCancelled(preEx, preCts.Token);
        return (preCancelled, sw.Elapsed.TotalSeconds, preCancelled ? $"fast (<{delayMs}ms); pre-cancel" : $"pre-cancel ignored ({preEx?.GetType().Name ?? "no exception"})");
    }

    [Theory]
    [InlineData("CURE")]
    [InlineData("LocallyWeightedRegression")]
    [InlineData("MeanShift")]
    [InlineData("MultilayerPerceptronRegression")]
    [InlineData("SUBCLU")]
    [InlineData("ABODDetector")]
    [InlineData("BIRCH")]
    [InlineData("ConsensusClustering")]
    [InlineData("SpectralClustering")]
    [InlineData("SymbolicRegression")]
    public async Task CancelLatency_1k_And_10k_Rows(string typeName)
    {
        var x1k = MakeRows(1_000, 3);
        var y1k = MakeTargets(x1k);
        var x10k = MakeRows(10_000, 3);
        var y10k = MakeTargets(x10k);

        int delayMs = typeName == "BIRCH" ? 5 : 50;
        var r1k = await MeasureCancelLatencyAsync(CreateWork(typeName, x1k, y1k), delayMs);
        var r10k = await MeasureCancelLatencyAsync(CreateWork(typeName, x10k, y10k), delayMs);

        _output.WriteLine($"RESULT | {typeName} | 1k: {r1k.Seconds:F4}s ({r1k.Note}) | 10k: {r10k.Seconds:F4}s ({r10k.Note})");
        Assert.True(r1k.Cancelled, $"{typeName} @ 1k rows did not cancel: {r1k.Note}");
        Assert.True(r10k.Cancelled, $"{typeName} @ 10k rows did not cancel: {r10k.Note}");
    }

    private static Action CreateWork(string typeName, Matrix<double> x, Vector<double> y) => typeName switch
    {
        "CURE" => () => new CURE<double>().Train(x),
        "LocallyWeightedRegression" => () =>
        {
            var m = new LocallyWeightedRegression<double>();
            m.Train(x, y);
            m.Predict(x);
        },
        "MeanShift" => () => new MeanShift<double>().Train(x),
        "MultilayerPerceptronRegression" => () => new MultilayerPerceptronRegression<double>(
            new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>> { LayerSizes = [3, 16, 1], MaxEpochs = 500 }).Train(x, y),
        "SUBCLU" => () => new SUBCLU<double>().Train(x),
        "ABODDetector" => () => new ABODDetector<double>().Fit(x),
        "BIRCH" => () => new BIRCH<double>().Train(x),
        "ConsensusClustering" => () => new ConsensusClustering<double>().Train(x),
        "SpectralClustering" => () => new SpectralClustering<double>().Train(x),
        "SymbolicRegression" => () => new SymbolicRegression<double>().Train(x, y),
        _ => throw new ArgumentOutOfRangeException(nameof(typeName))
    };

    [Fact]
    public void Lifecycle_SaveLoad_Clone_BadInput_AllTenTypes()
    {
        var x = MakeRows(24, 3);
        var y = MakeTargets(x);
        var empty = new Matrix<double>(0, 3);

        // Clustering / Regression IFullModel types
        var models = new (string Name, Func<IFullModel<double, Matrix<double>, Vector<double>>> Create, bool IsSupervised)[]
        {
            ("CURE", () => new CURE<double>(), false),
            ("LocallyWeightedRegression", () => new LocallyWeightedRegression<double>(), true),
            ("MeanShift", () => new MeanShift<double>(), false),
            ("MultilayerPerceptronRegression", () => new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>> { LayerSizes = [3, 8, 1], MaxEpochs = 10 }), true),
            ("SUBCLU", () => new SUBCLU<double>(), false),
            ("BIRCH", () => new BIRCH<double>(), false),
            ("ConsensusClustering", () => new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumBaseClusterings = 3, NumClusters = 3 }), false),
            ("SpectralClustering", () => new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3 }), false),
            ("SymbolicRegression", () => new SymbolicRegression<double>(new SymbolicRegressionOptions { PopulationSize = 10, MaxGenerations = 3 }), true),
        };

        foreach (var (name, create, isSup) in models)
        {
            var model = create();
            if (isSup) model.Train(x, y);
            else model.Train(x, new Vector<double>(x.Rows));

            var pred = model.Predict(x);
            Assert.Equal(x.Rows, pred.Length);

            // Clone independently of deserialization
            var cloned = model.Clone();
            var predCloned = cloned.Predict(x);
            Assert.Equal(x.Rows, predCloned.Length);
            for (int i = 0; i < pred.Length; i++)
                Assert.Equal(pred[i], predCloned[i], 10);

            // Save / Load into a fresh instance independently of Clone
            var bytes = model.Serialize();
            Assert.NotEmpty(bytes);
            var restored = create();
            restored.Deserialize(bytes);
            var predRestored = restored.Predict(x);
            Assert.Equal(x.Rows, predRestored.Length);
            for (int i = 0; i < pred.Length; i++)
                Assert.Equal(pred[i], predRestored[i], 10);

            // Bad input
            if (name == "SymbolicRegression")
                Assert.ThrowsAny<Exception>(() => model.Predict(new Matrix<double>(2, 0)));
            else
                Assert.ThrowsAny<Exception>(() => model.Predict(new Matrix<double>(2, 99)));
            _output.WriteLine($"LIFECYCLE OK | {name}");
        }

        // ABODDetector (AnomalyDetectorBase)
        var abod = new ABODDetector<double>();
        Assert.Throws<ArgumentException>(() => abod.Fit(new Matrix<double>(2, 3)));
        abod.Fit(x);
        var scores = abod.ScoreAnomalies(x);
        Assert.Equal(x.Rows, scores.Length);
        _output.WriteLine("LIFECYCLE OK | ABODDetector");
    }
}
