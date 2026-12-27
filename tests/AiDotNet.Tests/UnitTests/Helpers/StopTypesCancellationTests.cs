using System.Diagnostics;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Clustering.Base;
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
            // Work that was about to end by itself never reached another check: judge it by the cancelled token below
            finishedBeforeDelay = caught is null && sw.Elapsed < TimeSpan.FromSeconds(1);
            bool cancelled = IsCancelled(caught, cts.Token);
            if (!finishedBeforeDelay) return (cancelled, sw.Elapsed.TotalSeconds, cancelled ? "mid-run cancel" : $"finished without cancel ({caught?.GetType().Name ?? "no exception"})");
        }

        // Work that ends within the delay: a token cancelled beforehand must stop it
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
        return (preCancelled, sw.Elapsed.TotalSeconds, preCancelled ? "pre-cancel" : $"pre-cancel ignored ({preEx?.GetType().Name ?? "no exception"})");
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
    [InlineData("DAGMMDetector")]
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
        "DAGMMDetector" => () => new DAGMMDetector<double>().Fit(x),
        _ => throw new ArgumentOutOfRangeException(nameof(typeName))
    };

    [Fact]
    public void Lifecycle_SaveLoad_Clone_BadInput_AllTenTypes()
    {
        var x = MakeRows(24, 3);
        var y = MakeTargets(x);

        // Clustering / Regression IFullModel types
        var models = new (string Name, IFullModel<double, Matrix<double>, Vector<double>> Model, bool IsSupervised)[]
        {
            ("CURE", new CURE<double>(), false),
            ("LocallyWeightedRegression", new LocallyWeightedRegression<double>(), true),
            ("MeanShift", new MeanShift<double>(), false),
            ("MultilayerPerceptronRegression", new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>> { LayerSizes = [3, 8, 1], MaxEpochs = 10 }), true),
            ("SUBCLU", new SUBCLU<double>(), false),
            ("BIRCH", new BIRCH<double>(), false),
            ("ConsensusClustering", new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumBaseClusterings = 3, NumClusters = 3 }), false),
            ("SpectralClustering", new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3 }), false),
            ("SymbolicRegression", new SymbolicRegression<double>(new SymbolicRegressionOptions { PopulationSize = 10, MaxGenerations = 3 }), true),
        };

        foreach (var (name, model, isSup) in models)
        {
            if (isSup) model.Train(x, y);
            else model.Train(x, new Vector<double>(x.Rows));

            var pred = model.Predict(x);
            Assert.Equal(x.Rows, pred.Length);

            // Save / Load
            var bytes = model.Serialize();
            Assert.NotEmpty(bytes);
            var restored = model.Clone();
            restored.Deserialize(bytes);
            var predRestored = restored.Predict(x);
            Assert.Equal(x.Rows, predRestored.Length);
            for (int i = 0; i < pred.Length; i++) Assert.Equal(pred[i], predRestored[i], 9);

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

    [Theory]
    [InlineData("MeanShift")]
    [InlineData("SUBCLU")]
    [InlineData("BIRCH")]
    [InlineData("ConsensusClustering")]
    [InlineData("SpectralClustering")]
    public void AStoppedSecondFit_LeavesNoHalfTrainedClustering(string typeName)
    {
        var x = MakeRows(60, 3);
        ClusteringBase<double> model = typeName switch
        {
            "MeanShift" => new MeanShift<double>(),
            "SUBCLU" => new SUBCLU<double>(),
            "BIRCH" => new BIRCH<double>(),
            "ConsensusClustering" => new ConsensusClustering<double>(
                new ConsensusClusteringOptions<double> { NumBaseClusterings = 3, NumClusters = 3, Seed = 1 }),
            "SpectralClustering" => new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Seed = 1 }),
            _ => throw new ArgumentOutOfRangeException(nameof(typeName))
        };
        model.Train(x);
        Assert.True(model.IsTrained);

        AssertStops(() => model.Train(MakeRows(80, 3, seed: 7)));

        Assert.False(model.IsTrained);
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
        model.Train(x);
        Assert.Equal(x.Rows, model.Predict(x).Length);
    }

    [Fact]
    public void AStoppedSecondFit_KeepsTheFirstDetectorAndExpression()
    {
        var x = MakeRows(60, 3);
        var other = MakeRows(80, 3, seed: 7);

        var detector = new ABODDetector<double>();
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);
        AssertStops(() => detector.Fit(other));
        Assert.Equal(scores.ToArray(), detector.ScoreAnomalies(x).ToArray());

        var regression = new SymbolicRegression<double>(new SymbolicRegressionOptions { PopulationSize = 10, MaxGenerations = 3 });
        regression.Train(x, MakeTargets(x));
        var predictions = regression.Predict(x);
        int? seed = regression.UsedSeed;
        AssertStops(() => regression.Train(other, MakeTargets(other)));
        Assert.Equal(predictions.ToArray(), regression.Predict(x).ToArray());
        Assert.Equal(seed, regression.UsedSeed);
    }

    [Fact]
    public void ConsensusClustering_StopsWhileItMergesTheCoAssociationMatrix()
    {
        const int rows = 6;
        var distances = new Tensor<double>(new[] { rows, rows });
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < rows; j++) distances[i, j] = Math.Abs(i - j);
        var model = new ConsensusClustering<double>();
        Assert.Equal(rows, model.AgglomerativeCluster(distances, rows, 2, singleLinkage: false).Length);

        AssertStops(() => model.AgglomerativeCluster(distances, rows, 2, singleLinkage: false));
    }

    // The bare exception, not one a parallel loop wrapped: callers let only that one through
    private static void AssertStops(Action action)
    {
        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        Assert.ThrowsAny<OperationCanceledException>(action);
    }
}
