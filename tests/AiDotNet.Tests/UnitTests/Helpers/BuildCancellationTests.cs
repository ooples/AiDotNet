using System.Runtime.CompilerServices;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>A cancelled build ends inside the training of a model whose Train method takes no token.</summary>
public class BuildCancellationTests
{
    private static Matrix<double> Rows(int rows, int columns)
    {
        var random = new Random(5);
        var x = new Matrix<double>(rows, columns);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++) x[r, c] = random.NextDouble() + (r % 3 * 4);
        return x;
    }

    private static Vector<double> Targets(Matrix<double> x)
    {
        var y = new Vector<double>(x.Rows);
        for (int r = 0; r < x.Rows; r++) y[r] = x[r, 0] - (2 * x[r, 1]);
        return y;
    }

    [Fact]
    public void TrainingStopsWhenTheBuildIsCancelled()
    {
        var x = Rows(60, 3);
        new MultilayerPerceptronRegression<double>().Train(x, Targets(x)); // outside a build nothing stops it

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        AssertCancelled(() => new MultilayerPerceptronRegression<double>().Train(x, Targets(x)), source.Token);
    }

    [Fact]
    public void LocallyWeightedPredictionsStopWhenTheBuildIsCancelled()
    {
        var x = Rows(60, 3);
        var model = new LocallyWeightedRegression<double>();
        model.Train(x, Targets(x));

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        AssertCancelled(() => model.Predict(x), source.Token);
    }

    [Fact]
    public void CureStopsMergingWhenTheBuildIsCancelled()
    {
        var x = Rows(60, 3);
        new CURE<double>().Train(x);

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        AssertCancelled(() => new CURE<double>().Train(x), source.Token);
    }

    [Fact]
    public void ACancelledRefitLeavesNoHalfTrainedModel()
    {
        var x = Rows(60, 3);
        var model = new CURE<double>();
        model.Train(x);

        using var source = new CancellationTokenSource();
        source.Cancel();
        using (BuildCancellation.Enter(source.Token)) AssertCancelled(() => model.Train(Rows(80, 3)), source.Token);
        Assert.False(model.IsTrained);
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));

        model.Train(x);
        Assert.Equal(x.Rows, model.Predict(x).Length);
    }

    /// <summary>Each of these fits takes far longer than the time after which it is stopped.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("AnoGAN")]
    [InlineData("LOCI")]
    [InlineData("LOCI of PyOD")]
    [InlineData("SOS")]
    public async Task ADetectorStopsInTheMiddleOfItsFit(string name)
    {
        AnomalyDetectorBase<double> detector = name switch
        {
            "AnoGAN" => new AnoGANDetector<double>(latentDim: 4, hiddenDim: 8, epochs: int.MaxValue),
            "LOCI" => new LOCIDetector<double>(),
            "LOCI of PyOD" => new LOCIDetector<double>(allRadii: false),
            _ => new SOSDetector<double>()
        };
        var x = Rows(name == "AnoGAN" ? 60 : name == "SOS" ? 20_000 : 5_000, 3);
        using var source = new CancellationTokenSource();
        source.CancelAfter(300);

        var fit = Task.Run(() =>
        {
            using var scope = BuildCancellation.Enter(source.Token);
            detector.Fit(x);
        });

        Assert.Same(fit, await Task.WhenAny(fit, Task.Delay(TimeSpan.FromSeconds(60))));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => fit);
        Assert.False(detector.IsFitted);
    }

    [Fact]
    public void AStoppedRefitLeavesNoMixedDetector()
    {
        var x = Rows(40, 3);
        using var source = new CancellationTokenSource();
        source.Cancel();
        foreach (var detector in new AnomalyDetectorBase<double>[] { new LOCIDetector<double>(), new SOSDetector<double>() })
        {
            detector.Fit(x);
            var scores = detector.ScoreAnomalies(x).ToArray();
            using (BuildCancellation.Enter(source.Token)) Assert.ThrowsAny<OperationCanceledException>(() => detector.Fit(Rows(60, 3)));
            Assert.Equal(scores, detector.ScoreAnomalies(x).ToArray());
        }

        // It trains its weights in place, so nothing of the first fit is left to go on with
        var gan = new AnoGANDetector<double>(latentDim: 4, hiddenDim: 8, epochs: 1, inferenceSteps: 2);
        gan.Fit(x);
        using (BuildCancellation.Enter(source.Token)) Assert.ThrowsAny<OperationCanceledException>(() => gan.Fit(Rows(60, 3)));
        Assert.False(gan.IsFitted);
        Assert.Throws<InvalidOperationException>(() => gan.ScoreAnomalies(x));
    }

    [Fact]
    public void AgglomerativeClusteringStopsInTheMiddleOfItsFit()
    {
        var x = Rows(60, 3);
        using var source = new CancellationTokenSource();
        var metric = new CancelsAfterTheDistances(source);
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double> { DistanceMetric = metric });
        model.Train(x);
        Assert.True(model.IsTrained);

        metric.Cancels = true;
        using (BuildCancellation.Enter(source.Token)) Assert.ThrowsAny<OperationCanceledException>(() => model.Train(Rows(80, 3)));
        Assert.False(model.IsTrained);
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
    }

    [Fact]
    public void AParallelLoopSkipsTheRestAndThrowsTheBareException()
    {
        using var source = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(source.Token);
        int ran = 0;
        BuildCancellation.ParallelForOrSerial(0, 100, 1, _ => Interlocked.Increment(ref ran));
        Assert.Equal(100, ran);

        ran = 0;
        source.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(
            () => BuildCancellation.ParallelForOrSerial(0, 100, long.MaxValue, _ => Interlocked.Increment(ref ran)));
        Assert.Equal(0, ran);
    }

    [Fact]
    public void TheTokenOfAnOuterScopeComesBack()
    {
        using var outer = new CancellationTokenSource();
        using var inner = new CancellationTokenSource();
        using (BuildCancellation.Enter(outer.Token))
        {
            using (BuildCancellation.Enter(inner.Token)) Assert.Equal(inner.Token, BuildCancellation.Token);
            Assert.Equal(outer.Token, BuildCancellation.Token);
        }

        Assert.False(BuildCancellation.Token.CanBeCanceled);
    }

    [Fact(Timeout = 120000)]
    public async Task ACancelledBuildEndsInTheMiddleOfTraining()
    {
        var x = Rows(200, 3);
        var options = new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = [3, 8, 1],
            MaxEpochs = int.MaxValue // without the cancellation this never ends
        };
        using var source = new CancellationTokenSource();
        var started = new StrongBox<bool>();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Task.Run(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new CancelsItsOwnTraining(options, source, started))
                .BuildAsync(x, Targets(x), source.Token)));

        Assert.True(started.Value);
        Assert.False(BuildCancellation.Token.CanBeCanceled);
    }

    [Theory(Timeout = 60000)]
    [InlineData("CLIQUE")]
    [InlineData("Denclue")]
    public async Task CliqueAndDenclueStopInTheMiddleOfTraining(string name)
    {
        AiDotNet.Clustering.Base.ClusteringBase<double> model = name == "CLIQUE"
            ? new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 3, DensityThreshold = 0.01 })
            : new Denclue<double>(new DenclueOptions<double> { MaxIterations = int.MaxValue, ConvergenceThreshold = 0 });
        var x = name == "CLIQUE" ? Rows(200, 14) : Rows(400, 4);
        using var source = new CancellationTokenSource();
        source.CancelAfter(300);

        var fit = Task.Run(() =>
        {
            using var scope = BuildCancellation.Enter(source.Token);
            model.Train(x);
        });

        Assert.Same(fit, await Task.WhenAny(fit, Task.Delay(TimeSpan.FromSeconds(5))));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => fit);
        Assert.False(model.IsTrained);
    }

    [Fact]
    public void CancelledCliqueAndDenclueRefitsLeaveModelUntrained()
    {
        var x = Rows(30, 3);
        var clique = new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 3, DensityThreshold = 0.05 });
        clique.Train(x);
        Assert.True(clique.IsTrained);

        var denclue = new Denclue<double>(new DenclueOptions<double> { Bandwidth = 0.8, AttractorMergeThreshold = 1.0 });
        denclue.Train(x);
        Assert.True(denclue.IsTrained);

        using var source = new CancellationTokenSource();
        source.Cancel();
        using (BuildCancellation.Enter(source.Token))
        {
            AssertCancelled(() => clique.Train(x), source.Token);
            AssertCancelled(() => denclue.Train(x), source.Token);
        }

        Assert.False(clique.IsTrained);
        Assert.False(denclue.IsTrained);
    }

    [Fact]
    public void AnotherFailureBesideTheCancellationIsKept()
    {
        using var source = new CancellationTokenSource();
        source.Cancel();
        var cancelled = new OperationCanceledException(source.Token);
        Assert.True(BuildCancellation.Caused(new AggregateException(cancelled, cancelled), source.Token));
        Assert.False(BuildCancellation.Caused(new AggregateException(cancelled, new InvalidOperationException()), source.Token));
        Assert.False(BuildCancellation.Caused(new AggregateException(), source.Token));
    }

    private sealed class CancelsItsOwnTraining(
        MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>> options, CancellationTokenSource source, StrongBox<bool> started)
        : MultilayerPerceptronRegression<double>(options)
    {
        public override void Train(Matrix<double> x, Vector<double> y)
        {
            started.Value = true;
            source.Cancel();
            base.Train(x, y);
        }
    }

    private sealed class CancelsAfterTheDistances(CancellationTokenSource source) : EuclideanDistance<double>
    {
        public bool Cancels { get; set; }

        public override Matrix<double> ComputePairwise(Matrix<double> data)
        {
            var distances = base.ComputePairwise(data);
            if (Cancels) source.Cancel();
            return distances;
        }
    }

    private static void AssertCancelled(Action action, CancellationToken token)
    {
        var error = Record.Exception(action);
        Assert.True(error is OperationCanceledException || (error is AggregateException many && BuildCancellation.Caused(many, token)),
            $"expected a cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
    }
}
