using System.Diagnostics;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Verifies that anomaly detectors honor cooperative <see cref="BuildCancellation"/> promptly during fitting.
/// </summary>
public class AnomalyDetectionCancellationTests
{
    private static Matrix<double> CreateData(int rows, int columns)
    {
        var random = new Random(42);
        var x = new Matrix<double>(rows, columns);
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                x[r, c] = random.NextDouble() * 2.0 - 1.0 + (r % 4) * 3.0;
            }
        }

        return x;
    }

    public static IEnumerable<object[]> Detectors()
    {
        yield return new object[] { "IsolationForest", (Func<AnomalyDetectorBase<double>>)(() => new IsolationForest<double>(numTrees: 200)) };
        yield return new object[] { "ExtendedIsolationForest", (Func<AnomalyDetectorBase<double>>)(() => new ExtendedIsolationForest<double>(numTrees: 200)) };
        yield return new object[] { "FairCutForest", (Func<AnomalyDetectorBase<double>>)(() => new FairCutForest<double>(numTrees: 200)) };
        yield return new object[] { "LocalOutlierFactor", (Func<AnomalyDetectorBase<double>>)(() => new LocalOutlierFactor<double>(numNeighbors: 5)) };
        yield return new object[] { "LoOPDetector", (Func<AnomalyDetectorBase<double>>)(() => new LoOPDetector<double>(k: 5)) };
        yield return new object[] { "INFLODetector", (Func<AnomalyDetectorBase<double>>)(() => new INFLODetector<double>(k: 5)) };
        yield return new object[] { "LDCOFDetector", (Func<AnomalyDetectorBase<double>>)(() => new LDCOFDetector<double>(new LDCOFDetectorOptions { NumClusters = 4, NInit = 5 })) };
        yield return new object[] { "CBLOFDetector", (Func<AnomalyDetectorBase<double>>)(() => new CBLOFDetector<double>(nClusters: 4, nInit: 5)) };
        yield return new object[] { "DeepSVDDDetector", (Func<AnomalyDetectorBase<double>>)(() => new DeepSVDDDetector<double>(hiddenDim: 8, outputDim: 4, epochs: 50)) };
        yield return new object[] { "EllipticEnvelopeDetector", (Func<AnomalyDetectorBase<double>>)(() => new EllipticEnvelopeDetector<double>()) };
        yield return new object[] { "KernelPCADetector", (Func<AnomalyDetectorBase<double>>)(() => new KernelPCADetector<double>()) };
        yield return new object[] { "KNNDetector", (Func<AnomalyDetectorBase<double>>)(() => new KNNDetector<double>(k: 5)) };
        yield return new object[] { "FastABODDetector", (Func<AnomalyDetectorBase<double>>)(() => new FastABODDetector<double>(k: 5)) };
    }

    [Theory]
    [MemberData(nameof(Detectors))]
    public void FitStopsPromptlyWhenAlreadyCancelled(string name, Func<AnomalyDetectorBase<double>> factory)
    {
        var x = CreateData(40, 4);
        var detector = factory();

        using var source = new CancellationTokenSource();
        source.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(source.Token))
        {
            AssertCancelled(() => detector.Fit(x), source.Token, name);
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2),
            $"{name} took {sw.Elapsed.TotalMilliseconds:F0} ms to honor pre-cancelled token.");
        Assert.False(detector.IsFitted);
    }

    [Fact]
    public void DeepSVDDStopsPromptlyWhenCancelledMidFit()
    {
        var x = CreateData(40, 4);
        var detector = new DeepSVDDDetector<double>(hiddenDim: 16, outputDim: 8, epochs: 50000);

        using var source = new CancellationTokenSource();
        source.CancelAfter(TimeSpan.FromMilliseconds(50));

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(source.Token))
        {
            AssertCancelled(() => detector.Fit(x), source.Token, nameof(DeepSVDDDetector<double>));
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2),
            $"DeepSVDDDetector took {sw.Elapsed.TotalMilliseconds:F0} ms to honor mid-fit cancellation.");
        Assert.False(detector.IsFitted);
    }

    [Fact]
    public void IsolationForestStopsPromptlyWhenCancelledMidFit()
    {
        var x = CreateData(100, 4);
        var detector = new IsolationForest<double>(numTrees: 100000, maxSamples: 64);

        using var source = new CancellationTokenSource();
        source.CancelAfter(TimeSpan.FromMilliseconds(50));

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(source.Token))
        {
            AssertCancelled(() => detector.Fit(x), source.Token, nameof(IsolationForest<double>));
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2),
            $"IsolationForest took {sw.Elapsed.TotalMilliseconds:F0} ms to honor mid-fit cancellation.");
        Assert.False(detector.IsFitted);
    }

    private static void AssertCancelled(Action action, CancellationToken token, string name)
    {
        var error = Record.Exception(action);
        Assert.True(
            error is OperationCanceledException ||
            (error is AggregateException agg && BuildCancellation.Caused(agg, token)),
            $"{name}: expected cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
    }
}
