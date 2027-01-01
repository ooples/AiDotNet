using System.Diagnostics;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.DomainAdaptation;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies that iterative semi-supervised and domain-adaptation models honor cooperative
/// <see cref="BuildCancellation"/> promptly.
/// </summary>
public class SemiSupervisedAndDomainAdaptationCancellationTests
{
    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Unlabeled) BuildData(int labeledRows = 30, int unlabeledRows = 30, int features = 4)
    {
        var rng = new Random(42);
        var x = new Matrix<double>(labeledRows, features);
        var y = new Vector<double>(labeledRows);
        for (int r = 0; r < labeledRows; r++)
        {
            int cls = r % 2;
            y[r] = cls;
            for (int c = 0; c < features; c++)
                x[r, c] = (cls * 3.0) + rng.NextDouble();
        }

        var u = new Matrix<double>(unlabeledRows, features);
        for (int r = 0; r < unlabeledRows; r++)
        {
            int cls = r % 2;
            for (int c = 0; c < features; c++)
                u[r, c] = (cls * 3.0) + rng.NextDouble();
        }

        return (x, y, u);
    }

    private static void AssertCancelledPromptly(Action action, CancellationToken token)
    {
        var sw = Stopwatch.StartNew();
        var error = Record.Exception(action);
        sw.Stop();

        Assert.True(
            error is OperationCanceledException || (error is AggregateException many && BuildCancellation.Caused(many, token)),
            $"Expected cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Cancellation took {sw.Elapsed.TotalMilliseconds:F1}ms (expected < 2000ms).");
    }

    [Fact]
    public void LabelPropagation_StopsPromptlyWhenCancelled()
    {
        var (x, y, u) = BuildData();
        var model = new LabelPropagation<double>(null, 10000, 1e-6, 42);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelledPromptly(() => model.TrainSemiSupervised(x, y, u), cts.Token);
    }

    [Fact]
    public void LabelSpreading_StopsPromptlyWhenCancelled()
    {
        var (x, y, u) = BuildData();
        var model = new LabelSpreading<double>(null, 10000, 1e-6, 0.2, 42);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelledPromptly(() => model.TrainSemiSupervised(x, y, u), cts.Token);
    }

    [Fact]
    public void SelfTrainingClassifier_StopsPromptlyWhenCancelled()
    {
        var (x, y, u) = BuildData();
        var model = new SelfTrainingClassifier<double>(new GaussianNaiveBayes<double>(), maxIterations: 1000);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelledPromptly(() => model.TrainSemiSupervised(x, y, u), cts.Token);
    }

    [Fact]
    public void DeepCoralClassifier_StopsPromptlyWhenCancelled()
    {
        var (x, y, target) = BuildData();
        var options = new DeepCoralClassifierOptions<double> { Epochs = 1000, BatchSize = 10 };
        var model = new DeepCoralClassifier<double>(options);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelledPromptly(() => model.TrainWithTargetDomain(x, y, target), cts.Token);
    }

    [Fact]
    public void SolveKernelWeights_ObservesCancellationInsideTheSolver()
    {
        using var cts = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(cts.Token);
        cts.Cancel();

        var error = Assert.Throws<OperationCanceledException>(() =>
            DeepAdaptationNetwork<double>.SolveKernelWeights([1.0, 1.0], [3.0, 2.0, 2.0, 3.0], 2, 1e-5));
        Assert.Equal(cts.Token, error.CancellationToken);
    }

    [Fact]
    public void DeepAdaptationNetwork_StopsPromptlyWhenCancelled()
    {
        var (x, y, target) = BuildData();
        var options = new DeepAdaptationNetworkOptions<double> { Epochs = 1000, BatchSize = 10 };
        var model = new DeepAdaptationNetwork<double>(options);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelledPromptly(() => model.TrainWithTargetDomain(x, y, target), cts.Token);
    }

    [Fact]
    public void DomainAdversarialNeuralNetwork_StopsPromptlyWhenCancelled()
    {
        var (x, y, target) = BuildData();
        var options = new DomainAdversarialNeuralNetworkOptions<double> { Epochs = 1000, BatchSize = 10 };
        var model = new DomainAdversarialNeuralNetwork<double>(options);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        AssertCancelledPromptly(() => model.TrainWithTargetDomain(x, y, target), cts.Token);
    }
}
