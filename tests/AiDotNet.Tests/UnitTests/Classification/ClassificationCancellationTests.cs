using System.Diagnostics;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.SVM;
using AiDotNet.Classification.Trees;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Verifies that iterative, ensemble, tree, and SVM classifiers honor <see cref="BuildCancellation"/> promptly.
/// </summary>
public class ClassificationCancellationTests
{
    private static (Matrix<double> X, Vector<double> Y) MakeBinaryData(int rows = 60, int cols = 4)
    {
        var random = new Random(42);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int r = 0; r < rows; r++)
        {
            int label = r % 2;
            y[r] = label;
            for (int c = 0; c < cols; c++)
            {
                x[r, c] = (label == 1 ? 2.0 : -2.0) + random.NextDouble();
            }
        }

        return (x, y);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InterruptedBaggingNeverPublishesPartialMembers(bool retrain)
    {
        using var source = new CancellationTokenSource();
        int members = 0;
        bool interrupt = false;
        var model = new BaggingClassifier<double>(() =>
        {
            if (interrupt && ++members == 2) source.Cancel();
            return new DecisionTreeClassifier<double>();
        }, new BaggingClassifierOptions<double> { NumEstimators = 4, Seed = 42 });
        var (x, y) = MakeBinaryData();
        if (retrain)
        {
            model.Train(x, y);
        }
        interrupt = true;
        var expected = retrain ? model.Predict(x).ToArray() : null;
        var (other, target) = MakeBinaryData(cols: 7);
        using (BuildCancellation.Enter(source.Token))
            Assert.ThrowsAny<OperationCanceledException>(() => model.Train(other, target));
        Assert.Equal(2, members);
        if (retrain) Assert.Equal(expected, model.Predict(x).ToArray());
        else Assert.Throws<InvalidOperationException>(() => model.Predict(x));
    }

    [Fact]
    public void LinearSvmCancelsBetweenRoundsOfOneMachine()
    {
        using var source = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(source.Token);
        int rounds = 0;
        var settings = new LinearSvmSettings
        {
            OnRound = (_, _) => { rounds++; source.Cancel(); return true; }
        };
        Assert.ThrowsAny<OperationCanceledException>(() => LinearSvmFit.Fit(
            new double[] { -3, -1, 1, 3 }, 1, new[] { 0, 0, 1, 1 }, 2,
            new double[] { 1, 1, 1, 1 }, settings));
        Assert.Equal(1, rounds);
    }

    private static void AssertCancelledPromptly(Action trainAction)
    {
        using var source = new CancellationTokenSource();
        source.Cancel();
        var sw = Stopwatch.StartNew();
        using var scope = BuildCancellation.Enter(source.Token);
        var error = Record.Exception(trainAction);
        sw.Stop();

        Assert.True(
            error is OperationCanceledException || (error is AggregateException agg && BuildCancellation.Caused(agg, source.Token)),
            $"Expected cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Cancellation took {sw.Elapsed.TotalMilliseconds:F0} ms (limit: 2000 ms).");
    }

    public static IEnumerable<object[]> Classifiers()
    {
        yield return new object[]
        {
            "GradientBoostingClassifier",
            new Func<IClassifier<double>>(() => new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { NEstimators = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "HistGradientBoostingClassifier",
            new Func<IClassifier<double>>(() => new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double> { NumberOfIterations = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "NGBoostClassifier",
            new Func<IClassifier<double>>(() => new NGBoostClassifier<double>(new NGBoostClassifierOptions<double> { NumberOfIterations = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "AdaBoostClassifier",
            new Func<IClassifier<double>>(() => new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double> { NEstimators = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "ExtraTreesClassifier",
            new Func<IClassifier<double>>(() => new ExtraTreesClassifier<double>(new ExtraTreesClassifierOptions<double> { NEstimators = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "RandomForestClassifier",
            new Func<IClassifier<double>>(() => new RandomForestClassifier<double>(new RandomForestClassifierOptions<double> { NEstimators = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "BalancedBaggingClassifier",
            new Func<IClassifier<double>>(() => new BalancedBaggingClassifier<double>(nEstimators: 200, seed: 42))
        };
        yield return new object[]
        {
            "BalancedRandomForestClassifier",
            new Func<IClassifier<double>>(() => new BalancedRandomForestClassifier<double>(nEstimators: 200, seed: 42))
        };
        yield return new object[]
        {
            "EasyEnsembleClassifier",
            new Func<IClassifier<double>>(() => new EasyEnsembleClassifier<double>(nSubsets: 50, nEstimatorsPerSubset: 20, seed: 42))
        };
        yield return new object[]
        {
            "BaggingClassifier",
            new Func<IClassifier<double>>(() => new BaggingClassifier<double>(() => new DecisionTreeClassifier<double>(), new BaggingClassifierOptions<double> { NumEstimators = 200, Seed = 42 }))
        };
        yield return new object[]
        {
            "SupportVectorClassifier",
            new Func<IClassifier<double>>(() => new SupportVectorClassifier<double>(new SVMOptions<double> { MaxIterations = 5000, Seed = 42 }))
        };
        yield return new object[]
        {
            "LinearSupportVectorClassifier",
            new Func<IClassifier<double>>(() => new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { MaxIterations = 5000, Seed = 42 }))
        };
        yield return new object[]
        {
            "NuSupportVectorClassifier",
            new Func<IClassifier<double>>(() => new NuSupportVectorClassifier<double>(new SVMOptions<double> { MaxIterations = 5000, Seed = 42 }))
        };
    }

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void Classifier_StopsPromptly_WhenBuildIsCancelled(string name, Func<IClassifier<double>> create)
    {
        Assert.False(string.IsNullOrWhiteSpace(name));
        var (x, y) = MakeBinaryData();
        var model = create();
        AssertCancelledPromptly(() => model.Train(x, y));
    }
}
