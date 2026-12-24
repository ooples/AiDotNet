using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using System.Threading;
using System;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TreeBoosting;
using Xunit;
using AiDotNet.Enums;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>Histogram boosting gives the same model whatever the number of threads, also where nodes are split in blocks.</summary>
public class HistogramBoosterThreadTests
{
    // Enough rows that the first nodes are divided into several blocks.
    private const int Rows = 40_000;

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var random = new Random(11);
        var x = new Matrix<double>(Rows, 3);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = random.NextDouble();
            x[i, 1] = random.Next(10) == 0 ? double.NaN : random.NextDouble();
            x[i, 2] = random.Next(6);
            y[i] = Math.Sin(6 * x[i, 0]) + (double.IsNaN(x[i, 1]) ? 1 : x[i, 1]) + (x[i, 2] % 2) + (0.3 * random.NextDouble());
        }

        return (x, y);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void Regressor_does_not_depend_on_the_thread_count(int threads)
    {
        var (x, y) = Data();
        double[] Predictions(int jobs)
        {
            var model = new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions
            {
                NumberOfIterations = 5, NJobs = jobs, UseEarlyStopping = false, CategoricalFeatures = new[] { 2 },
            });
            model.Train(x, y);
            return model.Predict(x).ToArray();
        }

        Assert.Equal(Predictions(1), Predictions(threads));
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void Classifier_does_not_depend_on_the_thread_count(int threads)
    {
        var (x, y) = Data();
        var labels = new Vector<double>(y.Select(value => value > 1.5 ? 1.0 : 0.0).ToArray());
        double[] Probabilities(int jobs)
        {
            var model = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
            {
                NumberOfIterations = 5, NJobs = jobs, UseEarlyStopping = false,
            });
            model.Train(x, labels);
            return model.PredictProbabilities(x).GetColumn(1).ToArray();
        }

        Assert.Equal(Probabilities(1), Probabilities(threads));
    }

    [Fact]
    public void Helper_trees_use_the_callers_scoped_engine()
    {
        int caller = Environment.CurrentManagedThreadId;
        var limit = new ParallelOptions { MaxDegreeOfParallelism = 2 };
        var engine = new CpuEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(engine);
        using var helperRan = new ManualResetEventSlim();
        WorkSharing.For(2, limit, _ =>
        {
            if (Environment.CurrentManagedThreadId != caller)
                helperRan.Set();
            else if (WorkSharing.Threads(limit) > 1)
                Assert.True(helperRan.Wait(TimeSpan.FromSeconds(20)), "A helper must execute one of the pieces.");
            Assert.Same(engine, AiDotNetEngine.Current);
        });
        Assert.Equal(WorkSharing.Threads(limit) > 1, helperRan.IsSet);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void Every_piece_runs_once_and_a_failure_reaches_the_caller(int threads)
    {
        var limit = new ParallelOptions { MaxDegreeOfParallelism = threads };
        for (int count = 0; count < 200; count++)
        {
            var runs = new int[count];
            WorkSharing.For(count, limit, piece => Interlocked.Increment(ref runs[piece]));
            Assert.All(runs, times => Assert.Equal(1, times));
        }

        Assert.Throws<InvalidOperationException>(() => WorkSharing.For(20, limit, piece =>
        {
            if (piece == 7) throw new InvalidOperationException();
        }));
    }
}

/// <summary>
/// On platforms without threads (WebAssembly), a tree ensemble has to train and predict on the thread that calls it, with the results
/// it has elsewhere.
/// </summary>
public class CallingThreadRegressionTests
{
    public static IEnumerable<object[]> Models()
    {
        foreach (string name in new[]
                 { "RandomForest", "GradientBoosting", "ExtremelyRandomizedTrees", "AdaBoostR2", "QuantileForest", "NGBoost", "M5" })
            yield return new object[] { name };
    }

    private static AsyncDecisionTreeRegressionBase<double> Create(string name) => name switch
    {
        "RandomForest" => new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 5, Seed = 3 }),
        "GradientBoosting" => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { NumberOfTrees = 5, Seed = 3 }),
        "ExtremelyRandomizedTrees" => new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 5, Seed = 3 }),
        "AdaBoostR2" => new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { NumberOfEstimators = 5, Seed = 3 }),
        "QuantileForest" => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 5, Seed = 3 }),
        "NGBoost" => new NGBoostRegression<double>(new NGBoostRegressionOptions<double> { NumberOfIterations = 5, Seed = 3 }),
        _ => new M5ModelTree<double>(new M5ModelTreeOptions { Seed = 3 }),
    };

    private static (Matrix<double> X, Vector<double> Y) Data(int rows)
    {
        var random = new Random(1);
        var x = new Matrix<double>(rows, 3);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < 3; j++) x[i, j] = random.NextDouble();
            y[i] = 2 * x[i, 0] - x[i, 1] + (x[i, 2] > 0.5 ? 1 : 0);
        }

        return (x, y);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void TrainAndPredict_OnTheCallingThread_GiveTheSameResult(string name)
    {
        var (x, y) = Data(80);
        var elsewhere = Create(name);
        elsewhere.Train(x, y);
        double[] expected = elsewhere.Predict(x).ToArray();

        using (ParallelProcessingHelper.ForceCallingThread())
        {
            var model = Create(name);
            // Already done when the call returns: nothing was left to another thread, which would never run.
            Assert.True(model.TrainAsync(x, y).IsCompleted);
            Assert.True(model.PredictAsync(x).IsCompleted);

            model = Create(name);
            model.Train(x, y);
            Assert.Equal(expected, model.Predict(x).ToArray());
        }
    }

    [Fact]
    public void LargeForestPrediction_OnTheCallingThread_GivesTheSameResult()
    {
        var (x, y) = Data(80);
        var forest = Create("RandomForest");
        forest.Train(x, y);
        // Enough rows times trees for the prediction that otherwise splits its rows across threads.
        var (many, _) = Data(14000);
        double[] expected = forest.Predict(many).ToArray();
        using (ParallelProcessingHelper.ForceCallingThread())
        {
            Assert.True(forest.PredictAsync(many).IsCompleted);
            Assert.Equal(expected, forest.Predict(many).ToArray());
        }
    }

    [Fact]
    public void Run_OnTheCallingThread_ReportsAFailureLikeATask()
    {
        using var scope = ParallelProcessingHelper.ForceCallingThread();
        int thread = Thread.CurrentThread.ManagedThreadId;
        Assert.Equal(thread, ParallelProcessingHelper.Run(() => Thread.CurrentThread.ManagedThreadId).Result);
        Task<int> failed = ParallelProcessingHelper.Run<int>(() => throw new InvalidOperationException("reason"));
        Assert.True(failed.IsFaulted);
        Assert.Throws<InvalidOperationException>(() => ParallelProcessingHelper.WaitFor(() => failed));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Classifiers_OnTheCallingThread_GiveTheSameResult(bool forest)
    {
        // More rows than one prediction block, so that the prediction is split up too.
        var (x, y) = Data(1500);
        var labels = new Vector<double>(y.Select(value => value > 1.0 ? 1.0 : 0.0));
        double[] Probabilities(int jobs)
        {
            ProbabilisticClassifierBase<double> model = forest
                ? new RandomForestClassifier<double>(new RandomForestClassifierOptions<double> { NEstimators = 7, Seed = 3, NJobs = jobs })
                : new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double> { NumberOfIterations = 5, NJobs = jobs });
            model.Train(x, labels);
            return model.PredictProbabilities(x).GetColumn(1).ToArray();
        }

        double[] expected = Probabilities(1);
        Assert.Equal(expected, Probabilities(4));
        using (ParallelProcessingHelper.ForceCallingThread())
        {
            int thread = Thread.CurrentThread.ManagedThreadId;
            WorkSharing.For(50, new ParallelOptions { MaxDegreeOfParallelism = 4 }, _ => Assert.Equal(thread, Thread.CurrentThread.ManagedThreadId));
            Assert.Equal(expected, Probabilities(4));
        }
    }
}
