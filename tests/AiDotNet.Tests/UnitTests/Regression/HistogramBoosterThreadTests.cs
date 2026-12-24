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

/// <summary>The column spreads behind a relative temperature, and soft prediction in histogram gradient boosting.</summary>
public class SoftPredictionEngineTests
{
    /// <summary>
    /// References: numpy's std, and (percentile 75 - percentile 25) / 1.3489795, on the finite values. The second column
    /// has an interquartile range of 0, so its standard deviation stands in.
    /// </summary>
    [Fact]
    public void Spreads_match_numpy()
    {
        var columns = new[]
        {
            new[] { 100.0, double.NaN, 2, 1, double.PositiveInfinity, 4, 3 },
            new[] { 5.0, 5, 5, 5, 9, 5, 5, 5, 5 },
            new[] { 7.0, 7, 7 },
            new[] { double.NaN, 3, double.NegativeInfinity },
        };
        ColumnSpreads selected = ColumnSpreads.Measure(columns);
        ColumnSpreads sorted = ColumnSpreads.Empty(columns.Length);
        for (int f = 0; f < columns.Length; f++)
        {
            sorted.SetFromSorted(f, columns[f].Where(v => !double.IsNaN(v)).OrderBy(v => v).ToArray());
        }

        foreach (ColumnSpreads spreads in new[] { selected, sorted })
        {
            double[] deviations = spreads.Of(SoftTreeSpread.StandardDeviation);
            double[] ranges = spreads.Of(SoftTreeSpread.InterquartileRange);
            Assert.Equal(39.01281840626232, deviations[0], 12);
            Assert.Equal(1.482602218505602, ranges[0], 12);
            Assert.Equal(1.2570787221094177, deviations[1], 12);
            Assert.Equal(deviations[1], ranges[1]);
            Assert.Equal(new[] { 0.0, 0.0 }, deviations.Skip(2).ToArray());
            Assert.Equal(new[] { 0.0, 0.0 }, ranges.Skip(2).ToArray());
        }
    }

    [Fact]
    public void Selection_equals_sorting()
    {
        var random = new Random(3);
        for (int round = 0; round < 200; round++)
        {
            int distinct = 1 + random.Next(60);
            double[] column = Enumerable.Range(0, 1 + random.Next(500)).Select(_ => (double)random.Next(distinct)).ToArray();
            ColumnSpreads sorted = ColumnSpreads.Empty(1);
            sorted.SetFromSorted(0, column.OrderBy(v => v).ToArray());
            ColumnSpreads selected = ColumnSpreads.Measure(new[] { column });
            foreach (var spread in new[] { SoftTreeSpread.StandardDeviation, SoftTreeSpread.InterquartileRange })
            {
                Assert.Equal(sorted.Of(spread)[0], selected.Of(spread)[0], 10);
            }
        }
    }

    // x = 0..9 and two missing values; y = 0 below 4.5 and 10 above, and 10 where x is missing.
    private static (Matrix<double> X, Vector<double> Y) Step()
    {
        var x = new Matrix<double>(12, 1);
        var y = new Vector<double>(12);
        for (int i = 0; i < 12; i++)
        {
            x[i, 0] = i < 10 ? i : double.NaN;
            y[i] = i < 5 ? 0 : 10;
        }

        return (x, y);
    }

    private static readonly Matrix<double> Query = new(new double[,] { { 4 }, { 4.5 }, { 7 }, { double.NaN } });

    /// <summary>One split between leaves 0 and 10: 10 * (1 - sigma((4.5 - x) / 2)), and a missing value in its own leaf.</summary>
    [Fact]
    public void Regressor_blends_the_leaves()
    {
        var (x, y) = Step();
        var options = new HistGradientBoostingOptions
        {
            NumberOfIterations = 1, LearningRate = 1, MaxLeafNodes = 2, MinSamplesLeaf = 1, UseSoftTree = true, SoftTreeTemperature = 2,
        };
        var model = new HistGradientBoostingRegression<double>(options);
        model.Train(x, y);

        double[] soft = model.Predict(Query).ToArray();
        Assert.Equal(4.3782, soft[0], 4);
        Assert.Equal(5.0, soft[1], 4);
        Assert.Equal(7.7730, soft[2], 4);
        Assert.Equal(10.0, soft[3], 9);

        var loaded = new HistGradientBoostingRegression<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(soft, loaded.Predict(Query).ToArray());
        Assert.Equal(soft, model.Clone().Predict(Query).ToArray());

        // Relative: a temperature of 2 / std gives the same gates.
        options.ScaleSoftTreeTemperature = true;
        options.SoftTreeTemperature = 2 / Math.Sqrt(8.25);
        double[] relative = model.Predict(Query).ToArray();
        for (int i = 0; i < soft.Length; i++) Assert.Equal(soft[i], relative[i], 9);

        options.UseSoftTree = false;
        Assert.Equal(new[] { 0.0, 0.0, 10.0, 10.0 }, model.Predict(Query).Select(v => Math.Round(v, 9)).ToArray());
    }

    [Fact]
    public void Categorical_splits_stay_hard()
    {
        var (x, y) = Step();
        var options = new HistGradientBoostingOptions
        {
            NumberOfIterations = 3, MinSamplesLeaf = 1, CategoricalFeatures = new[] { 0 },
        };
        var model = new HistGradientBoostingRegression<double>(options);
        model.Train(x, y);
        double[] hard = model.Predict(x).ToArray();
        options.UseSoftTree = true;
        Assert.Equal(hard, model.Predict(x).ToArray());
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void Classifier_probabilities_are_blended_and_add_up_to_1(int classes)
    {
        var random = new Random(5);
        var x = new Matrix<double>(150, 2);
        var y = new Vector<double>(150);
        for (int i = 0; i < 150; i++)
        {
            x[i, 0] = random.NextDouble() * classes;
            x[i, 1] = i % 20 == 0 ? double.NaN : random.NextDouble();
            y[i] = Math.Floor(x[i, 0]);
        }

        var options = new HistGradientBoostingClassifierOptions<double> { NumberOfIterations = 20, MinSamplesLeaf = 5 };
        var model = new HistGradientBoostingClassifier<double>(options);
        model.Train(x, y);
        Matrix<double> hard = model.PredictProbabilities(x);

        options.UseSoftTree = true;
        options.SoftTreeTemperature = 0.1;
        Matrix<double> soft = model.PredictProbabilities(x);
        Vector<double> labels = model.Predict(x);
        bool changed = false;
        for (int i = 0; i < x.Rows; i++)
        {
            double[] row = soft.GetRow(i).ToArray();
            Assert.Equal(1.0, row.Sum(), 12);
            Assert.Equal((double)Array.IndexOf(row, row.Max()), labels[i]);
            changed |= Math.Abs(soft[i, 0] - hard[i, 0]) > 1e-3;
        }

        Assert.True(changed, "soft prediction left every probability as it was");
    }

    [Fact]
    public void Unusable_settings_are_refused()
    {
        foreach (double temperature in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new HistGradientBoostingOptions { SoftTreeTemperature = temperature });
            Assert.Throws<ArgumentOutOfRangeException>(() => new HistGradientBoostingClassifierOptions<double> { SoftTreeTemperature = temperature });
            Assert.Throws<ArgumentOutOfRangeException>(() => new DARTOptions { SoftTreeTemperature = temperature });
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => new DecisionTreeOptions { SoftTreeSpread = (SoftTreeSpread)7 });
    }
}
