using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Classification.Boosting;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TreeBoosting;
using Xunit;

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
