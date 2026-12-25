using System;
using System.Linq;
using AiDotNet.Classification.Boosting;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TreeBoosting;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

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

    /// <summary>
    /// One split between leaves 0 and 10: 10 * (1 - sigma((4.5 - x) / 2)), and a missing value in its own leaf. The
    /// leaves are off by 1.6e-7, exactly as in scikit-learn 1.10, which also sums single-precision gradients:
    /// HistGradientBoostingRegressor(max_iter=1, learning_rate=1, max_leaf_nodes=2, min_samples_leaf=1,
    /// early_stopping=False) predicts the hard values below.
    /// </summary>
    [Fact]
    public void Regressor_blends_the_leaves()
    {
        const double lowLeaf = -1.5894571880892272e-07, highLeaf = 9.99999984105428;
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
        Assert.Equal(highLeaf, soft[3], 12);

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
        double[] hard = model.Predict(Query).ToArray();
        double[] expected = { lowLeaf, lowLeaf, highLeaf, highLeaf };
        for (int i = 0; i < hard.Length; i++) Assert.Equal(expected[i], hard[i], 12);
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
