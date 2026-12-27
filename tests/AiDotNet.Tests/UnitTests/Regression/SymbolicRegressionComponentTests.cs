using System;
using System.Linq;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>Regression tests for issue #3013 items 4 (SymbolicRegression) and 5 (RAkEL labelsets).</summary>
public class SymbolicRegressionComponentTests
{
    [Theory]
    [Trait("category", "unit")]
    // gplearn.functions._protected_division([1, 1, 1, 3], [0, 0.0005, 0.5, -0.002]) = [1, 1, 2, -1500].
    [InlineData(1.0, 0.0, 1.0)]
    [InlineData(1.0, 0.0005, 1.0)]
    [InlineData(1.0, 0.5, 2.0)]
    [InlineData(3.0, -0.002, -1500.0)]
    public void Division_is_protected_like_gplearn(double numerator, double denominator, double expected)
    {
        var tree = new ExpressionTree<double, Matrix<double>, Vector<double>>(ExpressionNodeType.Divide);
        tree.SetLeft(new ExpressionTree<double, Matrix<double>, Vector<double>>(ExpressionNodeType.Variable, 0));
        tree.SetRight(new ExpressionTree<double, Matrix<double>, Vector<double>>(ExpressionNodeType.Variable, 1));
        Assert.Equal(expected, tree.Evaluate(new Vector<double>(new[] { numerator, denominator })), 9);
    }

    private static (Matrix<double> X, Vector<double> Y) Data(int n, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = 4 * random.NextDouble() - 2;
            x[i, 1] = 4 * random.NextDouble() - 2;
            y[i] = x[i, 0] * x[i, 0] + 3 * x[i, 1];
        }

        for (int i = 0; i < 10; i++) y[i] = 1000;
        return (x, y);
    }

    private static SymbolicRegressionOptions Options() => new() { PopulationSize = 60, MaxGenerations = 15, Seed = 1 };

    private sealed class DropFirstRows : IOutlierRemoval<double, Matrix<double>, Vector<double>>
    {
        public int Calls { get; private set; }

        public (Matrix<double> CleanedInputs, Vector<double> CleanedOutputs) RemoveOutliers(Matrix<double> inputs, Vector<double> outputs)
        {
            Calls++;
            int keep = inputs.Rows - 10;
            return (inputs.GetSubMatrix(10, 0, keep, inputs.Columns), outputs.GetSubVector(10, keep));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Outlier_removal_and_regularization_are_applied()
    {
        var (x, y) = Data(80, 3);
        var plain = new SymbolicRegression<double>(Options());
        plain.Train(x, y);

        var removal = new DropFirstRows();
        var cleaned = new SymbolicRegression<double>(Options(), outlierRemoval: removal);
        cleaned.Train(x, y);
        Assert.Equal(1, removal.Calls);
        Assert.True(plain.Predict(x).ToArray().Zip(cleaned.Predict(x).ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-6);

        var regularized = new SymbolicRegression<double>(Options(),
            regularization: new L2Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions { Strength = 0.5 }));
        regularized.Train(x, y);
        Assert.True(plain.Predict(x).ToArray().Zip(regularized.Predict(x).ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Predictions_stay_finite_where_a_denominator_is_zero()
    {
        var (x, y) = Data(120, 5);
        var model = new SymbolicRegression<double>(Options());
        model.Train(x, y);
        var probe = new Matrix<double>(new double[,] { { 1, 0 }, { -1, 0 }, { 0, 0 }, { 0.5, 0.0001 } });
        Assert.All(model.Predict(probe).ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    /// <summary>
    /// 1 / x fits these rows exactly, but none of them lies between -0.5 and 0.5, so nothing in the table says that the
    /// answer grows without limit there. Interval arithmetic (Keijzer 2003) refuses that divisor; without it the answer
    /// at 0.01 was 100, for targets between -2 and 2.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData(1)]
    [InlineData(2)]
    public void A_divisor_that_can_be_zero_between_the_training_rows_is_refused(int seed)
    {
        var random = new Random(5);
        var x = new Matrix<double>(60, 2);
        var y = new Vector<double>(60);
        for (int i = 0; i < 60; i++)
        {
            x[i, 0] = (i % 2 == 0 ? -1 : 1) * (0.5 + 1.5 * random.NextDouble());
            x[i, 1] = 4 * random.NextDouble() - 2;
            y[i] = 1 / x[i, 0];
        }

        var options = Options();
        options.Seed = seed;
        var model = new SymbolicRegression<double>(options);
        model.Train(x, y);

        var between = new Matrix<double>(new double[,] { { -0.1, 0.5 }, { -0.01, 0.5 }, { 0.01, 0.5 }, { 0.1, 0.5 } });
        Assert.All(model.Predict(between).ToArray(), v => Assert.InRange(v, -4.0, 4.0));
    }

    private static PreprocessingPipeline<double, Matrix<double>, Matrix<double>> Scaling()
        => new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add("scale", new StandardScaler<double>());

    [Fact]
    [Trait("category", "unit")]
    public void Training_a_copy_does_not_refit_the_source_models_pipeline()
    {
        var (x, y) = Data(120, 5);
        var model = new SymbolicRegression<double>(Options(), preprocessingPipeline: Scaling());
        model.Train(x, y);
        var before = model.Predict(x).ToArray();

        // The copy trains on shifted features: with a shared pipeline its centering moved the source's too.
        var shifted = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                shifted[i, j] = x[i, j] + 100;
        var copy = Assert.IsType<SymbolicRegression<double>>(model.Clone());
        copy.Train(shifted, y);

        Assert.Equal(before, model.Predict(x).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void Serialization_round_trip_keeps_the_fitted_pipeline()
    {
        var (x, y) = Data(120, 5);
        var model = new SymbolicRegression<double>(Options(), preprocessingPipeline: Scaling());
        model.Train(x, y);

        var restored = new SymbolicRegression<double>(Options());
        restored.Deserialize(model.Serialize());

        Assert.Equal(model.Predict(x).ToArray(), restored.Predict(x).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void RAkEL_draws_distinct_labelsets_capped_at_the_number_of_k_subsets()
    {
        var random = new Random(1);
        var features = new Matrix<double>(30, 3);
        var labels = new Matrix<double>(30, 5);
        for (int i = 0; i < 30; i++)
        {
            for (int j = 0; j < 3; j++) features[i, j] = random.NextDouble();
            for (int j = 0; j < 5; j++) labels[i, j] = random.NextDouble() < 0.4 ? 1 : 0;
        }

        var rakel = new RAkELClassifier<double>(labelsetSize: 3, numLabelsets: 10, seed: 1);
        rakel.Train(features, labels);
        Assert.Equal(10, rakel.Labelsets.Select(s => string.Join(",", s)).Distinct().Count());

        // More labelsets than C(5, 3) = 10 are capped at the 10 distinct ones (RAkELo, Tsoumakas et al. 2011).
        var capped = new RAkELClassifier<double>(labelsetSize: 3, numLabelsets: 25, seed: 1);
        capped.Train(features, labels);
        Assert.Equal(10, capped.Labelsets.Count);
        Assert.Equal(10, capped.Labelsets.Select(s => string.Join(",", s)).Distinct().Count());
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task Generalizes_on_unseen_extrapolated_rows_and_reloads_identically()
    {
        const int nTrain = 120, nTest = 30, d = 3;
        var rng = new Random(7);
        var xTrain = new Matrix<double>(nTrain, d);
        var yTrain = new Vector<double>(nTrain);
        var xTest = new Matrix<double>(nTest, d);
        var yTest = new Vector<double>(nTest);

        for (int i = 0; i < nTrain; i++)
        {
            double sl = 4.3 + rng.NextDouble() * 3.6;
            double sw = 2.0 + rng.NextDouble() * 2.4;
            double pl = 1.0 + rng.NextDouble() * 5.9;
            xTrain[i, 0] = sl;
            xTrain[i, 1] = sw;
            xTrain[i, 2] = pl;
            yTrain[i] = 0.415 * pl - 0.207 * sl + 0.222 * sw - 0.24 + 0.18 * (rng.NextDouble() * 2.0 - 1.0);
        }

        for (int i = 0; i < nTest; i++)
        {
            double sl = 4.1 + rng.NextDouble() * 4.0;
            double sw = 1.8 + rng.NextDouble() * 2.8;
            double pl = 0.8 + rng.NextDouble() * 6.3;
            xTest[i, 0] = sl;
            xTest[i, 1] = sw;
            xTest[i, 2] = pl;
            yTest[i] = 0.415 * pl - 0.207 * sl + 0.222 * sw - 0.24 + 0.18 * (rng.NextDouble() * 2.0 - 1.0);
        }

        var options = new SymbolicRegressionOptions { Seed = 5, PopulationSize = 60, MaxGenerations = 150 };
        var model = new SymbolicRegression<double>(options);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .BuildAsync(xTrain, yTrain);

        var pred = result.Predict(xTest).ToArray();
        var truth = yTest.ToArray();
        double meanY = truth.Average();
        double ssTot = truth.Sum(v => (v - meanY) * (v - meanY));
        double ssRes = pred.Zip(truth, (p, t) => (p - t) * (p - t)).Sum();
        double r2 = 1.0 - ssRes / ssTot;
        Assert.True(r2 > 0.7, $"Expected SymbolicRegression unseen test R^2 > 0.7, got {r2:F4}.");

        var restored = new SymbolicRegression<double>(options);
        restored.Deserialize(model.Serialize());
        Assert.Equal(pred, restored.Predict(xTest).ToArray());
    }
}
