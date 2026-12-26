using System;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class QuantileRegressionForestsTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a shift of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a rescaling of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new QuantileRegressionForests<double>();

    protected override string? Reference => "Meinshausen (2006) quantile regression forest, median: leaf co-membership weights of the training targets over sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0)";

    private const string AtDefaults = "Meinshausen (2006) quantile regression forest, median, at the paper's settings: RandomForestRegressor(n_estimators=1000, max_features=1/3, min_samples_leaf=11)";

    protected override IEnumerable<string> FurtherReferences => new[] { AtDefaults };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => reference.Reference == AtDefaults
            ? new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { Seed = seed })
            : new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 100, MaxDepth = 10, MaxFeatures = 1.0, MinSamplesSplit = 2, MinSamplesLeaf = 1, Seed = seed });

    // Splits fall halfway between feature values, so the marked values themselves are in no threshold.
    private static (QuantileRegressionForests<double> Model, Matrix<double> X, Vector<double> Y) Fitted()
    {
        var random = new Random(4);
        var x = new Matrix<double>(60, 2);
        var y = new Vector<double>(60);
        for (int i = 0; i < 60; i++)
        {
            x[i, 0] = random.NextDouble();
            x[i, 1] = random.NextDouble();
            y[i] = (3 * x[i, 0]) + random.NextDouble();
        }

        var model = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 10, Seed = 3 });
        model.Train(x, y);
        return (model, x, y);
    }

    /// <summary>The features stay out of the saved file, and the loaded forest gives the same quantiles.</summary>
    [Fact]
    public async Task Saved_forest_holds_no_training_features_and_predicts_alike()
    {
        var (model, x, _) = Fitted();
        byte[] saved = model.Serialize();
        string file = BitConverter.ToString(saved);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.DoesNotContain(BitConverter.ToString(BitConverter.GetBytes(x[i, 0])), file);
        }

        var loaded = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions());
        loaded.Deserialize(saved);
        var clone = (QuantileRegressionForests<double>)model.Clone();
        foreach (double quantile in new[] { 0.1, 0.5, 0.9 })
        {
            double[] expected = (await model.PredictQuantileAsync(x, quantile)).ToArray();
            Assert.Equal(expected, (await loaded.PredictQuantileAsync(x, quantile)).ToArray());
            Assert.Equal(expected, (await clone.PredictQuantileAsync(x, quantile)).ToArray());
        }
    }

    [Fact]
    public void Changing_the_training_data_afterwards_does_not_change_predictions()
    {
        var (model, x, y) = Fitted();
        var query = x.Clone();
        double[] expected = model.Predict(query).ToArray();
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = 0;
            y[i] = 100;
        }

        Assert.Equal(expected, model.Predict(query).ToArray());
    }

    [Fact]
    public void Parameters_with_the_same_splits_are_taken_and_others_refused()
    {
        var (model, x, _) = Fitted();
        Vector<double> parameters = model.GetParameters();
        Assert.Equal(model.Predict(x).ToArray(), model.WithParameters(parameters).Predict(x).ToArray());

        // The first tree's root: node count, split feature, split value.
        parameters[2] += 0.1;
        Assert.Throws<NotSupportedException>(() => model.WithParameters(parameters));
    }
}

/// <summary>Apart from the reference tests, whose coverage check builds its classes without arguments.</summary>
public class QuantileRegressionForestsSizeTests
{
    private readonly ITestOutputHelper _output;

    public QuantileRegressionForestsSizeTests(ITestOutputHelper output) => _output = output;

    /// <summary>Reports what a forest of the paper's size costs on disk, and that such a file answers alike.</summary>
    [Theory]
    [InlineData(1000, 200)]
    [InlineData(1000, 1000)]
    [InlineData(10000, 200)]
    [InlineData(10000, 1000)]
    public void Saved_forest_reports_its_size_and_predicts_alike(int rows, int trees)
    {
        var random = new Random(11);
        var x = new Matrix<double>(rows, 10);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = random.NextDouble();
            y[i] = (3 * x[i, 0]) + Math.Sin(6 * x[i, 1]) + random.NextDouble();
        }

        var model = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = trees, Seed = 3 });
        var clock = System.Diagnostics.Stopwatch.StartNew();
        model.Train(x, y);
        double seconds = clock.Elapsed.TotalSeconds;
        byte[] saved = model.Serialize();
        _output.WriteLine($"{rows} rows, {trees} trees: {saved.Length / 1048576.0:F1} MiB saved, {seconds:F1} s training");

        var loaded = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions());
        loaded.Deserialize(saved);
        var query = x.GetSubMatrix(0, 0, 50, x.Columns);
        Assert.Equal(model.Predict(query).ToArray(), loaded.Predict(query).ToArray());
    }
}
