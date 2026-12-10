using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// A saved model used to carry the rows it was trained and evaluated on, with the predictions, error lists and
/// statistics computed from them (#2760): anyone handed the file could read the data, and the file grew with the
/// dataset. A save now holds only what prediction needs unless <see cref="ModelSaveOptions.IncludeTrainingData"/>
/// asks for the rest.
/// </summary>
public class SavedModelTrainingDataTests
{
    // Every target is a distinct eight-digit value no coefficient or statistic of the fit reproduces, so finding
    // one in the file means a training row is in the file.
    private const int Samples = 80;
    private static double TargetOf(int row) => 73913701.0 + 1000.0 * row;

    [Fact(Timeout = 120000)]
    public async Task Serialize_by_default_writes_no_training_rows()
    {
        var result = await BuildRidgeAsync();

        string file = Encoding.UTF8.GetString(result.Serialize());

        Assert.Empty(TargetsFoundIn(file));
    }

    /// <summary>The positive control for the test above: the same search does find the rows when they are asked for.</summary>
    [Fact(Timeout = 120000)]
    public async Task Serialize_with_include_training_data_writes_the_rows()
    {
        var result = await BuildRidgeAsync();

        string file = Encoding.UTF8.GetString(result.Serialize(new ModelSaveOptions { IncludeTrainingData = true }));

        Assert.NotEmpty(TargetsFoundIn(file));
    }

    [Fact(Timeout = 120000)]
    public async Task SaveModel_by_default_writes_no_training_rows_and_the_option_adds_them()
    {
        var result = await BuildRidgeAsync();
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-save-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string lean = Path.Combine(directory, "lean.model");
            string full = Path.Combine(directory, "full.model");

            result.SaveModel(lean);
            result.SaveModel(full, new ModelSaveOptions { IncludeTrainingData = true });

            Assert.Empty(TargetsFoundIn(File.ReadAllText(lean, Encoding.UTF8)));
            Assert.NotEmpty(TargetsFoundIn(File.ReadAllText(full, Encoding.UTF8)));
            Assert.True(new FileInfo(lean).Length < new FileInfo(full).Length);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task A_model_loaded_from_a_default_save_predicts_what_the_original_predicts()
    {
        var result = await BuildRidgeAsync();
        var probe = Features(rows: 5, offset: 1000);
        var expected = result.Predict(probe);

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var actual = loaded.Predict(probe);

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 6);
        }

        Assert.Equal(result.OptimizationResult.SelectedFeatureIndices, loaded.OptimizationResult.SelectedFeatureIndices);
        Assert.Equal(0, loaded.OptimizationResult.TrainingResult.Y.Length);
        Assert.Equal(0, loaded.OptimizationResult.ValidationResult.Y.Length);
        Assert.Equal(0, loaded.OptimizationResult.TestResult.Y.Length);
        Assert.Null(loaded.CrossValidationResult);
    }

    /// <summary>Saving writes a view; the result in memory keeps its training data and diagnostics.</summary>
    [Fact(Timeout = 120000)]
    public async Task Serialize_leaves_the_result_in_memory_unchanged()
    {
        var result = await BuildRidgeAsync();
        var optimizationResult = result.OptimizationResult;
        int trainingRows = optimizationResult.TrainingResult.Y.Length;
        Assert.True(trainingRows > 0);

        result.Serialize();

        Assert.Same(optimizationResult, result.OptimizationResult);
        Assert.Equal(trainingRows, result.OptimizationResult.TrainingResult.Y.Length);
    }

    /// <summary>
    /// A time-series model forecasts by continuing the series it was fitted on, so that series stays with the model;
    /// the features, predictions and other splits do not.
    /// </summary>
    [Fact]
    public void WithoutTrainingData_keeps_only_the_series_a_forecast_continues()
    {
        var full = new OptimizationResult<double, Matrix<double>, Vector<double>>();
        full.TrainingResult.X = Features(rows: 4, offset: 0);
        full.TrainingResult.Y = new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 });
        full.TrainingResult.Predictions = new Vector<double>(new[] { 1.1, 2.1, 3.1, 4.1 });
        full.ValidationResult.Y = new Vector<double>(new[] { 5.0, 6.0 });
        full.SelectedFeatures.Add(new Vector<double>(new[] { 9.0, 8.0, 7.0, 6.0 }));
        full.SelectedFeatureIndices.Add(1);

        var lean = full.WithoutTrainingData(keepForecastFeatures: false, keepForecastTarget: true);

        Assert.Equal(4, lean.TrainingResult.Y.Length);
        Assert.Equal(0, lean.TrainingResult.X.Rows);
        Assert.Equal(0, lean.TrainingResult.Predictions.Length);
        Assert.Equal(0, lean.ValidationResult.Y.Length);
        Assert.Empty(lean.SelectedFeatures);
        Assert.Equal(new[] { 1 }, lean.SelectedFeatureIndices);
        // The source is untouched.
        Assert.Equal(4, full.TrainingResult.X.Rows);
        Assert.Single(full.SelectedFeatures);
    }

    private static async Task<AiModelResult<double, Matrix<double>, Vector<double>>> BuildRidgeAsync()
    {
        var x = Features(Samples, offset: 0);
        var y = new Vector<double>(Samples);
        for (int i = 0; i < Samples; i++) y[i] = TargetOf(i);

        return await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .BuildAsync();
    }

    private static Matrix<double> Features(int rows, int offset)
    {
        var x = new Matrix<double>(rows, 3);
        for (int i = 0; i < rows; i++)
        {
            // Offset by 3 so the fit's intercept is not itself one of the targets.
            x[i, 0] = offset + i + 3;
            x[i, 1] = Math.Sin(offset + i);
            x[i, 2] = (offset + i) % 7;
        }

        return x;
    }

    private static int[] TargetsFoundIn(string file)
    {
        var found = new System.Collections.Generic.List<int>();
        for (int i = 0; i < Samples; i++)
        {
            if (file.Contains(((long)TargetOf(i)).ToString(System.Globalization.CultureInfo.InvariantCulture)))
            {
                found.Add(i);
            }
        }

        return found.ToArray();
    }
}
