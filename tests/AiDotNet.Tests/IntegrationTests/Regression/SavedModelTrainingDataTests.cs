using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Statistics;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// A saved model used to carry the rows it was trained and evaluated on, with the predictions and error lists computed
/// from them (#2760): anyone handed the file could read the data, and the file grew with the dataset. A save now
/// leaves out everything with one value per row, and keeps the statistics, unless
/// <see cref="ModelSaveOptions.IncludeTrainingData"/> asks for the rest.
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
    }

    /// <summary>An empty value in place of the rows would look like a result, so each reader names the setting.</summary>
    [Fact(Timeout = 120000)]
    public async Task A_model_loaded_from_a_default_save_says_which_setting_keeps_the_rows()
    {
        var loaded = Load((await BuildRidgeAsync()).Serialize());

        AssertNamesTheSetting(loaded);
        // A copy, and a second save of the loaded result, still know that the rows were left out.
        AssertNamesTheSetting(Assert.IsType<AiModelResult<double, Matrix<double>, Vector<double>>>(loaded.DeepCopy()));
        AssertNamesTheSetting(Load(loaded.Serialize()));
        AssertNamesTheSetting(Load(loaded.Serialize(new ModelSaveOptions { IncludeTrainingData = true })));
    }

    [Fact(Timeout = 120000)]
    public async Task A_model_loaded_from_a_default_save_keeps_the_statistics()
    {
        var result = await BuildRidgeAsync();
        var full = result.OptimizationResult.TrainingResult;
        var inputs = new ErrorStatsInputs<double> { Actual = full.Y, Predicted = full.Predictions, FeatureCount = 3 };
        full.ErrorStats = new ErrorStats<double>(inputs);
        full.PredictionStats = new PredictionStats<double>(new PredictionStatsInputs<double>
        {
            Actual = full.Y, Predicted = full.Predictions, NumberOfParameters = 3,
            ConfidenceLevel = 0.95, LearningCurveSteps = 5
        });
        full.ActualBasicStats = new BasicStats<double>(new BasicStatsInputs<double> { Values = full.Y });

        var loaded = Load(result.Serialize()).Evaluation.TrainingSet;

        Assert.True(full.ActualBasicStats.Mean > 7e7);
        Assert.Equal(full.ErrorStats.RMSE, loaded.ErrorStats.RMSE, 10);
        Assert.Equal(full.ErrorStats.MaxError, loaded.ErrorStats.MaxError, 10);
        Assert.Equal(full.PredictionStats.R2, loaded.PredictionStats.R2, 12);
        Assert.Equal(full.PredictionStats.KendallTau, loaded.PredictionStats.KendallTau, 12);
        Assert.Equal(full.PredictionStats.PredictionInterval, loaded.PredictionStats.PredictionInterval);
        Assert.Equal(full.ActualBasicStats.N, loaded.ActualBasicStats.N);
        Assert.Equal(full.ActualBasicStats.Mean, loaded.ActualBasicStats.Mean, 6);
        Assert.Equal(full.ActualBasicStats.Median, loaded.ActualBasicStats.Median, 6);
        Assert.Contains(nameof(ModelSaveOptions.IncludeTrainingData),
            Assert.Throws<InvalidOperationException>(() => loaded.ErrorStats.ErrorList).Message);
        Assert.Equal(full.Y.Length, full.ErrorStats.ErrorList.Count);
    }

    [Fact(Timeout = 120000)]
    public async Task A_model_loaded_from_a_save_with_include_training_data_has_the_rows()
    {
        var result = await BuildRidgeAsync();

        var loaded = Load(result.Serialize(new ModelSaveOptions { IncludeTrainingData = true }));

        var expected = result.Evaluation.TrainingSet;
        var actual = loaded.Evaluation.TrainingSet;
        Assert.True(expected.Actual.Length > 0);
        Assert.Equal(expected.Actual.ToArray(), actual.Actual.ToArray());
        Assert.Equal(expected.Predicted.ToArray(), actual.Predicted.ToArray());
        Assert.Equal(expected.Features.Rows, actual.Features.Rows);
        Assert.Empty(TargetsFoundIn(Encoding.UTF8.GetString(loaded.Serialize())));
    }

    /// <summary>Evaluation holds the rows and was written to the file once something had read it.</summary>
    [Fact(Timeout = 120000)]
    public async Task Reading_the_evaluation_before_a_save_does_not_put_the_rows_in_the_file()
    {
        var result = await BuildRidgeAsync();
        Assert.True(result.Evaluation.TrainingSet.Actual.Length > 0);

        Assert.Empty(TargetsFoundIn(Encoding.UTF8.GetString(result.Serialize())));
    }

    /// <summary>The save itself read Evaluation first and cached one without rows and statistics in the result.</summary>
    [Fact(Timeout = 120000)]
    public async Task A_save_does_not_change_the_evaluation_of_the_result_in_memory()
    {
        var result = await BuildRidgeAsync();

        result.Serialize();

        var training = result.Evaluation.TrainingSet;
        Assert.Equal(result.OptimizationResult.TrainingResult.Y.Length, training.Actual.Length);
        Assert.True(training.Actual.Length > 0);
        Assert.True(training.PredictionStats.R2 > 0.5);
    }

    [Fact(Timeout = 120000)]
    public async Task Cross_validation_keeps_its_statistics_and_leaves_out_the_values_of_the_folds()
    {
        var result = await Builder(new RidgeRegression<double>())
            .ConfigureCrossValidation(new PurgedWalkForwardCrossValidator<double, Matrix<double>, Vector<double>>(
                labelHorizon: 2, nSplits: 3, embargo: 1))
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(Features(Samples, offset: 0), Targets()))
            .BuildAsync();
        var original = result.CrossValidationResult;
        Assert.NotNull(original);

        byte[] file = result.Serialize();
        var loaded = Load(file).CrossValidationResult;
        var withRows = Load(result.Serialize(new ModelSaveOptions { IncludeTrainingData = true })).CrossValidationResult;

        Assert.Empty(TargetsFoundIn(Encoding.UTF8.GetString(file)));
        Assert.NotNull(loaded);
        Assert.NotNull(withRows);
        Assert.Equal(original.FoldCount, loaded.FoldCount);
        Assert.Equal(original.RMSEStats.Mean, loaded.RMSEStats.Mean, 8);
        Assert.Equal(original.R2Stats.Mean, loaded.R2Stats.Mean, 10);
        for (int i = 0; i < original.FoldCount; i++)
        {
            var fold = loaded.FoldResults[i];
            Assert.Equal(original.FoldResults[i].FoldIndex, fold.FoldIndex);
            Assert.Equal(original.FoldResults[i].ValidationErrors.MAE, fold.ValidationErrors.MAE, 8);
            Assert.Throws<InvalidOperationException>(() => fold.ActualValues);
            Assert.Throws<InvalidOperationException>(() => fold.PredictedValues);
            Assert.Throws<InvalidOperationException>(() => fold.TrainingIndices);
            Assert.Throws<InvalidOperationException>(() => fold.ValidationIndices);
            Assert.Equal(original.FoldResults[i].ActualValues.ToArray(), withRows.FoldResults[i].ActualValues.ToArray());
            Assert.Equal(original.FoldResults[i].ValidationIndices, withRows.FoldResults[i].ValidationIndices);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task The_scores_of_a_clustering_survive_a_save_without_the_rows()
    {
        await Task.Yield();
        var result = Builder(new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1 }))
            .Build(Features(Samples, offset: 0));

        var loaded = Load(result.Serialize());

        var expected = result.Evaluation.ClusteringMetrics;
        var actual = loaded.Evaluation.ClusteringMetrics;
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected.Silhouette, actual.Silhouette, 12);
        Assert.Equal(expected.DaviesBouldin, actual.DaviesBouldin, 12);
        Assert.Equal(expected.CalinskiHarabasz, actual.CalinskiHarabasz, 8);
    }

    /// <summary>The model's state is in the bytes of its own serializer; the JSON beside it only creates it.</summary>
    [Fact(Timeout = 120000)]
    public async Task The_file_holds_the_state_of_the_model_once()
    {
        var result = await BuildRidgeAsync();

        var skeleton = Assert.IsType<JObject>(
            JObject.Parse(Encoding.UTF8.GetString(result.Serialize()))["OptimizationResult"]?["BestSolution"]);

        Assert.NotNull(skeleton["$type"]);
        Assert.Null(skeleton["Coefficients"]);
        Assert.Null(skeleton["Intercept"]);
    }

    /// <summary>
    /// Files of 0.236.1, the last release that stored the rows, written by
    /// scripts/reference-fixtures/saved-results-0.236.1 with that package.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("ridge")]
    [InlineData("tree")]
    [InlineData("forest")]
    [InlineData("kmeans")]
    public async Task A_file_of_an_earlier_release_loads_and_saving_it_again_removes_the_rows(string model)
    {
        await Task.Yield();
        string directory = Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "Regression", "ReferenceData", "saved-0.236.1");
        byte[] file = Unzip(Path.Combine(directory, model + ".json.gz"));
        double[] expected = File.ReadAllLines(Path.Combine(directory, model + ".expected.txt"))
            .Select(line => double.Parse(line, CultureInfo.InvariantCulture)).ToArray();
        var probe = new Matrix<double>(5, 3);
        for (int i = 0; i < 5; i++)
        {
            probe[i, 0] = i * 4 + 0.5;
            probe[i, 1] = Math.Cos(i);
            probe[i, 2] = i * 9;
        }

        var loaded = Load(file);
        byte[] again = loaded.Serialize();
        var clean = Load(again);

        Assert.Empty(TargetsFoundIn(Encoding.UTF8.GetString(again)));
        if (model == "kmeans")
        {
            Assert.True(loaded.OptimizationResult.TrainingResult.X.Rows > 0);
            Assert.Throws<InvalidOperationException>(() => clean.OptimizationResult.TrainingResult.X);
        }
        else
        {
            Assert.NotEmpty(TargetsFoundIn(Encoding.UTF8.GetString(file)));
            Assert.True(loaded.OptimizationResult.TrainingResult.Y.Length > 0);
            Assert.Throws<InvalidOperationException>(() => clean.OptimizationResult.TrainingResult.Y);
        }

        var before = loaded.Predict(probe);
        var after = clean.Predict(probe);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], before[i], 5);
            Assert.Equal(before[i], after[i]);
        }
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
        Assert.Throws<InvalidOperationException>(() => lean.TrainingResult.X);
        Assert.Throws<InvalidOperationException>(() => lean.TrainingResult.Predictions);
        Assert.Throws<InvalidOperationException>(() => lean.ValidationResult.Y);
        Assert.Throws<InvalidOperationException>(() => lean.SelectedFeatures);
        // There were no validation features, so none were left out.
        Assert.Equal(0, lean.ValidationResult.X.Rows);
        Assert.Equal(new[] { 1 }, lean.SelectedFeatureIndices);
        // The source is untouched.
        Assert.Equal(4, full.TrainingResult.X.Rows);
        Assert.Single(full.SelectedFeatures);
    }

    private static async Task<AiModelResult<double, Matrix<double>, Vector<double>>> BuildRidgeAsync()
    {
        return await Builder(new RidgeRegression<double>())
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(Features(Samples, offset: 0), Targets()))
            .BuildAsync();
    }

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder(
        IFullModel<double, Matrix<double>, Vector<double>> model)
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(model);

    private static AiModelResult<double, Matrix<double>, Vector<double>> Load(byte[] file)
    {
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(file);
        return loaded;
    }

    private static byte[] Unzip(string path)
    {
        using var file = File.OpenRead(path);
        using var zip = new GZipStream(file, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        zip.CopyTo(bytes);
        return bytes.ToArray();
    }

    private static void AssertNamesTheSetting(AiModelResult<double, Matrix<double>, Vector<double>> loaded)
    {
        var training = loaded.OptimizationResult.TrainingResult;
        var evaluated = loaded.Evaluation.TrainingSet;
        foreach (var read in new Func<object>[]
        {
            () => training.Y, () => training.Predictions, () => evaluated.Actual, () => evaluated.Predicted
        })
        {
            Assert.Contains(nameof(ModelSaveOptions.IncludeTrainingData),
                Assert.Throws<InvalidOperationException>(read).Message);
        }
    }

    private static Vector<double> Targets()
    {
        var y = new Vector<double>(Samples);
        for (int i = 0; i < Samples; i++) y[i] = TargetOf(i);
        return y;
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

    // The smallest, largest and middle target and the ends of the percentile intervals are values of single rows by
    // definition, and the saved statistics keep them, so those entries are passed over.
    private static int[] TargetsFoundIn(string file)
    {
        var found = new System.Collections.Generic.List<int>();
        var numbers = new HashSet<double>(JObject.Parse(file).Descendants().OfType<JValue>()
            .Where(value => value.Type is JTokenType.Float or JTokenType.Integer
                && !Regex.IsMatch(value.Path, @"\.(Min|Max|Median|FirstQuartile|ThirdQuartile)$|Interval"))
            .Select(value => value.Value<double>()));
        for (int i = 0; i < Samples; i++)
        {
            if (numbers.Contains(TargetOf(i)))
            {
                found.Add(i);
            }
        }

        return found.ToArray();
    }
}
