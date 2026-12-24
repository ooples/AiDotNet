using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Classification.SVM;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Statistics;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// Training rows inside the model of a saved file (#2760): a model writes them only when its rule for new rows compares
/// with them, or when the caller asks for them. Copies in memory keep them.
/// </summary>
public class SavedModelRowsTests
{
    [Fact]
    public void Reduced_result_drops_row_keyed_detector_scores_but_keeps_scalar_statistics()
    {
        var result = new OptimizationResult<double, Matrix<double>, Vector<double>>();
        var scores = new Dictionary<string, double> { ["row-0"] = 0.25, ["row-1"] = 0.75 };
        result.FitDetectionResult.AdditionalInfo = new Dictionary<string, object>
        {
            ["scores"] = scores,
            ["mean"] = 0.5
        };

        var reduced = result.WithoutTrainingData(keepForecastFeatures: false, keepForecastTarget: false);
        Assert.DoesNotContain("scores", reduced.FitDetectionResult.AdditionalInfo.Keys);
        Assert.Equal(0.5, Assert.IsType<double>(reduced.FitDetectionResult.AdditionalInfo["mean"]));
        Assert.Same(scores, result.FitDetectionResult.AdditionalInfo["scores"]);
    }

    public static IEnumerable<object[]> ClusterersWithoutRows() => new[]
    {
        "KMeans", "Spectral", "Agglomerative", "Bisecting", "Cure", "Consensus", "FuzzyCMeans", "GaussianMixture"
    }.Select(name => new object[] { name });

    [Theory(Timeout = 300000)]
    [MemberData(nameof(ClusterersWithoutRows))]
    public async Task A_clusterer_writes_no_rows_unless_the_option_asks_for_them(string name)
    {
        await Task.Yield();
        var data = Blobs();
        foreach (var train in new Action<ClusteringBase<double>>[]
        {
            model => model.Train(data), model => model.Fit(data), model => model.FitPredict(data),
            model => model.Train(data, new Vector<double>(data.Rows))
        })
        {
            var model = Clusterer(name, save: false);
            train(model);
            Assert.Equal(0, RowsIn(model.Serialize(), data));
        }

        if (name == "Consensus") return; // has no such option; IncludeTrainingData covers it
        var keeping = Clusterer(name, save: true);
        keeping.Train(data);
        Assert.Equal(data.Rows, RowsIn(keeping.Serialize(), data));
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(ClusterersWithoutRows))]
    public async Task A_loaded_clusterer_and_a_copy_label_new_rows_like_the_original(string name)
    {
        await Task.Yield();
        var data = Blobs();
        var fresh = Blobs(seed: 77);
        var model = Clusterer(name, save: false);
        model.Train(data);

        var loaded = Clusterer(name, save: false);
        loaded.Deserialize(model.Serialize());
        var copy = model.DeepCopy();

        Assert.Equal(model.Predict(fresh).ToArray(), loaded.Predict(fresh).ToArray());
        Assert.Equal(model.Predict(fresh).ToArray(), copy.Predict(fresh).ToArray());
        Assert.Equal(model.Predict(data).ToArray(), copy.Predict(data).ToArray());
        Assert.Equal(model.Labels?.ToArray(), loaded.Labels?.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Memberships_embeddings_and_affinities_are_left_out_and_reading_them_explains_it()
    {
        await Task.Yield();
        var data = Blobs();

        var fuzzy = new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { NumClusters = 3, Seed = 1 });
        fuzzy.Train(data);
        var loadedFuzzy = new FuzzyCMeans<double>();
        loadedFuzzy.Deserialize(fuzzy.Serialize());
        Assert.Contains(nameof(ClusteringOptions<double>.SaveTrainingRows),
            Assert.Throws<InvalidOperationException>(() => loadedFuzzy.MembershipMatrix).Message);
        Assert.Equal(fuzzy.MembershipMatrix.ToArray(),
            Assert.IsType<FuzzyCMeans<double>>(fuzzy.DeepCopy()).MembershipMatrix.ToArray());

        var spectral = new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Seed = 1 });
        spectral.Train(data);
        Assert.NotNull(spectral.AffinityMatrix);
        // Fitted already: loading a file without the matrices must not keep those of the earlier fit.
        spectral.Deserialize(spectral.Serialize());
        Assert.Null(spectral.AffinityMatrix);
        Assert.Null(spectral.Embedding);
    }

    /// <summary>One setting on the result covers the rows of the result and those of its model.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("Spectral")]
    [InlineData("Agglomerative")]
    [InlineData("Consensus")]
    public async Task A_saved_result_has_the_rows_of_its_model_only_with_include_training_data(string name)
    {
        await Task.Yield();
        var data = Blobs();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Clusterer(name, save: false)).Build(data);

        byte[] file = result.Serialize();
        int inFile = RowsIn(file, data), inModel = RowsIn(result.SerializedModelData, data);
        result.Serialize(new ModelSaveOptions { IncludeTrainingData = true });
        int inModelWithData = RowsIn(result.SerializedModelData, data);
        result.Serialize();

        Assert.Equal(0, inFile);
        Assert.Equal(0, inModel);
        Assert.Equal(data.Rows, inModelWithData);
        Assert.Equal(0, RowsIn(result.SerializedModelData, data)); // the choice does not outlast the save
    }

    /// <summary>
    /// Every fold keeps the rows it was trained on after the configured preprocessing, and those must stay in memory.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_saved_cross_validation_never_has_the_prepared_rows_of_its_folds(bool includeTrainingData)
    {
        await Task.Yield();
        var data = Blobs();
        var targets = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++) targets[i] = 7 + 0.3 * data[i, 0] - 0.1 * data[i, 3] + 0.01 * Math.Sin(i);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigurePreprocessing(new AiDotNet.Preprocessing.Scalers.StandardScaler<double>())
            .ConfigureCrossValidation(new AiDotNet.CrossValidators.KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
                new CrossValidationOptions { NumberOfFolds = 3, ShuffleData = false }))
            .Build(data, targets);
        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.");

        byte[] file = result.Serialize(new ModelSaveOptions { IncludeTrainingData = includeTrainingData });
        var settings = new JsonSerializerSettings { ContractResolver = new AiDotNet.Serialization.AiModelResultContractResolver() };

        Assert.Equal(3, folds.Count);
        foreach (var fold in folds)
        {
            var prepared = fold.Preparation?.TrainingFeatures ?? throw new InvalidOperationException("No prepared rows.");
            // The control: the search does see these rows where they are written.
            Assert.Equal(prepared.Rows, RowsIn(Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(
                prepared.GetRows().Select(row => row.ToArray()))), prepared));

            Assert.Equal(0, RowsIn(file, prepared));
            Assert.Equal(0, RowsIn(Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(fold, settings)), prepared));
            Assert.Null(fold.WithoutRows().Preparation);
        }

        if (!includeTrainingData) Assert.Equal(0, RowsIn(file, data));
        Assert.All(folds, fold => Assert.NotNull(fold.Preparation)); // a save leaves the result in memory as it was
    }

    [Fact(Timeout = 120000)]
    public async Task A_loaded_result_keeps_the_weight_streaming_report_and_the_automl_summary()
    {
        await Task.Yield();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Clusterer("KMeans", save: false)).Build(Blobs());
        result.WeightStreamingReport = new AiDotNet.Deployment.Configuration.WeightStreamingReport { AutoDetected = true, DiskReadCount = 7 };
        result.AutoMLSummary = new AutoMLRunSummary { TrialLimit = 12, BestScore = 0.75 };
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(7, loaded.WeightStreamingReport?.DiskReadCount);
        Assert.Equal(JsonConvert.SerializeObject(result.WeightStreamingReport), JsonConvert.SerializeObject(loaded.WeightStreamingReport));
        Assert.Equal(12, loaded.AutoMLSummary?.TrialLimit);
        Assert.Equal(JsonConvert.SerializeObject(result.AutoMLSummary), JsonConvert.SerializeObject(loaded.AutoMLSummary));
    }

    [Fact(Timeout = 120000)]
    public async Task DBSCAN_writes_its_core_points_and_no_other_row()
    {
        await Task.Yield();
        // Two dense groups, one border point beside the first, and noise.
        var values = new List<double[]>();
        for (int i = 0; i < 10; i++)
        {
            values.Add(new[] { 0.013 * i + 0.001, 0.017 * i + 0.002 });
            values.Add(new[] { 9.0 + 0.013 * i + 0.003, 9.0 + 0.017 * i + 0.004 });
        }

        values.Add(new[] { -0.4711, 0.0043 });
        values.Add(new[] { 50.1234, -40.4321 });
        var data = ToMatrix(values);
        var model = new DBSCAN<double>(new DBSCANOptions<double> { Epsilon = 0.5, MinPoints = 5 });
        model.Train(data);

        byte[] file = model.Serialize();

        Assert.Equal(20, RowsIn(file, data));
        Assert.Equal(0, RowsIn(file, ToMatrix(values.Skip(20).ToList())));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, 2)]
    [InlineData(false, 3)]
    [InlineData(true, 2)]
    [InlineData(true, 3)]
    public async Task A_support_vector_classifier_writes_only_the_rows_that_support_a_decision(bool nu, int classes)
    {
        await Task.Yield();
        var data = Blobs(classes: classes);
        var labels = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++) labels[i] = i / 30;
        var model = SupportVectors(nu);
        model.Train(data, labels);

        byte[] file = model.Serialize();
        var loaded = SupportVectors(nu);
        loaded.Deserialize(file);

        Assert.InRange(RowsIn(file, data), 1, data.Rows - 1);
        var fresh = Blobs(seed: 77, classes: classes);
        Assert.Equal(model.Predict(fresh).ToArray(), loaded.Predict(fresh).ToArray());
        Assert.Equal(model.PredictProbabilities(fresh).ToArray(), loaded.PredictProbabilities(fresh).ToArray());
        Assert.Equal(model.Predict(fresh).ToArray(), model.DeepCopy().Predict(fresh).ToArray());
        // The groups are far apart, so dropping rows that matter would show up as wrong labels.
        Assert.Equal(labels.ToArray(), loaded.Predict(data).ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_sparse_gaussian_process_writes_its_inducing_points_and_no_other_row(bool variational)
    {
        await Task.Yield();
        var kernel = new AiDotNet.Kernels.GaussianKernel<double>(2.0);
        AiDotNet.GaussianProcesses.GaussianProcessBase<double> Create() => variational
            ? new AiDotNet.GaussianProcesses.SparseVariationalGaussianProcess<double>(kernel, numInducingPoints: 20, maxIterations: 5)
            : new AiDotNet.GaussianProcesses.SparseGaussianProcess<double>(kernel);
        var data = Blobs(classes: 5);
        var targets = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++) targets[i] = Math.Sin(data[i, 0]) + 0.001 * data[i, 1];
        var model = Create();
        model.Fit(data, targets);

        byte[] file = model.Serialize();
        var loaded = Create();
        loaded.Deserialize(file);

        Assert.InRange(RowsIn(file, data), 0, variational ? 20 : 100);
        var asRows = new Matrix<double>(data.Rows, 1);
        for (int i = 0; i < data.Rows; i++) asRows[i, 0] = targets[i];
        Assert.Equal(0, RowsIn(file, asRows));
        Assert.Equal(model.Predict(data).ToArray(), loaded.Predict(data).ToArray());
        Assert.Contains(nameof(ModelSaveOptions.IncludeTrainingData),
            Assert.Throws<InvalidOperationException>(() => loaded.UpdateKernel(kernel)).Message);
        Assert.IsAssignableFrom<AiDotNet.GaussianProcesses.GaussianProcessBase<double>>(model.DeepCopy()).UpdateKernel(kernel);
        // A file with the rows, as every file of an earlier release, loads with them.
        var withRows = Create();
        using (AiDotNet.Helpers.SavedTrainingRows.Include()) file = model.Serialize();
        Assert.Equal(data.Rows, RowsIn(file, data));
        withRows.Deserialize(file);
        withRows.UpdateKernel(kernel);
        // Fitted already: loading a file without the rows must not keep those of the earlier fit.
        model.Deserialize(model.Serialize());
        Assert.Throws<InvalidOperationException>(() => model.UpdateKernel(kernel));
    }

    private sealed class DetectorWrapper : AiDotNet.Models.ModelBase<double, Matrix<double>, Vector<double>>
    {
        public LSTMDetector<double> Detector { get; } = new(hiddenDim: 4, seqLength: 5, epochs: 2);

        protected override void RegisterComponents() => RegisterParameterComponent("DetectorWrapper::Detector", Detector);
        protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<double> state)
            => state.DeclareChild("DetectorWrapper.Detector", () => Detector);

        public override ILossFunction<double> DefaultLossFunction => Detector.DefaultLossFunction;
        public override Vector<double> Predict(Matrix<double> input) => Detector.ScoreAnomalies(input);
        public override void Train(Matrix<double> input, Vector<double> expectedOutput) => Detector.Fit(input);
        public override IFullModel<double, Matrix<double>, Vector<double>> WithParameters(Vector<double> parameters)
            => throw new NotSupportedException();
    }

    [Fact(Timeout = 120000)]
    public async Task Wrapped_detector_omits_its_series_from_both_state_and_parent_parameters()
    {
        await Task.Yield();
        var series = new Matrix<double>(40, 1);
        for (int i = 0; i < 40; i++) series[i, 0] = Math.Sin(i * 0.4) * 3 + i * 0.01;
        var model = new DetectorWrapper();
        model.Detector.Fit(series);

        var loaded = new DetectorWrapper();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(model.GetParameters().Length - series.Rows, loaded.GetParameters().Length);
        Assert.Equal(model.Predict(series).ToArray(), loaded.Predict(series).ToArray());
        Assert.Throws<InvalidOperationException>(() => loaded.Detector.Forecast(3));

        byte[] file;
        using (AiDotNet.Helpers.SavedTrainingRows.Include()) file = model.Serialize();
        var complete = new DetectorWrapper();
        complete.Deserialize(file);
        Assert.Equal(model.GetParameters().ToArray(), complete.GetParameters().ToArray());
        Assert.Equal(model.Detector.Forecast(3).ToArray(), complete.Detector.Forecast(3).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task LSTMDetector_scores_after_loading_and_forecasts_only_with_the_series()
    {
        await Task.Yield();
        var series = new Matrix<double>(40, 1);
        for (int i = 0; i < 40; i++) series[i, 0] = Math.Sin(i * 0.4) * 3 + i * 0.01;
        var model = new LSTMDetector<double>(hiddenDim: 4, seqLength: 5, epochs: 2);
        model.Fit(series);

        var loaded = new LSTMDetector<double>(hiddenDim: 4, seqLength: 5, epochs: 2);
        loaded.Deserialize(model.Serialize());

        Assert.Equal(model.ScoreAnomalies(series).ToArray(), loaded.ScoreAnomalies(series).ToArray());
        Assert.Contains(nameof(ModelSaveOptions.IncludeTrainingData),
            Assert.Throws<InvalidOperationException>(() => loaded.Forecast(3)).Message);
        Assert.Equal(model.Forecast(3).ToArray(),
            Assert.IsType<LSTMDetector<double>>(model.DeepCopy()).Forecast(3).ToArray());
    }

    /// <summary>
    /// The model in the file is created before its state is read, and constructor arguments that the file does not have
    /// were passed as zero. This detector refuses a contamination of zero, so its results could not be loaded.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task A_model_whose_constructor_refuses_zero_can_be_loaded()
    {
        await Task.Yield();
        var data = Blobs();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new IsolationForest<double>()).Build(data, new Vector<double>(data.Rows));
        var expected = result.Predict(data).ToArray();

        string path = Path.Combine(Path.GetTempPath(), $"aidotnet-{Guid.NewGuid():N}.bin");
        try
        {
            result.SaveModel(path);

            var throughFactory = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(
                path, _ => new IsolationForest<double>());
            Assert.Equal(expected, throughFactory.Predict(data).ToArray());

            var throughBuilder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .DeserializeModel(File.ReadAllBytes(path));
            Assert.Equal(expected, throughBuilder.Predict(data).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// The training step scores only R² for the datasets it does not select by, and a finished result reported the
    /// other statistics of those datasets as zero.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(100)]
    [InlineData(12)]
    public async Task A_finished_result_reports_complete_statistics_for_every_dataset(int rows)
    {
        await Task.Yield();
        var random = new Random(5);
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = random.NextDouble() * 10;
            x[i, 1] = random.NextDouble() * 10;
            y[i] = 100 + 2 * x[i, 0] - x[i, 1] + random.NextDouble();
        }

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>()).Build(x, y);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());

        foreach (var (set, saved) in new[]
        {
            (result.Evaluation.TrainingSet, loaded.Evaluation.TrainingSet),
            (result.Evaluation.ValidationSet, loaded.Evaluation.ValidationSet),
            (result.Evaluation.TestSet, loaded.Evaluation.TestSet)
        })
        {
            double[] actual = set.Actual.ToArray(), predicted = set.Predicted.ToArray();
            Assert.NotEmpty(actual);
            double rmse = Math.Sqrt(actual.Zip(predicted, (a, p) => (a - p) * (a - p)).Average());
            Assert.True(rmse > 0);
            Assert.Equal(rmse, set.ErrorStats.RMSE, 9);
            Assert.Equal(actual.Average(), set.ActualBasicStats.Mean, 9);
            Assert.Equal(predicted.Average(), set.PredictedBasicStats.Mean, 9);

            Assert.Equal(set.ErrorStats.RMSE, saved.ErrorStats.RMSE, 12);
            Assert.Equal(set.ActualBasicStats.Mean, saved.ActualBasicStats.Mean, 12);
            Assert.Equal(set.PredictionStats.R2, saved.PredictionStats.R2, 12);
            Assert.Equal(set.PredictionStats.KendallTau, saved.PredictionStats.KendallTau, 12);
        }
    }

    [Fact]
    public void The_time_warping_distance_is_saved_only_when_known_or_within_the_limit()
    {
        var large = Statistics(2500);
        var missing = RoundTrip(large);
        Assert.Contains(nameof(ModelSaveOptions.MaxRowsForDynamicTimeWarping),
            Assert.Throws<InvalidOperationException>(() => missing.DynamicTimeWarping).Message);
        // A second save of the loaded statistics still says so.
        Assert.Throws<InvalidOperationException>(() => RoundTrip(missing).DynamicTimeWarping);
        // Kendall's tau is quick on any size, so it is always saved.
        Assert.Equal(large.KendallTau, missing.KendallTau, 12);
        Assert.True(missing.KendallTau > 0.5);

        using (PairwiseStatisticLimit.Use(2500))
        {
            Assert.Equal(large.DynamicTimeWarping, RoundTrip(Statistics(2500)).DynamicTimeWarping, 9);
        }

        // Read above, so it is known now.
        Assert.Equal(large.DynamicTimeWarping, RoundTrip(large).DynamicTimeWarping, 9);

        using (PairwiseStatisticLimit.Use(0))
        {
            Assert.Throws<InvalidOperationException>(() => RoundTrip(Statistics(200)).DynamicTimeWarping);
        }

        Assert.Equal(Statistics(200).DynamicTimeWarping, RoundTrip(Statistics(200)).DynamicTimeWarping, 9);
    }

    [Fact(Timeout = 120000)]
    public async Task The_time_warping_limit_reaches_a_saved_result()
    {
        await Task.Yield();
        var data = Blobs();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>()).Build(data, data.GetColumn(0));

        var without = new AiModelResult<double, Matrix<double>, Vector<double>>();
        without.Deserialize(result.Serialize(new ModelSaveOptions { MaxRowsForDynamicTimeWarping = 0 }));
        var with = new AiModelResult<double, Matrix<double>, Vector<double>>();
        with.Deserialize(result.Serialize());

        Assert.Throws<InvalidOperationException>(() => without.Evaluation.TrainingSet.PredictionStats.DynamicTimeWarping);
        Assert.Equal(result.Evaluation.TrainingSet.PredictionStats.DynamicTimeWarping,
            with.Evaluation.TrainingSet.PredictionStats.DynamicTimeWarping, 9);
        Assert.Throws<ArgumentOutOfRangeException>(() => new ModelSaveOptions { MaxRowsForDynamicTimeWarping = -1 });
        Assert.Equal(7, new ModelSaveOptions(new ModelSaveOptions { MaxRowsForDynamicTimeWarping = 7 }).MaxRowsForDynamicTimeWarping);
    }

    [Fact(Timeout = 120000)]
    public async Task Label_propagation_and_spreading_predict_the_same_after_loading()
    {
        await Task.Yield();
        var data = Blobs();
        var fresh = Blobs(seed: 77);
        var labels = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++) labels[i] = i / 30;
        foreach (var create in new Func<IFullModel<double, Matrix<double>, Vector<double>>>[]
        {
            () => new AiDotNet.Classification.SemiSupervised.LabelPropagation<double>(),
            () => new AiDotNet.Classification.SemiSupervised.LabelSpreading<double>()
        })
        {
            var model = create();
            model.Train(data, labels);
            byte[] file = model.Serialize();
            var loaded = create();
            loaded.Deserialize(file);

            Assert.Equal(model.Predict(fresh).ToArray(), loaded.Predict(fresh).ToArray());
            // 90 x 90 similarities alone are 64,800 bytes.
            Assert.True(file.Length < 60000, $"{file.Length} bytes");
        }
    }

    private static PredictionStats<double> Statistics(int rows)
    {
        var random = new Random(3);
        var actual = new Vector<double>(rows);
        var predicted = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            actual[i] = i + random.NextDouble();
            predicted[i] = actual[i] + random.NextDouble() * 5;
        }

        return new PredictionStats<double>(new PredictionStatsInputs<double>
        {
            Actual = actual, Predicted = predicted, NumberOfParameters = 1, ConfidenceLevel = 0.95, LearningCurveSteps = 5
        });
    }

    private static PredictionStats<double> RoundTrip(PredictionStats<double> statistics)
    {
        var settings = new JsonSerializerSettings { ContractResolver = new AiDotNet.Serialization.AiModelResultContractResolver() };
        // As in a saved result, whose empty statistics are filled from the file.
        var loaded = PredictionStats<double>.Empty();
        JsonConvert.PopulateObject(JsonConvert.SerializeObject(statistics, settings), loaded, settings);
        return loaded;
    }

    private static SVMBase<double> SupportVectors(bool nu)
    {
        var options = new SVMOptions<double> { Kernel = KernelType.RBF, Probability = true, Seed = 1 };
        return nu ? new NuSupportVectorClassifier<double>(options, nu: 0.3) : new SupportVectorClassifier<double>(options);
    }

    private static ClusteringBase<double> Clusterer(string name, bool save) => name switch
    {
        "KMeans" => new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1, SaveTrainingRows = save }),
        "Spectral" => new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Seed = 1, SaveTrainingRows = save }),
        "Agglomerative" => new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3, SaveTrainingRows = save }),
        "Bisecting" => new BisectingKMeans<double>(new BisectingKMeansOptions<double> { NumClusters = 3, Seed = 1, SaveTrainingRows = save }),
        "Cure" => new CURE<double>(new CUREOptions<double> { NumClusters = 3, Seed = 1, SaveTrainingRows = save }),
        "Consensus" => new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumClusters = 3, Seed = 1 }),
        "FuzzyCMeans" => new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { NumClusters = 3, Seed = 1, SaveTrainingRows = save }),
        "GaussianMixture" => new GaussianMixtureModel<double>(new GMMOptions<double> { NumComponents = 3, Seed = 1, SaveTrainingRows = save }),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    private static Matrix<double> Blobs(int seed = 11, int classes = 3)
    {
        var random = new Random(seed);
        var data = new Matrix<double>(30 * classes, 4);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < 4; j++) data[i, j] = 5.0 * (i / 30) * (j + 1) + random.NextDouble();
        }

        return data;
    }

    private static Matrix<double> ToMatrix(List<double[]> rows)
    {
        var data = new Matrix<double>(rows.Count, rows[0].Length);
        for (int i = 0; i < data.Rows; i++) for (int j = 0; j < data.Columns; j++) data[i, j] = rows[i][j];
        return data;
    }

    /// <summary>How many rows have all their values in the bytes: as binary, as text, or inside encoded text.</summary>
    private static int RowsIn(byte[] file, Matrix<double> data)
    {
        var found = new HashSet<double>();
        Collect(file, found, depth: 0);
        return Enumerable.Range(0, data.Rows)
            .Count(i => Enumerable.Range(0, data.Columns).All(j => found.Contains(data[i, j])));
    }

    private static void Collect(byte[] bytes, HashSet<double> found, int depth)
    {
        for (int i = 0; i + 8 <= bytes.Length; i++) found.Add(BitConverter.ToDouble(bytes, i));
        string text = Encoding.UTF8.GetString(bytes);
        foreach (Match number in Regex.Matches(text, @"-?\d+\.\d+(?:[eE][-+]?\d+)?"))
        {
            found.Add(double.Parse(number.Value, CultureInfo.InvariantCulture));
        }

        if (depth == 3) return;
        foreach (Match encoded in Regex.Matches(text, "\"([A-Za-z0-9+/]{40,}={0,2})\""))
        {
            string value = encoded.Groups[1].Value;
            if (value.Length % 4 == 0) Collect(Convert.FromBase64String(value), found, depth + 1);
        }
    }
}
