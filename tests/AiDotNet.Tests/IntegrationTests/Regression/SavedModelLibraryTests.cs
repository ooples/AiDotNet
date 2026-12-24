using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Classification.Boosting;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// Which models that train on a matrix and a vector have training data in their saved file (#2760). Every such model in
/// the library is trained, saved and searched. A model that contains training rows or targets must be on the list below
/// with the reason, and its documentation must say so; the release notes are written from this list.
/// </summary>
/// <remarks>
/// A row counts as found when all its values are in the file, as binary numbers, as text, or inside encoded text. Values
/// that a model scaled or combined before saving them are not recognized.
/// </remarks>
public class SavedModelLibraryTests : IDisposable
{
    private const string Neighbours = "compares new rows with the training rows";
    private const string Kernel = "sums a kernel over training rows, support vectors or labels";
    private const string Exemplars = "its centers are training rows, or averages of very few";
    private const string Members = "contains models that are on this list";
    private const string SortedValues = "ranks new values among the sorted training values of each feature";
    private const string History = "continues the series it was trained on";
    private const string EventTimes = "steps at the event times of the training data";
    private const string Thresholds = "its thresholds, bin edges or leaf values are single training values";

    private static readonly Dictionary<string, string> SavesTrainingData = new()
    {
        ["AnomalyDetection.AngleBased.ABODDetector"] = Neighbours,
        ["AnomalyDetection.AngleBased.FastABODDetector"] = Neighbours,
        ["AnomalyDetection.ClusterBased.DBSCANDetector"] = Neighbours,
        ["AnomalyDetection.ClusterBased.HDBSCANDetector"] = Neighbours,
        ["AnomalyDetection.DistanceBased.COFDetector"] = Neighbours,
        ["AnomalyDetection.DistanceBased.INFLODetector"] = Neighbours,
        ["AnomalyDetection.DistanceBased.KNNDetector"] = Neighbours,
        ["AnomalyDetection.DistanceBased.LOCIDetector"] = Neighbours,
        ["AnomalyDetection.DistanceBased.LoOPDetector"] = Neighbours,
        ["AnomalyDetection.DistanceBased.LocalOutlierFactor"] = Neighbours,
        ["AnomalyDetection.DistanceBased.SOSDetector"] = Neighbours,
        ["AnomalyDetection.TimeSeries.MatrixProfileDetector"] = Neighbours,
        ["Classification.Neighbors.KNeighborsClassifier"] = Neighbours,
        ["Clustering.Density.DBSCAN"] = Neighbours,
        ["Clustering.Density.HDBSCAN"] = Neighbours,
        ["Clustering.Density.OPTICS"] = Neighbours,
        ["Regression.KNearestNeighborsRegression"] = Neighbours,
        ["Regression.LocallyWeightedRegression"] = Neighbours,
        ["AnomalyDetection.DistanceBased.OCSVMDetector"] = Kernel,
        ["AnomalyDetection.Linear.KernelPCADetector"] = Kernel,
        ["AnomalyDetection.Linear.OneClassSVM"] = Kernel,
        ["Classification.SVM.NuSupportVectorClassifier"] = Kernel,
        ["Classification.SVM.SupportVectorClassifier"] = Kernel,
        ["Classification.SemiSupervised.LabelPropagation"] = Kernel,
        ["Classification.SemiSupervised.LabelSpreading"] = Kernel,
        ["GaussianProcesses.DeepGaussianProcess"] = Kernel,
        ["GaussianProcesses.GPWithMCMC"] = Kernel,
        ["GaussianProcesses.HeteroscedasticGaussianProcess"] = Kernel,
        ["GaussianProcesses.MultiOutputGaussianProcess"] = Kernel,
        ["GaussianProcesses.MultiTaskGaussianProcess"] = Kernel,
        ["GaussianProcesses.SparseGaussianProcess"] = Kernel,
        ["GaussianProcesses.SparseVariationalGaussianProcess"] = Kernel,
        ["GaussianProcesses.StandardGaussianProcess"] = Kernel,
        ["GaussianProcesses.StudentTGaussianProcess"] = Kernel,
        ["GaussianProcesses.VariationalGaussianProcess"] = Kernel,
        ["Regression.GaussianProcessRegression"] = Kernel,
        ["Regression.KernelRidgeRegression"] = Kernel,
        ["Regression.SupportVectorRegression"] = Kernel,
        ["Clustering.Hierarchical.CURE"] = Exemplars,
        ["Clustering.Partitioning.AffinityPropagation"] = Exemplars,
        ["Clustering.Partitioning.CLARANS"] = Exemplars,
        ["Clustering.Partitioning.KMedoids"] = Exemplars,
        ["AnomalyDetection.Ensemble.AveragingDetector"] = Members,
        ["AnomalyDetection.Ensemble.FeatureBaggingDetector"] = Members,
        ["AnomalyDetection.Ensemble.LSCPDetector"] = Members,
        ["AnomalyDetection.Ensemble.MaximumDetector"] = Members,
        ["AnomalyDetection.Ensemble.SUODDetector"] = Members,
        ["AnomalyDetection.Ensemble.XGBODDetector"] = Members,
        ["AnomalyDetection.Probabilistic.COPODDetector"] = SortedValues,
        ["AnomalyDetection.Probabilistic.ECODDetector"] = SortedValues,
        ["Regression.TimeSeriesRegression"] = History,
        ["TimeSeries.ARIMAXModel"] = History,
        ["TimeSeries.AnomalyDetection.DeepANT"] = History,
        ["TimeSeries.ChronosFoundationModel"] = History,
        ["TimeSeries.DLinearModel"] = History,
        ["TimeSeries.MAModel"] = History,
        ["TimeSeries.NHiTSModel"] = History,
        ["TimeSeries.NLinearModel"] = History,
        ["TimeSeries.TiDEModel"] = History,
        ["TimeSeries.ARIMAModel"] = History,
        ["TimeSeries.ARMAModel"] = History,
        ["TimeSeries.ARModel"] = History,
        ["TimeSeries.AutoformerModel"] = History,
        ["TimeSeries.BayesianStructuralTimeSeriesModel"] = History,
        ["TimeSeries.DeepARModel"] = History,
        ["TimeSeries.DynamicRegressionWithARIMAErrors"] = History,
        ["TimeSeries.GARCHModel"] = History,
        ["TimeSeries.InformerModel"] = History,
        ["TimeSeries.InterventionAnalysisModel"] = History,
        ["TimeSeries.NBEATSModel"] = History,
        ["TimeSeries.NeuralNetworkARIMAModel"] = History,
        ["TimeSeries.SARIMAModel"] = History,
        ["TimeSeries.TBATSModel"] = History,
        ["TimeSeries.TemporalFusionTransformer"] = History,
        ["TimeSeries.TransferFunctionModel"] = History,
        ["TimeSeries.VARMAModel"] = History,
        ["TimeSeries.VectorAutoRegressionModel"] = History,
        ["Regression.DeepSurv"] = EventTimes,
        ["SurvivalAnalysis.CoxProportionalHazards"] = EventTimes,
        ["SurvivalAnalysis.KaplanMeierEstimator"] = EventTimes,
        ["SurvivalAnalysis.LogNormalAFT"] = EventTimes,
        ["SurvivalAnalysis.NelsonAalenEstimator"] = EventTimes,
        ["SurvivalAnalysis.RandomSurvivalForest"] = EventTimes,
        ["SurvivalAnalysis.WeibullAFT"] = EventTimes,
        ["Classification.Boosting.HistGradientBoostingClassifier"] = Thresholds,
        ["Regression.AdaBoostR2Regression"] = Thresholds,
        ["Regression.DecisionTreeRegression"] = Thresholds,
        ["Regression.ExplainableBoostingMachineRegression"] = Thresholds,
        ["Regression.ExtremelyRandomizedTreesRegression"] = Thresholds,
        ["Regression.IsotonicRegression"] = Thresholds,
        ["Regression.QuantileRegressionForests"] = Thresholds,
        ["Regression.RandomForestRegression"] = Thresholds,
    };

    // Models that cannot be created or trained from data alone.
    private static readonly Dictionary<string, string> NotCheckedHere = new()
    {
        ["AutoML.AutoMLEnsembleModel"] = "is made from models that were trained before; those are checked",
        ["Models.VectorModel"] = "is made from given coefficients",
        ["TransferLearning.Algorithms.MappedRandomForestModel"] = "is made from a trained forest, which is on the list",
    };

    private static readonly Dictionary<string, Type> Models = typeof(IFullModel<,,>).Assembly.GetTypes()
        .Where(type => type.IsClass && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 1)
        .Select(Close).OfType<Type>()
        .Where(type => typeof(IFullModel<double, Matrix<double>, Vector<double>>).IsAssignableFrom(type))
        .GroupBy(NameOf).ToDictionary(group => group.Key, group => group.First());

    public static IEnumerable<object[]> CheckedModels()
        => Models.Keys.Where(name => !NotCheckedHere.ContainsKey(name)).OrderBy(name => name, StringComparer.Ordinal)
            .Select(name => new object[] { name });

    [Fact]
    public void Both_lists_name_existing_models()
        => Assert.Empty(SavesTrainingData.Keys.Concat(NotCheckedHere.Keys).Where(name => !Models.ContainsKey(name)));

    [Theory(Timeout = 300000)]
    [MemberData(nameof(CheckedModels))]
    public async Task A_saved_model_has_training_data_only_when_it_is_on_the_list(string name)
    {
        await Task.Yield();
        var failures = new List<string>();
        foreach (string shape in ShapesFor(name))
        {
            var (x, y) = Data(shape);
            double[][] rows = x.GetRows().Select(row => row.ToArray()).ToArray();
            double[] targets = y.ToArray();
            byte[] file;
            try
            {
                file = FileOf(Create(Models[name]), x, y);
            }
            catch (Exception failure)
            {
                failures.Add($"{shape}: {(failure as TargetInvocationException)?.InnerException?.Message ?? failure.Message}");
                continue;
            }

            double[] found = Numbers(file);
            // Whole numbers, such as a group, a treatment or an event flag, are in any file and identify nobody.
            int rowsFound = rows.Count(row => row.All(value => IsWhole(value) || Contains(found, value)));
            int targetsFound = targets.All(IsWhole) ? 0 : targets.Count(value => Contains(found, value));
            string message = $"{name} ({shape}): {rowsFound} of {rows.Length} rows and {targetsFound} targets in a file " +
                $"of {file.Length} bytes.";
            if (SavesTrainingData.ContainsKey(name))
            {
                Assert.True(rowsFound > 0 || targetsFound > 0, message + " Remove it from the list.");
            }
            else
            {
                Assert.True(rowsFound == 0 && targetsFound <= 2, message + " Mark the field with [TrainingRows], or, if " +
                    "predictions need the data, document it and add the model to the list.");
            }

            return;
        }

        Assert.Fail($"{name} was not checked, because it trained on none of the data. {string.Join(" | ", failures)}");
    }

    /// <summary>
    /// Everything training changes in a model must come back from its file, loaded in a new process, and be in its clone. A
    /// field that differs is a field the model lost, whether or not predictions show it here.
    /// </summary>
    [Theory(Timeout = 600000)]
    [MemberData(nameof(CheckedModels))]
    public async Task A_loaded_model_and_a_clone_have_everything_the_training_learned(string name)
    {
        await Task.Yield();
        var failures = new List<string>();
        foreach (string shape in ShapesFor(name))
        {
            var (x, y) = Data(shape);
            var model = Create(Models[name]);
            string path = Path.GetTempFileName();
            try
            {
                var untrained = Fields(model);
                try
                {
                    model.Train(x, y);
                    File.WriteAllBytes(path, model.Serialize());
                }
                catch (Exception failure)
                {
                    failures.Add($"{shape}: {failure.Message}");
                    continue;
                }

                var trained = Fields(model);
                var learned = trained.Where(field => !untrained.TryGetValue(field.Key, out var before) || before != field.Value).ToList();
                var clone = model.Clone();
                var cloned = Fields(clone);
                (clone as IDisposable)?.Dispose();
                double[] answers = model.Predict(x).ToArray();
                bool repeatable = Same(answers, model.Predict(x).ToArray());

                var loaded = JsonConvert.DeserializeObject<LoadedModel>(
                    await InNewProcess(typeof(SavedModelLibraryTests), nameof(Load), name, shape, path));
                Assert.NotNull(loaded);
                Assert.True(learned.Count > 0, $"{name}: training changed no field.");
                Assert.Equal(Array.Empty<string>(), Lost(learned, loaded.Fields).Select(field => "not in the file: " + field)
                    .Concat(Lost(learned, cloned).Select(field => "not in the clone: " + field)));
                Assert.True(!repeatable || Same(answers, loaded.Answers), $"{name}: the loaded model answers differently.");
                return;
            }
            finally
            {
                (model as IDisposable)?.Dispose();
                File.Delete(path);
            }
        }

        Assert.Fail($"{name} was not checked, because it trained on none of the data. {string.Join(" | ", failures)}");
    }

    /// <summary>
    /// Files of versions before 0.238.0 lack the interaction terms of <see cref="ExplainableBoostingClassifier{T}"/>. Such a
    /// model loads, refuses to answer, stays that way when it is saved again, and answers once its terms are put back.
    /// </summary>
    [Fact]
    public void A_classifier_file_without_its_interaction_terms_refuses_to_answer_until_they_are_put_back()
    {
        var (x, y) = Data("binary");
        var model = new ExplainableBoostingClassifier<double>(SmallClassifier(interactions: 2));
        model.Train(x, y);
        double[] answers = model.PredictProbabilities(x).ToArray();
        Assert.NotEmpty(model.InteractionTerms);

        var complete = new ExplainableBoostingClassifier<double>();
        complete.Deserialize(model.Serialize());
        Assert.Equal(answers, complete.PredictProbabilities(x).ToArray());

        var old = new ExplainableBoostingClassifier<double>();
        old.Deserialize(WithoutEntries(model.Serialize(), "ExplainableBoostingClassifier._interactionTerms"));
        Assert.Contains("Train it again", Assert.Throws<InvalidOperationException>(() => old.PredictProbabilities(x)).Message);
        Assert.Throws<InvalidOperationException>(() => old.ExplainPrediction(x.GetRow(0)));

        var savedAgain = new ExplainableBoostingClassifier<double>();
        savedAgain.Deserialize(old.Serialize());
        Assert.Throws<InvalidOperationException>(() => savedAgain.PredictProbabilities(x));

        var terms = Assert.IsType<Dictionary<(int, int), Matrix<double>>>(old.InteractionTerms);
        for (int time = 0; time < 2; time++)
        {
            foreach (var term in model.InteractionTerms) terms[term.Key] = term.Value;
            Assert.Equal(answers, old.PredictProbabilities(x).ToArray());
        }

        old.Train(x, y);
        Assert.Equal(answers.Length, old.PredictProbabilities(x).ToArray().Length);
    }

    [Fact]
    public void A_classifier_file_without_interaction_terms_answers_when_none_were_asked_for()
    {
        var (x, y) = Data("binary");
        var model = new ExplainableBoostingClassifier<double>(SmallClassifier(interactions: 0));
        model.Train(x, y);
        var old = new ExplainableBoostingClassifier<double>();
        old.Deserialize(WithoutEntries(model.Serialize(), "ExplainableBoostingClassifier._interactionTerms"));
        Assert.Equal(model.PredictProbabilities(x).ToArray(), old.PredictProbabilities(x).ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_regression_file_without_its_interaction_terms_refuses_to_answer(bool interactions)
    {
        var (x, y) = Data("continuous");
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 5, DetectInteractions = interactions, Seed = 3
        });
        model.Train(x, y);
        double[] answers = model.Predict(x).ToArray();
        var old = new ExplainableBoostingMachineRegression<double>();
        old.Deserialize(WithoutEntries(model.Serialize(), "ExplainableBoostingMachineRegression._interactionPairs",
            "ExplainableBoostingMachineRegression._interactionMatrices"));
        if (interactions) Assert.Contains("Train it again", Assert.Throws<InvalidOperationException>(() => old.Predict(x)).Message);
        else Assert.Equal(answers, old.Predict(x).ToArray());

        var complete = new ExplainableBoostingMachineRegression<double>();
        complete.Deserialize(model.Serialize());
        Assert.Equal(answers, complete.Predict(x).ToArray());
    }

    private static ExplainableBoostingClassifierOptions<double> SmallClassifier(int interactions)
        => new() { MaxRounds = 5, OuterBags = 2, MaxInteractions = interactions, Seed = 3 };

    /// <summary>
    /// A file as it is without these entries: their names, and that of the flag that marks such files, are changed to unknown
    /// ones of the same length, which loading ignores.
    /// </summary>
    private static byte[] WithoutEntries(byte[] file, params string[] names)
    {
        file = (byte[])file.Clone();
        foreach (string name in names.Append(names[0].Split('.')[0] + "._interactionTermsNotInFile"))
        {
            // BinaryWriter puts the length in front of a name, so a longer name that starts the same is not touched.
            byte[] entry = new[] { (byte)name.Length }.Concat(Encoding.UTF8.GetBytes(name)).ToArray();
            int at = Enumerable.Range(0, file.Length - entry.Length).First(start => entry.Select((value, i) => file[start + i] == value).All(same => same));
            file[at + entry.Length - 1] = (byte)'?';
        }

        return file;
    }

    private sealed class LoadedModel
    {
        public Dictionary<string, string> Fields { get; set; } = new();

        public double[] Answers { get; set; } = Array.Empty<double>();
    }

    /// <summary>Runs in the new process.</summary>
    private static string Load(string name, string shape, string path)
    {
        var model = Create(Models[name]);
        model.Deserialize(File.ReadAllBytes(path));
        return JsonConvert.SerializeObject(new LoadedModel { Fields = Fields(model), Answers = model.Predict(Data(shape).X).ToArray() });
    }

    /// <summary>Calls a static method of this assembly in a new process. .NET Framework has no worker and calls it here.</summary>
    internal static async Task<string> InNewProcess(Type type, string method, params string[] arguments)
    {
#if NET10_0_OR_GREATER
        var output = new DirectoryInfo(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        string worker = Path.Combine(output.Parent?.Parent?.Parent?.Parent?.FullName ?? string.Empty, "AiDotNet.ParameterSweepWorker",
            "bin", output.Parent?.Name ?? "Release", "net10.0", "AiDotNet.ParameterSweepWorker.dll");
        Assert.True(File.Exists(worker), $"Build the worker first: {worker}");
        var start = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true
        };
        foreach (string argument in new[] { worker, "call", type.Assembly.Location, type.FullName ?? type.Name, method }.Concat(arguments))
            start.ArgumentList.Add(argument);
        using var process = Process.Start(start) ?? throw new InvalidOperationException("Could not start the worker.");
        var text = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        Assert.True(process.ExitCode == 0, await errors);
        return (await text).Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).Last();
#else
        await Task.Yield();
        return (string)(type.GetMethod(method, BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public)
            ?.Invoke(null, arguments.ToArray<object>()) ?? string.Empty);
#endif
    }

    private static IEnumerable<string> Lost(List<KeyValuePair<string, string>> learned, Dictionary<string, string> found)
        => learned.Where(field => !found.TryGetValue(field.Key, out var value) || value != field.Value).Select(field => field.Key);

    private static bool Same(double[] a, double[] b)
        => a.Length == b.Length && a.Zip(b, (p, q) => p.Equals(q) || Math.Abs(p - q) <= 1e-12 * Math.Max(Math.Abs(p), Math.Abs(q))).All(same => same);

    /// <summary>Every value a model holds, by the path of its field, without what is marked as not being part of the file.</summary>
    private static Dictionary<string, string> Fields(object model)
    {
        var fields = new Dictionary<string, string>();
        Describe(model, string.Empty, fields, new HashSet<object>(new ByReference()), depth: 0);
        return fields;
    }

    private static void Describe(object? value, string path, Dictionary<string, string> fields, HashSet<object> seen, int depth)
    {
        switch (value)
        {
            case null: fields[path] = "null"; return;
            case double number: fields[path] = Text(new[] { number }); return;
            case string or bool or decimal or Enum: fields[path] = value.ToString() ?? string.Empty; return;
            case Vector<double> vector: fields[path] = Text(vector.ToArray()); return;
            case Matrix<double> matrix: fields[path] = $"{matrix.Rows}x{matrix.Columns} " + Text(matrix.ToArray()); return;
            case Tensor<double> tensor: fields[path] = string.Join("x", tensor.Shape.ToArray()) + " " + Text(tensor.ToArray()); return;
            case double[] numbers: fields[path] = Text(numbers); return;
        }

        var type = value.GetType();
        if (type.IsPrimitive)
        {
            fields[path] = Convert.ToString(value, CultureInfo.InvariantCulture) ?? string.Empty;
            return;
        }

        bool own = type.Namespace?.StartsWith("AiDotNet", StringComparison.Ordinal) == true
            && !type.Namespace.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal);
        bool tuple = type.Name.StartsWith("ValueTuple", StringComparison.Ordinal);
        if (depth > 12 || value is Delegate or Random || type.Name.Contains("Registry") || (!type.IsValueType && !seen.Add(value))) return;
        if (!own && value is IDictionary dictionary)
        {
            fields[path + ".Count"] = dictionary.Count.ToString(CultureInfo.InvariantCulture);
            foreach (DictionaryEntry entry in dictionary) Describe(entry.Value, $"{path}[{entry.Key}]", fields, seen, depth + 1);
        }
        else if (!own && value is IEnumerable items and ICollection)
        {
            int index = 0;
            foreach (var item in items) Describe(item, $"{path}[{index++}]", fields, seen, depth + 1);
            fields[path + ".Count"] = index.ToString(CultureInfo.InvariantCulture);
        }
        else if (own || tuple)
        {
            for (var declaring = type; declaring is not null && declaring != typeof(object); declaring = declaring.BaseType)
            {
                foreach (var field in declaring.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                {
                    var property = field.Name[0] == '<'
                        ? declaring.GetProperty(field.Name.Substring(1, field.Name.IndexOf('>') - 1),
                            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                        : null;
                    if (IsLeftOut(field) || property is not null && IsLeftOut(property)) continue;
                    Describe(field.GetValue(value), $"{path}/{declaring.Name.Split('`')[0]}.{property?.Name ?? field.Name}", fields, seen, depth + 1);
                }
            }
        }
    }

    private static bool IsLeftOut(MemberInfo member)
        => member.IsDefined(typeof(ScratchAttribute), false) || member.IsDefined(typeof(TrainingRowsAttribute), false)
            || member.IsDefined(typeof(NotSavedWithModelAttribute), false);

    private static string Text(double[] numbers)
    {
        if (numbers.Length <= 4) return string.Join(" ", numbers.Select(number => number.ToString("R", CultureInfo.InvariantCulture)));
        var bytes = new byte[8 * numbers.Length];
        Buffer.BlockCopy(numbers, 0, bytes, 0, bytes.Length);
        using var hash = SHA256.Create();
        return $"{numbers.Length} values {Convert.ToBase64String(hash.ComputeHash(bytes))}";
    }

    private sealed class ByReference : IEqualityComparer<object>
    {
        bool IEqualityComparer<object>.Equals(object? a, object? b) => ReferenceEquals(a, b);

        int IEqualityComparer<object>.GetHashCode(object value) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(value);
    }

    private static string[] ShapesFor(string name)
    {
        // A classifier saves its class labels, so the labels must not be distinct numbers.
        if (name.StartsWith("Classification", StringComparison.Ordinal) || name.EndsWith("Classifier", StringComparison.Ordinal)
            || name.StartsWith("TransferLearning.DomainAdaptation", StringComparison.Ordinal)) return new[] { "binary", "continuous" };
        if (name.StartsWith("Causal", StringComparison.Ordinal)) return new[] { "treatment" };
        if (name.StartsWith("Survival", StringComparison.Ordinal)) return new[] { "event" };
        return name.StartsWith("TimeSeries", StringComparison.Ordinal) || name.Contains(".TimeSeries.")
            ? new[] { "series", "continuous", "windows", "pairs" }
            : new[] { "continuous", "binary", "positive", "share", "series", "group" };
    }

    private static (Matrix<double> X, Vector<double> Y) Data(string shape)
    {
        var random = new Random(11);
        int rows = shape is "series" or "pairs" ? 260 : 60;
        int columns = shape switch { "series" => 1, "pairs" => 2, "windows" => 45, _ => 3 };
        var x = new Matrix<double>(rows, columns);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) x[i, j] = 0.5 + 2 * (i % 2) + random.NextDouble();
            if (shape is "treatment" or "event") x[i, 0] = random.Next(2);
            if (shape == "group") x[i, 0] = i % 5;
            if (shape == "series") x[i, 0] = 3 + Math.Sin(i * 0.5) + 0.3 * random.NextDouble();
            y[i] = shape switch
            {
                "binary" => i % 2,
                "share" => 0.05 + 0.9 * random.NextDouble(),
                "series" => 5 + Math.Sin(i * 0.5) + 0.3 * random.NextDouble(),
                _ => 1 + x[i, columns - 1] * 0.7 + 0.3 * random.NextDouble()
            };
        }

        return (x, y);
    }

    private static byte[] FileOf(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y)
    {
        try
        {
            model.Train(x, y);
            return model.Serialize();
        }
        finally
        {
            (model as IDisposable)?.Dispose();
        }
    }

    // Frees each model before the next one trains: some hold gigabytes.
    public void Dispose()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
    }

    // Small enough to train in seconds; what a model saves does not depend on them.
    private static readonly Dictionary<string, int> SmallOptions = new()
    {
        ["Epochs"] = 2, ["MaxEpochs"] = 2, ["TrainingEpochs"] = 2, ["MaxIterations"] = 5, ["LookbackWindow"] = 48,
        ["ForecastHorizon"] = 24, ["TrainingSteps"] = 2, ["BatchSize"] = 8,
        ["ModelDim"] = 16, ["FeedForwardDim"] = 32, ["NumTokens"] = 64, ["HiddenSize"] = 8, ["HiddenLayerSize"] = 8, ["NumLayers"] = 1, ["NumEncoderLayers"] = 1,
        ["NumDecoderLayers"] = 1, ["NumBlocksPerStack"] = 1,
        // Ends the training itself: a timeout of the test would leave it running beside the other tests.
        ["MaxTrainingTimeSeconds"] = 60
    };

    private static IFullModel<double, Matrix<double>, Vector<double>> Create(Type type)
    {
        foreach (var constructor in type.GetConstructors().OrderBy(candidate => candidate.GetParameters().Length))
        {
            var parameters = constructor.GetParameters();
            var arguments = new object?[parameters.Length];
            if (!parameters.All(parameter => TryArgument(parameter, out arguments[parameter.Position]))) continue;

            object model = constructor.Invoke(arguments);
            // Mixed models need a grouping column; "group" data has one in column 0.
            var grouping = type.GetMethod("AddRandomIntercept");
            grouping?.Invoke(model, grouping.GetParameters().Select(parameter =>
                parameter.HasDefaultValue ? parameter.DefaultValue
                : parameter.ParameterType == typeof(string) ? (object)"group" : 0).ToArray());
            return Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(model);
        }

        throw new InvalidOperationException("No constructor can be called with defaults.");
    }

    private static bool TryArgument(ParameterInfo parameter, out object? argument)
    {
        argument = null;
        var type = parameter.ParameterType;
        if (typeof(ModelOptions).IsAssignableFrom(type) && !type.IsAbstract && type.GetConstructor(Type.EmptyTypes) is not null)
        {
            argument = Activator.CreateInstance(type);
            foreach (var option in SmallOptions)
            {
                var property = type.GetProperty(option.Key);
                if (property is { CanWrite: true } && property.PropertyType == typeof(int)) property.SetValue(argument, option.Value);
            }

            return true;
        }

        if (parameter.Name is "maxIterations" or "epochs" or "iterations" && type == typeof(int))
        {
            // Fits of this one stop with an error before they converge.
            argument = parameter.Member.DeclaringType?.Name.StartsWith("StudentT", StringComparison.Ordinal) == true ? 200 : 5;
            return true;
        }

        if (parameter.HasDefaultValue)
        {
            argument = parameter.DefaultValue is { } value && Nullable.GetUnderlyingType(type) is { IsEnum: true } enumeration
                ? Enum.ToObject(enumeration, value)
                : parameter.DefaultValue;
            return true;
        }

        if (type == typeof(IKernelFunction<double>)) argument = new GaussianKernel<double>(1.0);
        else if (parameter.Name == "numTasks") argument = 1;
        return argument is not null;
    }

    private static Type? Close(Type definition)
    {
        try
        {
            return definition.MakeGenericType(typeof(double));
        }
        catch (ArgumentException)
        {
            return null; // a constraint that double does not meet
        }
    }

    private static string NameOf(Type type) => (type.FullName ?? type.Name).Split('`')[0].Replace("AiDotNet.", string.Empty);

    private static bool IsWhole(double value) => value == Math.Floor(value);

    /// <summary>Whether a number is in the sorted list, within the rounding of its text form.</summary>
    private static bool Contains(double[] sorted, double value)
    {
        double tolerance = Math.Abs(value) * 1e-11;
        int index = Array.BinarySearch(sorted, value - tolerance);
        if (index < 0) index = ~index;
        return index < sorted.Length && sorted[index] <= value + tolerance;
    }

    private static double[] Numbers(byte[] file)
    {
        var found = new HashSet<double>();
        Collect(file, found, depth: 0);
        return found.Where(value => !double.IsNaN(value)).OrderBy(value => value).ToArray();
    }

    private static void Collect(byte[] bytes, HashSet<double> found, int depth)
    {
        for (int i = 0; i + 8 <= bytes.Length; i++)
        {
            // The range of the data above; other bytes that happen to form a number are skipped.
            double value = BitConverter.ToDouble(bytes, i);
            if (value > 0.01 && value < 100) found.Add(value);
        }

        string text = Encoding.UTF8.GetString(bytes);
        foreach (Match number in Regex.Matches(text, @"-?[0-9]+\.[0-9]+(?:[eE][-+]?[0-9]+)?"))
        {
            found.Add(double.Parse(number.Value, CultureInfo.InvariantCulture));
        }

        if (depth == 4) return;
        foreach (Match encoded in Regex.Matches(text, "\"([A-Za-z0-9+/]{40,}={0,2})\""))
        {
            string value = encoded.Groups[1].Value;
            if (value.Length % 4 == 0) Collect(Convert.FromBase64String(value), found, depth + 1);
        }
    }
}
