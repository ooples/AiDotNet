using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>Every detector, trained with settings other than the defaults and loaded into a default instance, scores the same.</summary>
public class DetectorSettingsTests
{
    // A value other than the default for every constructor parameter. A new detector or parameter without one fails the test.
    private static readonly Dictionary<string, object> Shared = new()
    {
        ["contamination"] = 0.2, ["randomSeed"] = 7, ["epochs"] = 2, ["learningRate"] = 0.003, ["hiddenDim"] = 8, ["latentDim"] = 3,
        ["numTrees"] = 12, ["maxSamples"] = 30, ["k"] = 6, ["nEstimators"] = 4, ["maxIterations"] = 70, ["nu"] = 0.2, ["gamma"] = 0.7,
        ["seqLength"] = 8, ["alpha"] = 0.1, ["tolerance"] = 1e-4, ["seasonLength"] = 5, ["supportFraction"] = 0.7,
        ["scaleFactor"] = 1.2, ["nComponents"] = 2, ["windowSize"] = 5,
    };

    private static readonly Dictionary<string, object> Own = new()
    {
        ["LDCOFDetector.options"] = new LDCOFDetectorOptions { NumClusters = 3, Alpha = 0.7, Beta = 2, Contamination = 0.2 },
        ["CBLOFDetector.nClusters"] = 3, ["CBLOFDetector.alpha"] = 0.7, ["CBLOFDetector.beta"] = 2,
        ["DBSCANDetector.epsilon"] = 1.1, ["DBSCANDetector.minPts"] = 4,
        ["HDBSCANDetector.minClusterSize"] = 6, ["HDBSCANDetector.minSamples"] = 3,
        ["LOCIDetector.alpha"] = 0.4, ["LOCIDetector.kMax"] = 15,
        ["LoOPDetector.lambda"] = 2.0, ["LocalOutlierFactor.numNeighbors"] = 7, ["SOSDetector.perplexity"] = 8.0,
        ["FeatureBaggingDetector.maxFeatures"] = 0.8, ["FeatureBaggingDetector.combination"] = FeatureBaggingDetector<double>.CombinationMethod.Maximum,
        ["LSCPDetector.localRegionSize"] = 12, ["RandomSubspaceDetector.maxFeatures"] = 2,
        ["SUODDetector.useRandomProjection"] = false, ["SUODDetector.nProjectedFeatures"] = 2,
        ["XGBODDetector.boostingRounds"] = 9,
        ["KernelPCADetector.varianceRatio"] = 0.8, ["KernelPCADetector.kernel"] = KernelType.Polynomial,
        ["PCADetector.varianceThreshold"] = 0.7, ["RobustPCADetector.lambda"] = 0.3,
        ["AnoGANDetector.inferenceSteps"] = 5, ["AnoGANDetector.discriminationWeight"] = 0.3,
        ["AutoencoderDetector.encodingDim"] = 3, ["AutoencoderDetector.batchSize"] = 10,
        ["DAGMMDetector.numMixtures"] = 2, ["DeepSVDDDetector.outputDim"] = 4, ["DevNetDetector.marginScale"] = 3.0,
        ["GANomalyDetector.adversarialWeight"] = 2.0, ["GANomalyDetector.contextualWeight"] = 20.0, ["GANomalyDetector.encoderWeight"] = 3.0,
        ["BayesianDetector.priorStrength"] = 5.0,
        ["ESDDetector.maxOutliers"] = 4, ["GESDDetector.maxOutliers"] = 4,
        ["HampelDetector.threshold"] = 2.0, ["IQRDetector.multiplier"] = 1.0, ["MADDetector.madThreshold"] = 2.5,
        ["ModifiedZScoreDetector.modifiedZThreshold"] = 2.5, ["PercentileDetector.lowPercentile"] = 10.0,
        ["PercentileDetector.highPercentile"] = 80.0, ["ZScoreDetector.zThreshold"] = 2.0,
        ["ARIMADetector.p"] = 1, ["ARIMADetector.d"] = 0, ["ARIMADetector.q"] = 1,
        ["AnomalyTransformerDetector.modelDim"] = 8, ["AnomalyTransformerDetector.numHeads"] = 2,
        ["MatrixProfileDetector.subsequenceLength"] = 6, ["MatrixProfileDetector.exclusionZone"] = 2,
        ["MovingAverageDetector.stdThreshold"] = 2.0,
        ["NBEATSDetector.numStacks"] = 1, ["NBEATSDetector.numBlocks"] = 2, ["NBEATSDetector.lookback"] = 6,
        ["STLDetector.trendSmoothness"] = 9, ["SeasonalHybridESDDetector.maxAnomalies"] = 6,
        ["ExtendedIsolationForest.extensionLevel"] = 1,
        ["SCiForest.attributesPerHyperplane"] = 3, ["SCiForest.hyperplanesPerNode"] = 4,
    };

    private static readonly string[] SeriesOnly =
    {
        "ARIMADetector", "MatrixProfileDetector", "MovingAverageDetector", "STLDetector", "SeasonalHybridESDDetector", "SpectralResidualDetector",
    };

    private static readonly Dictionary<string, Type> Definitions = (
           from type in typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
           where type.IsPublic && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 1
                 && IsDetector(type)
           select type).ToDictionary(type => type.Name.Split('`')[0]);

    public static IEnumerable<object[]> Detectors()
        => Definitions.Keys.OrderBy(name => name, StringComparer.Ordinal).Select(name => new object[] { name });

    [Fact(Timeout = 120000)]
    public async Task TheListHoldsTheDetectors()
    {
        await Task.Yield();
        Assert.True(Detectors().Count() >= 50);
    }

    [Theory(Timeout = 600000)]
    [MemberData(nameof(Detectors))]
    public async Task LoadedIntoADefaultInstance_ScoresTheSame(string name)
    {
        await Task.Yield();
        var type = Definitions[name].MakeGenericType(typeof(double));
        var rows = Rows(SeriesOnly.Contains(name) ? 1 : 4);
        var trained = Create(type, name, useDefaults: false);
        trained.Fit(rows);

        var loaded = Create(type, name, useDefaults: true);
        loaded.Deserialize(trained.Serialize());

        // Every setting is back, also those that only a new training uses
        foreach (var field in DetectorSettings.Fields(type)) Assert.Equal(field.GetValue(trained), field.GetValue(loaded));
        foreach (var property in type.GetProperties().Where(IsConstructorSetting(type)))
            Assert.Equal(property.GetValue(trained), property.GetValue(loaded));
        Assert.Equal(trained.Threshold, loaded.Threshold);
        Assert.Equal(trained.ScoreAnomalies(rows).ToArray(), loaded.ScoreAnomalies(rows).ToArray());
        Assert.Equal(trained.Predict(rows).ToArray(), loaded.Predict(rows).ToArray());
    }

    /// <summary>
    /// A file without settings, as older versions wrote it, loaded into a default detector: the same scores, a refusal, or a
    /// notice that names the settings. Never other scores without a word.
    /// </summary>
    [Theory(Timeout = 600000)]
    [MemberData(nameof(Detectors))]
    public async Task OldFileOfOtherSettings_ScoresTheSame_IsRefused_OrGivesANotice(string name)
    {
        await Task.Yield();
        var type = Definitions[name].MakeGenericType(typeof(double));
        var rows = Rows(SeriesOnly.Contains(name) ? 1 : 4);
        var trained = Create(type, name, useDefaults: false);
        trained.Fit(rows);
        var loaded = Create(type, name, useDefaults: true);

        if (Refused(loaded, WithoutSettings(trained.Serialize()))) return;

        Assert.False(MustRefuse.Contains(name), $"{name}: the file shows that it was trained with other settings.");
        bool same = trained.ScoreAnomalies(rows).ToArray().SequenceEqual(loaded.ScoreAnomalies(rows).ToArray());
        if (same) return;
        string notice = Assert.Single(((ITrainingNoticeSource)loaded).TrainingNotices);
        Assert.Contains("Missing: ", notice);
        Assert.Contains("Create the detector with the settings it was trained with", notice);
        Assert.Contains("train it again", notice);
    }

    // With the values of this test, something fitted in the file contradicts the default settings
    private static readonly string[] MustRefuse =
    {
        "CBLOFDetector", "COFDetector", "DAGMMDetector", "FastABODDetector", "FeatureBaggingDetector", "GMMDetector", "INFLODetector",
        "KernelPCADetector", "LoOPDetector", "LSCPDetector", "MatrixProfileDetector", "RandomSubspaceDetector", "SOSDetector",
        "XGBODDetector",
    };

    /// <summary>An old file of a default detector still loads into a default detector and scores the same.</summary>
    [Theory(Timeout = 600000)]
    [MemberData(nameof(Detectors))]
    public async Task OldFileOfDefaultSettings_StillLoads(string name)
    {
        await Task.Yield();
        var type = Definitions[name].MakeGenericType(typeof(double));
        var rows = Rows(SeriesOnly.Contains(name) ? 1 : 4);
        var trained = Create(type, name, useDefaults: true);
        trained.Fit(rows);
        var loaded = Create(type, name, useDefaults: true);
        loaded.Deserialize(WithoutSettings(trained.Serialize()));
        Assert.Equal(trained.ScoreAnomalies(rows).ToArray(), loaded.ScoreAnomalies(rows).ToArray());
        Assert.Equal(trained.Predict(rows).ToArray(), loaded.Predict(rows).ToArray());
    }

    /// <summary>Gamma follows from the support vectors, or the file is refused.</summary>
    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OldOneClassSvmFile_ScoresTheSame_OrIsRefused(bool linear)
    {
        await Task.Yield();
        int loadedFiles = 0;
        foreach (double nu in new[] { 0.05, 0.1, 1.0 / 3.0, 0.5 })
            foreach (double gamma in new[] { 0.001, 0.02, 0.25, 0.7, 2.0, 10.0, 1000.0 })
            {
                loadedFiles += Check(OneClass<double>(linear, nu, gamma), OneClass<double>(linear, 0.1, null), Rows(4), 1e-9);
                loadedFiles += Check(OneClass<float>(linear, nu, gamma), OneClass<float>(linear, 0.1, null), Floats(Rows(4)), 1e-3);
            }

        Assert.True(loadedFiles >= 30, $"Only {loadedFiles} of 56 files were loaded.");
    }

    // 1 if the old file was loaded, 0 if it was refused
    private static int Check<T>(AnomalyDetectorBase<T> trained, AnomalyDetectorBase<T> loaded, Matrix<T> rows, double tolerance)
    {
        trained.Fit(rows);
        if (Refused(loaded, WithoutSettings(trained.Serialize()))) return 0;
        double[] before = trained.ScoreAnomalies(rows).Select(value => Convert.ToDouble(value)).ToArray();
        double[] after = loaded.ScoreAnomalies(rows).Select(value => Convert.ToDouble(value)).ToArray();
        double spread = before.Max() - before.Min(), threshold = Convert.ToDouble(trained.Threshold);
        for (int i = 0; i < before.Length; i++)
        {
            Assert.True(Math.Abs(before[i] - after[i]) <= tolerance * spread, $"Row {i}: {before[i]} became {after[i]}.");
            // A row whose score is the threshold up to rounding can fall on either side
            if (Math.Abs(before[i] - threshold) > tolerance * spread) Assert.Equal(before[i] > threshold, after[i] > threshold);
        }

        return 1;
    }

    /// <summary>No two rows are similar at this gamma, so the file does not show it; the user can still name it.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OldOneClassSvmFileWithoutATraceOfGamma_NeedsTheGamma(bool linear)
    {
        await Task.Yield();
        var rows = Rows(4);
        var trained = OneClass<double>(linear, 0.1, 1000.0);
        trained.Fit(rows);
        byte[] file = WithoutSettings(trained.Serialize());

        Assert.True(Refused(OneClass<double>(linear, 0.1, null), file));
        var loaded = OneClass<double>(linear, 0.1, 1000.0);
        loaded.Deserialize(file);
        Assert.Equal(trained.ScoreAnomalies(rows).ToArray(), loaded.ScoreAnomalies(rows).ToArray());
    }

    /// <summary>A notice from an old file does not outlive a new training or a file with settings.</summary>
    [Fact(Timeout = 120000)]
    public async Task NoticeOfAnOldFile_EndsWithTheNextTrainingOrFile()
    {
        await Task.Yield();
        var rows = Rows(1);
        var detector = new AiDotNet.AnomalyDetection.TimeSeries.MovingAverageDetector<double>(windowSize: 5);
        detector.Fit(rows);
        byte[] file = detector.Serialize();
        var source = (ITrainingNoticeSource)detector;
        Assert.Empty(source.TrainingNotices);

        detector.Deserialize(WithoutSettings(file));
        Assert.Contains("windowSize", Assert.Single(source.TrainingNotices));
        detector.Deserialize(file);
        Assert.Empty(source.TrainingNotices);
        detector.Deserialize(WithoutSettings(file));
        detector.Train(rows, new Vector<double>(rows.Rows));
        Assert.Empty(source.TrainingNotices);
    }

    private static AnomalyDetectorBase<T> OneClass<T>(bool linear, double nu, double? gamma) => linear
        ? gamma is double g ? new OneClassSVM<T>(nu: nu, gamma: g) : new OneClassSVM<T>(nu: nu)
        : gamma is double h ? new OCSVMDetector<T>(nu: nu, gamma: h) : new OCSVMDetector<T>(nu: nu);

    private static bool Refused<T>(AnomalyDetectorBase<T> detector, byte[] file)
    {
        try
        {
            detector.Deserialize(file);
            return false;
        }
        catch (InvalidDataException)
        {
            Assert.False(detector.IsFitted);
            return true;
        }
    }

    // Under another name an entry is unknown, and the file reads as one without it. Members of an ensemble have their own.
    private static byte[] WithoutSettings(byte[] saved)
    {
        byte[] file = (byte[])saved.Clone();
        int found = 0;
        foreach (string entry in new[] { "AnomalyDetectorBase.$settings", "OCSVMDetector._fittedGamma", "OneClassSVM._fittedGamma" })
        {
            byte[] name = System.Text.Encoding.UTF8.GetBytes(entry);
            for (int i = 0; i + name.Length <= file.Length; i++)
            {
                int k = 0;
                while (k < name.Length && file[i + k] == name[k]) k++;
                if (k < name.Length) continue;
                file[i + k - 1] = (byte)'~';
                found++;
            }
        }

        Assert.True(found > 0);
        return file;
    }

    private static Matrix<float> Floats(Matrix<double> rows)
    {
        var result = new Matrix<float>(rows.Rows, rows.Columns);
        for (int i = 0; i < rows.Rows; i++)
            for (int j = 0; j < rows.Columns; j++) result[i, j] = (float)rows[i, j];
        return result;
    }

    [Fact(Timeout = 120000)]
    public async Task UnreadableSetting_IsRefused_AndChangesNothing()
    {
        await Task.Yield();
        var detector = new OneClassSVM<double>(nu: 0.2);
        string text = DetectorSettings.Write(detector);
        Assert.Throws<InvalidDataException>(() => DetectorSettings.Read(detector, "OneClassSVM._maxIterations=5\nOneClassSVM._nu=null\n"));
        Assert.Equal(text, DetectorSettings.Write(detector));
    }

    private static bool IsDetector(Type type)
    {
        for (var parent = type.BaseType; parent is not null; parent = parent.BaseType)
            if (parent.IsGenericType && parent.GetGenericTypeDefinition() == typeof(AnomalyDetectorBase<>)) return true;
        return false;
    }

    private static Func<PropertyInfo, bool> IsConstructorSetting(Type type)
    {
        var names = new HashSet<string>(LongestConstructor(type).GetParameters().Select(p => p.Name ?? string.Empty), StringComparer.OrdinalIgnoreCase);
        return property => property.CanRead && property.GetIndexParameters().Length == 0 && names.Contains(property.Name);
    }

    private static ConstructorInfo LongestConstructor(Type type)
        => type.GetConstructors().OrderByDescending(constructor => constructor.GetParameters().Length).First();

    private static AnomalyDetectorBase<double> Create(Type type, string name, bool useDefaults)
    {
        var constructor = LongestConstructor(type);
        object?[] values = constructor.GetParameters().Select(parameter =>
        {
            if (useDefaults) return Type.Missing;
            string own = name + "." + parameter.Name;
            if (!Own.TryGetValue(own, out object? value)
                && !Shared.TryGetValue(parameter.Name ?? string.Empty, out value))
                throw new InvalidOperationException($"Give {own} a value other than its default in this test.");
            Assert.NotEqual(parameter.DefaultValue, value);
            return value;
        }).ToArray();
        return (AnomalyDetectorBase<double>)constructor.Invoke(BindingFlags.OptionalParamBinding, null, values, null);
    }

    // Sines of different length and a few rows far away, from Knuth's congruential generator
    private static Matrix<double> Rows(int columns)
    {
        var rows = new Matrix<double>(80, columns);
        ulong state = 12345;
        for (int i = 0; i < rows.Rows; i++)
            for (int j = 0; j < columns; j++)
            {
                state = unchecked(state * 6364136223846793005UL + 1442695040888963407UL);
                double noise = (state >> 11) / 9007199254740992.0 - 0.5;
                rows[i, j] = Math.Sin(0.4 * i + j) * (j + 1) + noise + (i % 19 == 11 ? 6 + j : 0);
            }

        return rows;
    }
}
