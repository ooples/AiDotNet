using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.Enums;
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

    /// <summary>A file without settings, as older versions wrote it, is scored with those of the detector it is loaded into.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0.7, true)]
    [InlineData(0.2, false)]
    public async Task FileWithoutSettings_KeepsThoseOfTheInstance(double gamma, bool same)
    {
        await Task.Yield();
        var rows = Rows(4);
        var trained = new OCSVMDetector<double>(nu: 0.2, gamma: 0.7);
        trained.Fit(rows);
        byte[] file = trained.Serialize();
        // Under another name the entry is unknown, and the file reads as one without it
        byte[] name = System.Text.Encoding.UTF8.GetBytes("AnomalyDetectorBase.$settings");
        int at = Enumerable.Range(0, file.Length - name.Length).Single(i => file.Skip(i).Take(name.Length).SequenceEqual(name));
        file[at + name.Length - 1] = (byte)'z';

        var loaded = new OCSVMDetector<double>(nu: 0.2, gamma: gamma);
        loaded.Deserialize(file);

        Assert.Equal(same, trained.ScoreAnomalies(rows).ToArray().SequenceEqual(loaded.ScoreAnomalies(rows).ToArray()));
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
