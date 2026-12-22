using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.CausalDiscovery;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Preprocessing.FeatureSelection.MultiObjective;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Preprocessing.FeatureGeneration;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.OutlierHandling;
using AiDotNet.Preprocessing.PowerTransforms;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Preprocessing;

/// <summary>
/// Every transformer that derives from TransformerBase, read from the assembly, transforms the same after saving and
/// loading. In release 0.236.1, 479 of the 491 that a probe could fit did not: Transform or loading threw. A transformer that cannot be built or fitted here fails its case; none is skipped.
/// </summary>
public class TransformerPersistenceTests
{
    private static readonly Matrix<double> X = Data();
    private static readonly Vector<double> Y = Target(row => X[row, 0] > 1.5);
    private static readonly Vector<double> SecondFactor = Target(row => X[row, 1] > 1.0);

    /// <summary>The transformers that default arguments cannot build, or for which they do too much work for a test.</summary>
    private static readonly Dictionary<Type, Func<object>> WithArguments = new()
    {
        [typeof(ThresholdClipper<>)] = () => new ThresholdClipper<double>(1.0),
        [typeof(SelectFromModel<>)] = () => SelectFromModel<double>.FromImportances(
            new Vector<double>(Enumerable.Range(0, X.Columns).Select(column => (double)column).ToArray())),
        [typeof(ColumnTransformer<>)] = () => new ColumnTransformer<double>()
            .Add("scaled", new StandardScaler<double>(), new[] { 0, 2 }).Add("ranged", new MinMaxScaler<double>(), new[] { 1 }),
        [typeof(FeatureUnion<>)] = () => new FeatureUnion<double>()
            .Add("scaled", new StandardScaler<double>()).Add("ranged", new MinMaxScaler<double>()),
        [typeof(CausalDiscoverySelector<>)] = () => new CausalDiscoverySelector<double>(
            options: new CausalDiscoveryOptions { MaxIterations = 2, InnerIterations = 5 }),
        [typeof(SPEAIISelector<>)] = () => new SPEAIISelector<double>(populationSize: 10, archiveSize: 5, nGenerations: 5),
        [typeof(DifferentialEvolutionFS<>)] = () => new DifferentialEvolutionFS<double>(populationSize: 10, nGenerations: 5),
        [typeof(GeneticAlgorithmFS<>)] = () => new GeneticAlgorithmFS<double>(populationSize: 10, nGenerations: 5),
        [typeof(Isomap<>)] = () => new Isomap<double>(nNeighbors: 12),
        [typeof(DetectorBasedFilter<>)] = () => new DetectorBasedFilter<double>(new ZScoreDetector<double>(), FilterMode.Flag),
    };

    private static readonly Type[] Transformers = typeof(TransformerBase<,,>).Assembly.GetTypes()
        .Where(type => type.IsClass && !type.IsAbstract && type.IsPublic && DerivesFromTransformerBase(type)).ToArray();

    public static IEnumerable<object[]> Names => Transformers
        .Select(type => new object[] { type.FullName ?? type.Name }).OrderBy(row => (string)row[0], StringComparer.Ordinal).ToArray();

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task SavedTransformer_TransformsTheSame(string fullName)
    {
        // A worker thread, so that the timeout can end a fit that does not return.
        await Task.Run(() =>
        {
            var transformer = Create(Transformers.Single(type => (type.FullName ?? type.Name) == fullName));
            Fit(transformer);
            var expected = transformer.Transform(X);

            var loaded = Load(Save(transformer));
            Assert.True(loaded.IsFitted);
            Assert.Equal(expected.ToArray(), loaded.Transform(X).ToArray());
            Assert.Equal(expected.ToArray(), TransformerCopy.Of(transformer).Transform(X).ToArray());
        });
    }

    [Fact(Timeout = 60000)]
    public async Task EveryTransformerGivenArguments_StillExists()
    {
        await Task.Yield();
        Assert.All(WithArguments.Keys, type => Assert.Contains(type, Transformers));
    }

    private sealed class Counter
    {
        public int Calls { get; set; }
    }

    /// <summary>Holds objects of its own in every way a field can.</summary>
    private sealed class Holder : IDataTransformer<double, Matrix<double>, Matrix<double>>
    {
        public readonly Counter Own = new();
        public readonly Counter SameAsOwn;
        public readonly List<(string Name, Counter Counter)> Listed = new();
        public readonly Dictionary<Counter, Counter[]> ByObject = new();
        public readonly HashSet<Counter> Set = new();
        public readonly object[,] Grid = new object[1, 2];
        public readonly Func<int> CountOwn;
        public readonly Holder Self;

        public Holder(Func<int> shared)
        {
            SameAsOwn = Own;
            Listed.Add(("own", Own));
            ByObject[Own] = new[] { Own, new Counter() };
            Set.Add(Own);
            Grid[0, 1] = Own;
            CountOwn = ReadOwn;
            Shared = shared;
            Self = this;
        }

        public Func<int> Shared { get; }

        public bool IsFitted => true;

        public int[]? ColumnIndices => null;

        public bool SupportsInverseTransform => false;

        private int ReadOwn() => Own.Calls;

        public void Fit(Matrix<double> data) => Own.Calls++;

        public Matrix<double> Transform(Matrix<double> data) => data;

        public Matrix<double> FitTransform(Matrix<double> data) => data;

        public Matrix<double> InverseTransform(Matrix<double> data) => data;

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => inputFeatureNames ?? Array.Empty<string>();
    }

    /// <summary>One object in the original is one object in the copy, wherever it is held, and never the same one.</summary>
    [Fact(Timeout = 60000)]
    public async Task ACopy_OwnsTheObjectsOfAUsersTransformer()
    {
        await Task.Yield();
        var original = new Holder(() => 7);
        original.Fit(X);
        var copy = TransformerCopy.Of(original);

        copy.Fit(X);
        copy.Fit(X);
        Assert.Equal(1, original.Own.Calls);
        Assert.Equal(3, copy.Own.Calls);

        Assert.Same(copy.Own, copy.SameAsOwn);
        Assert.Same(copy.Own, Assert.Single(copy.Listed).Counter);
        Assert.Same(copy.Own, copy.ByObject[copy.Own][0]);
        Assert.NotSame(original.ByObject[original.Own][1], copy.ByObject[copy.Own][1]);
        Assert.Contains(copy.Own, copy.Set);
        Assert.Same(copy.Own, copy.Grid[0, 1]);
        Assert.Same(copy, copy.Self);
        Assert.Equal(3, copy.CountOwn());
        Assert.Equal(1, original.CountOwn());
        Assert.Same(original.Shared, copy.Shared);

        // In a pipeline too, whether its transformer is a step or inside a union.
        var pipeline = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>();
        pipeline.Add(original);
        var copied = Assert.IsType<Holder>(Assert.Single(pipeline.DeepCopy().Steps).Transformer);
        Assert.NotSame(original.Own, copied.Own);
        Assert.Same(copied.Own, copied.Grid[0, 1]);
    }

    /// <summary>The filter's detector is saved as a model, so its settings and fitted state come back with it.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("zscore", FilterMode.Flag)]
    [InlineData("neighbors", FilterMode.Flag)]
    [InlineData("neighbors", FilterMode.ReplaceWithMedian)]
    [InlineData("forest", FilterMode.Flag)]
    [InlineData("forest", FilterMode.ReplaceWithMean)]
    public async Task SavedDetectorFilter_FindsTheSameOutliers(string kind, FilterMode mode)
    {
        await Task.Yield();
        var filter = new DetectorBasedFilter<double>(Detector(kind), mode);
        filter.Fit(X);
        var expected = filter.Transform(X);

        var loaded = Assert.IsType<DetectorBasedFilter<double>>(Load(Save(filter)));
        Assert.Equal(filter.Detector.GetType(), loaded.Detector.GetType());
        Assert.Equal(expected.ToArray(), loaded.Transform(X).ToArray());
        Assert.Equal(filter.Detector.ScoreAnomalies(X).ToArray(), loaded.Detector.ScoreAnomalies(X).ToArray());
        if (loaded.Detector is KNNDetector<double> neighbors) Assert.Equal(7, neighbors.K);
    }

    private static IAnomalyDetector<double> Detector(string kind) => kind switch
    {
        "zscore" => new ZScoreDetector<double>(2.0),
        "neighbors" => new KNNDetector<double>(k: 7),
        _ => new IsolationForest<double>(numTrees: 20, randomSeed: 3),
    };

    public static IEnumerable<object[]> BuilderPreprocessing => BuilderTransformers.Keys.Select(name => new object[] { name });

    private static readonly Dictionary<string, Func<TransformerBase<double, Matrix<double>, Matrix<double>>>> BuilderTransformers = new()
    {
        ["columns"] = () => (ColumnTransformer<double>)WithArguments[typeof(ColumnTransformer<>)](),
        ["union"] = () => (FeatureUnion<double>)WithArguments[typeof(FeatureUnion<>)](),
        ["power"] = () => new PowerTransformer<double>(),
        ["quantile"] = () => new QuantileTransformer<double>(),
        ["incremental-pca"] = () => new IncrementalPCA<double>(nComponents: 2),
        ["kernel-pca"] = () => new KernelPCA<double>(nComponents: 2, gamma: 0.1),
        ["imputer"] = () => new KNNImputer<double>(),
        ["detector"] = () => new DetectorBasedFilter<double>(Detector("neighbors"), FilterMode.Flag),
    };

    /// <summary>The user's route: configured on the builder, saved with the model, loaded, used on new rows.</summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(BuilderPreprocessing))]
    public async Task ModelSavedWithItsPreprocessing_PredictsTheSame(string name)
    {
        await Task.Yield();
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigurePreprocessing(BuilderTransformers[name]())
            .ConfigureModel(new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1 }))
            .Build(X);
        var fresh = Data(11);
        var expected = built.Predict(fresh).ToArray();

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new KMeans<double>());
            Assert.Equal(expected, loaded.Predict(fresh).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task ClonedPipeline_IsFittedApartFromItsSource()
    {
        await Task.Yield();
        // A lambda cannot be saved, but it can be copied; the nested transformers must be copied too.
        var pipeline = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>()
            .Add("function", new FunctionTransformer<double>(matrix => matrix))
            .Add("union", (FeatureUnion<double>)WithArguments[typeof(FeatureUnion<>)]())
            .Add("nested", new ColumnTransformer<double>().Add("scaled", new StandardScaler<double>(), new[] { 0, 1 }));
        var expected = pipeline.FitTransform(X);

        var clone = pipeline.Clone();
        Assert.False(clone.IsFitted);
        Assert.Equal(pipeline.Steps.Select(step => step.Name), clone.Steps.Select(step => step.Name));
        Assert.All(Enumerable.Range(0, pipeline.Count), i => Assert.NotSame(pipeline.Steps[i].Transformer, clone.Steps[i].Transformer));

        var other = Data(11);
        for (int i = 0; i < other.Rows; i++) other[i, 0] += 100;
        var cloned = clone.FitTransform(other);
        Assert.NotEqual(expected.ToArray(), cloned.ToArray());
        Assert.Equal(expected.ToArray(), pipeline.Transform(X).ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task AFileWithoutAField_IsRefusedByName()
    {
        await Task.Yield();
        var scaler = new MaxAbsScaler<double>();
        scaler.Fit(X);
        var document = JObject.Parse(Save(scaler));
        string field = document.Properties().Select(property => property.Name).First(name => name.StartsWith("_", StringComparison.Ordinal));
        Assert.True(document.Remove(field));
        var error = Assert.Throws<JsonSerializationException>(() => Load(document.ToString()));
        Assert.Contains(field, error.Message, StringComparison.Ordinal);
    }

    public static IEnumerable<object[]> ReleasedScalers
        => Released().Select(entry => new object[] { entry["name"]?.Value<string>() ?? string.Empty });

    /// <summary>
    /// Files written by release 0.236.1 still load and give that release's output
    /// (scripts/reference-fixtures/released_scalers).
    /// </summary>
    [Theory(Timeout = 60000)]
    [MemberData(nameof(ReleasedScalers))]
    public async Task AFileFromAnEarlierRelease_StillLoads(string name)
    {
        await Task.Yield();
        var entry = Released().Single(candidate => candidate["name"]?.Value<string>() == name);
        // The file names .NET's own library; .NET Framework calls the one that holds double mscorlib.
        string saved = (entry["saved"]?.ToString() ?? string.Empty)
            .Replace("System.Private.CoreLib", typeof(double).Assembly.GetName().Name);
        var expected = Rows(entry, "output");
        var actual = Load(saved).Transform(Rows(entry, "input"));
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++) Assert.Equal(expected[i, j], actual[i, j], 12);
        }
    }

    private static JToken[] Released() => JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "IntegrationTests", "Preprocessing", "ReferenceData", "released_scalers.json")))["cases"]?.ToArray()
        ?? throw new InvalidOperationException("The reference has no cases.");

    private static Matrix<double> Rows(JToken entry, string field)
    {
        var rows = entry[field]?.ToObject<double[][]>() ?? throw new InvalidOperationException($"The case has no {field}.");
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = rows[i][j];
        }

        return matrix;
    }

    private static string Save(TransformerBase<double, Matrix<double>, Matrix<double>> transformer)
        => JsonConvert.SerializeObject(transformer, typeof(TransformerBase<double, Matrix<double>, Matrix<double>>), Settings());

    private static TransformerBase<double, Matrix<double>, Matrix<double>> Load(string json)
        => JsonConvert.DeserializeObject<TransformerBase<double, Matrix<double>, Matrix<double>>>(json, Settings())
           ?? throw new InvalidOperationException("Nothing was loaded.");

    private static JsonSerializerSettings Settings()
        => PreprocessingPipeline<double, Matrix<double>, Matrix<double>>.PersistenceSettings();

    private static TransformerBase<double, Matrix<double>, Matrix<double>> Create(Type open)
    {
        if (WithArguments.TryGetValue(open, out var create))
        {
            return (TransformerBase<double, Matrix<double>, Matrix<double>>)create();
        }

        var constructor = open.MakeGenericType(typeof(double)).GetConstructors()
            .FirstOrDefault(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional))
            ?? throw new InvalidOperationException($"{open.FullName} needs arguments: add it to {nameof(WithArguments)}.");
        var arguments = constructor.GetParameters().Select(_ => Type.Missing).ToArray();
        return (TransformerBase<double, Matrix<double>, Matrix<double>>)constructor.Invoke(
            BindingFlags.OptionalParamBinding | BindingFlags.InvokeMethod | BindingFlags.CreateInstance, null, arguments, null);
    }

    /// <summary>Calls the supervised Fit with the fewest arguments when there is one, the unsupervised Fit otherwise.</summary>
    private static void Fit(TransformerBase<double, Matrix<double>, Matrix<double>> transformer)
    {
        var supervised = transformer.GetType().GetMethods()
            .Where(method => method.Name == "Fit" && method.GetParameters().Length > 1)
            .OrderBy(method => method.GetParameters().Length).FirstOrDefault();
        if (supervised is null)
        {
            transformer.Fit(X);
            return;
        }

        int vectors = 0;
        var arguments = supervised.GetParameters().Select((parameter, position) => (object)(
            position == 0 ? X
            : parameter.ParameterType == typeof(Vector<double>) ? (vectors++ == 0 ? Y : SecondFactor)
            : parameter.ParameterType == typeof(Matrix<double>) ? Labels()
            : parameter.ParameterType == typeof(bool[]) ? Enumerable.Range(0, X.Rows).Select(row => row % 2 == 0).ToArray()
            : throw new InvalidOperationException($"No value for {supervised.DeclaringType?.Name}.Fit({parameter})."))).ToArray();
        supervised.Invoke(transformer, arguments);
    }

    private static bool DerivesFromTransformerBase(Type type)
    {
        for (var parent = type.BaseType; parent is not null; parent = parent.BaseType)
        {
            if (parent.IsGenericType && parent.GetGenericTypeDefinition() == typeof(TransformerBase<,,>)) return true;
        }

        return false;
    }

    private static Matrix<double> Labels()
    {
        var labels = new Matrix<double>(X.Rows, 2);
        for (int i = 0; i < X.Rows; i++)
        {
            labels[i, 0] = Y[i];
            labels[i, 1] = SecondFactor[i];
        }

        return labels;
    }

    private static Vector<double> Target(Func<int, bool> isOne)
        => new(Enumerable.Range(0, X.Rows).Select(row => isOne(row) ? 1.0 : 0.0).ToArray());

    /// <summary>Forty positive rows of twelve columns, more than the ten that the selectors keep by default.</summary>
    private static Matrix<double> Data(int seed = 3)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var data = new Matrix<double>(40, 12);
        for (int i = 0; i < data.Rows; i++)
        {
            double a = random.NextDouble() * 3, b = random.NextDouble() * 2;
            var row = new[] { a, b, 1 + Math.Sin(a), a * b / 3, 2 + Math.Cos(b) };
            for (int j = 0; j < data.Columns; j++)
            {
                data[i, j] = j < row.Length ? row[j] + 0.05 * random.NextDouble() : 3 * random.NextDouble();
            }
        }

        return data;
    }
}
