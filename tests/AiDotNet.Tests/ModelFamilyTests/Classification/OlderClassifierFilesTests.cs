using System.Collections;
using System.IO.Compression;
using System.Reflection;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Online;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.TimeSeries;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Files saved before the defaults became those of the references give the answers they gave then, and learn on with the
/// settings and rules they were trained with (ReferenceData/older_classifiers.json, written by
/// scripts/reference-fixtures/released_classifiers with the older release).
/// </summary>
public class OlderClassifierFilesTests
{
    private const int Rows = 60;

    // Two machines may round the last digits differently.
    private const double Tolerance = 1e-9;

    private static readonly Lazy<JObject> Saved = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "older_classifiers.json"))));

    [Theory(Timeout = 300_000)]
    [InlineData("GaussianNaiveBayes")]
    [InlineData("ComplementNaiveBayes")]
    [InlineData("LinearDiscriminantAnalysis")]
    [InlineData("QuadraticDiscriminantAnalysis")]
    [InlineData("LabelPropagation")]
    [InlineData("LabelSpreading")]
    [InlineData("NGBoostClassifier")]
    [InlineData("HoeffdingTreeClassifier")]
    [InlineData("BalancedRandomForestClassifier")]
    [InlineData("SGDClassifier/2")]
    [InlineData("SGDClassifier/3")]
    [InlineData("PerceptronClassifier/2")]
    [InlineData("PerceptronClassifier/3")]
    [InlineData("PassiveAggressiveClassifier/2")]
    [InlineData("PassiveAggressiveClassifier/3")]
    public async Task AClassifier_AnswersAndLearnsAsBefore(string name)
    {
        await Task.Yield();
        var saved = Saved.Value[name] ?? throw new InvalidDataException($"No file for {name}.");
        IFullModel<double, Matrix<double>, Vector<double>> model = name.Split('/')[0] switch
        {
            "GaussianNaiveBayes" => new GaussianNaiveBayes<double>(),
            "ComplementNaiveBayes" => new ComplementNaiveBayes<double>(),
            "LinearDiscriminantAnalysis" => new LinearDiscriminantAnalysis<double>(),
            "QuadraticDiscriminantAnalysis" => new QuadraticDiscriminantAnalysis<double>(),
            "LabelPropagation" => new LabelPropagation<double>(),
            "LabelSpreading" => new LabelSpreading<double>(),
            "NGBoostClassifier" => new NGBoostClassifier<double>(),
            "HoeffdingTreeClassifier" => new HoeffdingTreeClassifier<double>(),
            // Its file doesn't hold the number of trees, a constructor argument.
            "BalancedRandomForestClassifier" => new BalancedRandomForestClassifier<double>(nEstimators: 5),
            "SGDClassifier" => new SGDClassifier<double>(),
            "PerceptronClassifier" => new PerceptronClassifier<double>(),
            "PassiveAggressiveClassifier" => new PassiveAggressiveClassifier<double>(),
            _ => throw new ArgumentException($"No classifier '{name}'.", nameof(name)),
        };

        model.Deserialize(Unpack(saved));
        var x = Inputs(0);
        AssertAnswers(saved["before"]!, model, x);
        AssertAnswers(saved["before"]!, model.DeepCopy(), x);

        var other = Inputs(1);
        var labels = Labels(other, (int)saved["classes"]!);
        if (FreshModel(name) is not { } fresh)
        {
            model.Train(other, labels);
            AssertAnswers(saved["again"]!, model, x);
            return;
        }

        // The older release grew these trees with a builder since replaced. What must last is the file's settings: a new
        // model with them learns the same.
        model.Train(other, labels);
        fresh.Train(other, labels);
        Assert.Equal(fresh.Predict(x).ToArray(), model.Predict(x).ToArray());
        if (model is IProbabilisticClassifier<double> loaded)
        {
            Assert.Equal(((IProbabilisticClassifier<double>)fresh).PredictProbabilities(x).ToRowVector().ToArray(),
                loaded.PredictProbabilities(x).ToRowVector().ToArray());
        }
    }

    // The settings that scripts/reference-fixtures/released_classifiers gave the model, with that release's own default for
    // SubsampleRatio.
    private static IFullModel<double, Matrix<double>, Vector<double>>? FreshModel(string name) => name switch
    {
        "NGBoostClassifier" => new NGBoostClassifier<double>(new NGBoostClassifierOptions<double>
        {
            NumberOfIterations = 5,
            Seed = 1,
            SubsampleRatio = 0.5,
        }),
        _ => null,
    };

    [Fact(Timeout = 300_000)]
    public async Task ASurvivalForest_AnswersAndLearnsAsBefore()
    {
        await Task.Yield();
        var saved = Saved.Value["RandomSurvivalForest"]!;
        var asked = new Vector<double>(new[] { 3.0, 8, 12, 20 });
        var x = Inputs(0);
        void AssertCurves(JToken expected, RandomSurvivalForest<double> model)
        {
            AssertClose(expected["survival"]!, model.PredictSurvivalProbability(x, asked).ToRowVector().ToArray());
            AssertClose(expected["hazard"]!, model.PredictHazardRatio(x).ToArray());
            AssertClose(expected["baseline"]!, model.GetBaselineSurvival(asked).ToArray());
        }

        var forest = new RandomSurvivalForest<double>();
        forest.Deserialize(Unpack(saved));
        AssertCurves(saved["before"]!, forest);
        AssertCurves(saved["before"]!, (RandomSurvivalForest<double>)forest.DeepCopy());

        var other = Inputs(1);
        var times = new Vector<double>(Rows);
        var events = new Vector<int>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            times[i] = 1 + other[i, 0] * 2 + other[i, 1] + i % 5;
            events[i] = i % 4 == 0 ? 0 : 1;
        }

        forest.FitSurvival(other, times, events);
        AssertCurves(saved["again"]!, forest);
    }

    private static void AssertAnswers(JToken expected, IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x)
    {
        Assert.Equal(expected["predicted"]!.Select(value => double.Parse((string)value!, System.Globalization.CultureInfo.InvariantCulture)),
            model.Predict(x).ToArray());
        if (expected["probabilities"] is JArray probabilities)
            AssertClose(probabilities, ((IProbabilisticClassifier<double>)model).PredictProbabilities(x).ToRowVector().ToArray());
    }

    private static void AssertClose(JToken expected, double[] actual)
    {
        double[] values = expected.Select(value => (double)value).ToArray();
        Assert.Equal(values.Length, actual.Length);
        for (int i = 0; i < values.Length; i++)
            Assert.True(Math.Abs(values[i] - actual[i]) <= Tolerance * Math.Max(1, Math.Abs(values[i])), $"value {i}: {values[i]:R} before, {actual[i]:R} now");
    }

    private static byte[] Unpack(JToken saved)
    {
        using var packed = new MemoryStream(Convert.FromBase64String((string)saved["file"]!));
        using var zip = new GZipStream(packed, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        zip.CopyTo(bytes);
        return bytes.ToArray();
    }

    // The rows and labels of scripts/reference-fixtures/released_classifiers/Program.cs.
    private static Matrix<double> Inputs(int shift)
    {
        var x = new Matrix<double>(Rows, 5);
        for (int i = 0; i < Rows; i++)
        {
            int r = i + shift * 31;
            x[i, 0] = r % 13 * 0.5;
            x[i, 1] = r * 7 % 17;
            x[i, 2] = r * 5 % 11 * 0.1;
            x[i, 3] = r * 3 % 7;
            x[i, 4] = (r * r) % 19 * 0.25;
        }

        return x;
    }

    private static Vector<double> Labels(Matrix<double> x, int classes)
    {
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            double score = x[i, 0] + 0.3 * x[i, 1] - x[i, 3] * 0.4 + i % 3;
            y[i] = classes == 2 ? (score > 5.5 ? 1 : 0) : score > 7 ? 2 : score > 4.5 ? 1 : 0;
        }

        return y;
    }
}

/// <summary>
/// Trees that split off one value per level can be saved, loaded and copied. Their nodes nest once per level in the file,
/// and Json.NET reads 64 levels unless told otherwise.
/// </summary>
public class DeepTreeFilesTests
{
    private const int Levels = 200;
    private const BindingFlags Any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    [Theory(Timeout = 300_000)]
    [InlineData("BalancedBaggingClassifier")]
    [InlineData("BalancedRandomForestClassifier")]
    [InlineData("TimeSeriesForestClassifier")]
    [InlineData("HoeffdingTreeClassifier")]
    public async Task ATreeOf200Levels_IsSavedLoadedAndCopied(string name)
    {
        await Task.Yield();
        IFullModel<double, Matrix<double>, Vector<double>> New() => name switch
        {
            "BalancedBaggingClassifier" => new BalancedBaggingClassifier<double>(nEstimators: 1, seed: 1),
            "BalancedRandomForestClassifier" => new BalancedRandomForestClassifier<double>(nEstimators: 1, seed: 1),
            "TimeSeriesForestClassifier" => new TimeSeriesForestClassifier<double>(
                new TimeSeriesForestOptions<double> { NumTrees = 1, Seed = 1 }),
            _ => new HoeffdingTreeClassifier<double>(),
        };

        // Row i holds i in every column and belongs to class i % 2. A constant series has i as its mean.
        var x = new Matrix<double>(Levels + 1, 8);
        var y = new Vector<double>(Levels + 1);
        for (int i = 0; i <= Levels; i++)
        {
            for (int c = 0; c < x.Columns; c++) x[i, c] = i;
            y[i] = i % 2;
        }

        var model = New();
        model.Train(x, y);
        GiveOneLevelPerRow(model);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());

        var loaded = New();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(y.ToArray(), loaded.Predict(x).ToArray());
        Assert.Equal(y.ToArray(), model.DeepCopy().Predict(x).ToArray());
    }

    [Theory(Timeout = 300_000)]
    [InlineData(60)]
    [InlineData(200)]
    [InlineData(2_900)]
    public async Task NestedState_IsWrittenAsBeforeAndRead(int levels)
    {
        await Task.Yield();
        var settings = new JsonSerializerSettings();
        string json = DeepJson.Write(Chain(levels), settings);
        if (levels <= Levels) Assert.Equal(JsonConvert.SerializeObject(Chain(levels), settings), json);
        Assert.Equal(levels, Length((Link?)DeepJson.Read(json, typeof(Link), settings)));

        object? held = Chain(levels);
        var source = new SerializedObjectParameterSource<double>(() => held, value => held = value, typeof(Link));
        var parameters = source.GetParameters();
        held = null;
        source.SetParameters(parameters);
        Assert.Equal(levels, Length((Link?)held));
    }

    [Fact(Timeout = 300_000)]
    public async Task StateBeyondTheLimit_IsRefusedWithAnError()
    {
        await Task.Yield();
        var settings = new JsonSerializerSettings();
        var error = Assert.Throws<InvalidOperationException>(() => DeepJson.Write(Chain(DeepJson.MaxDepth + 1), settings));
        Assert.Contains("Limit the depth", error.Message);

        string damaged = new string('[', 1_000_000);
        Assert.ThrowsAny<JsonException>(() => DeepJson.Read(damaged, typeof(Link), settings));
    }

    private sealed class Link
    {
        public string Name { get; set; } = "a \"{[\\";
        public Link? Next { get; set; }
    }

    private static Link Chain(int levels)
    {
        var first = new Link();
        for (int i = 1; i < levels; i++) first = new Link { Next = first };
        return first;
    }

    private static int Length(Link? link)
    {
        int length = 0;
        for (; link is not null; link = link.Next) length++;
        return length;
    }

    // Replaces the model's tree by one whose level i sends the value i to the left, into a leaf of class i % 2.
    private static void GiveOneLevelPerRow(object model)
    {
        object owner = model;
        string field = "_root";
        if (model is BalancedBaggingClassifier<double> or BalancedRandomForestClassifier<double>)
        {
            field = model is BalancedBaggingClassifier<double> ? "_baseClassifiers" : "_trees";
            var trees = (IList)model.GetType().GetField(field, Any)!.GetValue(model)!;
            trees[0] = Tree(trees[0]!.GetType());
            return;
        }

        if (model is TimeSeriesForestClassifier<double>)
        {
            owner = ((IList)model.GetType().GetField("_trees", Any)!.GetValue(model)!)[0]!;
            var root = owner.GetType().GetProperty("Root", Any)!;
            root.SetValue(owner, Tree(root.PropertyType));
            return;
        }

        var held = owner.GetType().GetField(field, Any)!;
        held.SetValue(owner, Tree(held.FieldType));
    }

    private static object Tree(Type type)
    {
        object below = Leaf(type, Levels % 2);
        for (int i = Levels - 1; i >= 0; i--)
        {
            object node = Activator.CreateInstance(type, nonPublic: true)!;
            Set(node, 0, "FeatureIndex", "SplitFeature");
            Set(node, i + 0.5, "Threshold", "SplitThreshold");
            Set(node, Leaf(type, i % 2), "LeftChild", "Left");
            Set(node, below, "RightChild", "Right");
            type.GetProperty("IsLeaf", Any)?.SetValue(node, false);
            below = node;
        }

        return below;
    }

    private static object Leaf(Type type, int label)
    {
        object leaf = Activator.CreateInstance(type, nonPublic: true)!;
        type.GetProperty("IsLeaf", Any)?.SetValue(leaf, true);
        type.GetProperty("PredictedClass", Any)?.SetValue(leaf, label);
        type.GetProperty("ClassProbabilities", Any)?.SetValue(leaf, new Vector<double>(new[] { 1.0 - label, label }));
        if (type.GetProperty("ClassCounts", Any)?.GetValue(leaf) is Dictionary<int, double> counts) counts[label] = 1;
        return leaf;
    }

    private static void Set(object node, object value, params string[] names)
        => names.Select(name => node.GetType().GetProperty(name, Any)).First(property => property is not null)!
            .SetValue(node, value);
}
