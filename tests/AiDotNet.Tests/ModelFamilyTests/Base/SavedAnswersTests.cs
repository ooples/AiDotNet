using System.Reflection;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Configuration;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.Algorithms;
using AiDotNet.TransferLearning.FeatureMapping;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>What a trained network answers after it was loaded or copied, compared with its own answers.</summary>
internal interface ISavedAnswersFixture
{
    /// <summary>Trains the fixture's network and returns what is wrong with a loaded and a copied one, or null.</summary>
    Task<string?> CompareSavedAnswersAsync();
}

public abstract partial class NeuralNetworkModelTestBase<T> : ISavedAnswersFixture
{
    async Task<string?> ISavedAnswersFixture.CompareSavedAnswersAsync()
    {
        await InitializeAsync();
        try
        {
            using var created = CreateNetwork();
            if (created is not NeuralNetworkBase<T> network) return "The fixture's model is not a NeuralNetworkBase.";
            var rng = ModelTestHelpers.CreateSeededRandom();
            var input = CreateRandomTensor(EffectiveInputShape, rng);
            var probes = new[] { input, CreateRandomTensor(EffectiveInputShape, rng), CreateRandomTensor(EffectiveInputShape, rng) };
            if (!TrainingInvariantsNotApplicable(created))
            {
                var target = CreateLossCompatibleTarget(created, ShapeCheckedOutputShape, rng);
                int iterations = ResolveConformanceTrainingIterations(created, TrainingIterations);
                for (int i = 0; i < iterations; i++) TrainOn(created, input, target);
            }

            return SavedAnswersTests.CompareAnswers(network, () => (NeuralNetworkBase<T>)CreateNetwork(), probes);
        }
        finally
        {
            await DisposeAsync();
        }
    }
}

/// <summary>
/// Every tabular network, tabular data generator and multi-label classifier must answer the same after it was saved and loaded, or copied.
/// </summary>
public class SavedAnswersTests
{
    private static readonly string[] Families = { "AiDotNet.NeuralNetworks.Tabular", "AiDotNet.NeuralNetworks.SyntheticData" };

    // Networks of other families that once gave other answers after loading.
    private static readonly string[] Others = { "HTMNetwork", "SegNeXt", "MemFlow", "Zamba2LanguageModel" };

    private static bool IsNetwork(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(NeuralNetworkBase<>)) return true;
        return false;
    }

    public static IEnumerable<object[]> Models()
        => typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsPublic: true, IsGenericTypeDefinition: true } && IsNetwork(type))
            .Select(type => (Name: type.Name.Split('`')[0], type.Namespace))
            .Where(model => Families.Contains(model.Namespace) || Others.Contains(model.Name))
            .Select(model => model.Name).Distinct().OrderBy(name => name, StringComparer.Ordinal)
            .Select(name => new object[] { name });

    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [MemberData(nameof(Models))]
    public async Task LoadedAndCopiedModel_AnswersLikeTheOriginal(string model)
    {
        await Task.Yield();
        var fixtures = typeof(SavedAnswersTests).Assembly.GetTypes()
            .Where(type => !type.IsAbstract && type.Name == model + "Tests" && typeof(ISavedAnswersFixture).IsAssignableFrom(type)).ToList();
        Assert.True(fixtures.Count > 0, $"{model} has no model family fixture, so nothing checks what it answers after loading.");
        foreach (var fixture in fixtures)
        {
            string? problem = await ((ISavedAnswersFixture)Activator.CreateInstance(fixture)!).CompareSavedAnswersAsync();
            Assert.True(problem is null, $"{fixture.FullName}:{Environment.NewLine}{problem}");
        }
    }

    public static IEnumerable<object[]> MultiLabelClassifiers()
        => typeof(MultiLabelClassifierBase<>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsPublic: true, IsGenericTypeDefinition: true }
                && type.BaseType is { IsGenericType: true } parent && parent.GetGenericTypeDefinition() == typeof(MultiLabelClassifierBase<>))
            .Select(type => type.Name).OrderBy(name => name, StringComparer.Ordinal).Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(MultiLabelClassifiers))]
    public void LoadedAndCopiedMultiLabelClassifier_AnswersLikeTheOriginal(string name)
    {
        var type = typeof(MultiLabelClassifierBase<>).Assembly.GetType("AiDotNet.Classification.MultiLabel." + name, throwOnError: true)!
            .MakeGenericType(typeof(double));
        var constructor = type.GetConstructors().OrderBy(c => c.GetParameters().Count(p => !p.HasDefaultValue)).First();
        MultiLabelClassifierBase<double> Create() => (MultiLabelClassifierBase<double>)constructor.Invoke(
            BindingFlags.OptionalParamBinding, null, constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);

        var rng = ModelTestHelpers.CreateSeededRandom();
        var x = new Matrix<double>(60, 4);
        var y = new Matrix<double>(60, 3);
        for (int row = 0; row < x.Rows; row++)
        {
            for (int column = 0; column < x.Columns; column++) x[row, column] = rng.NextDouble() * 2 - 1;
            for (int label = 0; label < y.Columns; label++) y[row, label] = x[row, label] + 0.3 * x[row, 3] > 0 ? 1 : 0;
        }

        double[] Answers(MultiLabelClassifierBase<double> model)
        {
            var answers = model.PredictMultiLabelProbabilities(x);
            return Enumerable.Range(0, answers.Rows).SelectMany(row => Enumerable.Range(0, answers.Columns).Select(label => answers[row, label])).ToArray();
        }

        using var trained = Create();
        // AiModelBuilder reads the parameters of a model before it trains it.
        _ = trained.ParameterLayout;
        trained.Train(x, y);
        var expected = Answers(trained);
        using var copy = (MultiLabelClassifierBase<double>)trained.DeepCopy();
        Assert.Null(Difference(expected, Answers(copy)));
        using var loaded = Create();
        loaded.Deserialize(trained.Serialize());
        Assert.Null(Difference(expected, Answers(loaded)));
        Assert.Equal(trained.GetParameters().ToArray(), loaded.GetParameters().ToArray());
    }

    /// <summary>A wrapper without state of its own must leave the state block of the model it wraps alone.</summary>
    [Fact]
    public void LoadedAndCopiedWrappedForest_AnswersLikeTheOriginal()
    {
        static MappedRandomForestModel<double> Create() => new(
            new RandomForestRegression<double>(new RandomForestRegressionOptions { Seed = 42, NumberOfTrees = 10 }),
            new LinearFeatureMapper<double>(), targetFeatures: 3);

        var rng = ModelTestHelpers.CreateSeededRandom();
        var x = new Matrix<double>(60, 3);
        var y = new Vector<double>(60);
        for (int row = 0; row < x.Rows; row++)
        {
            for (int column = 0; column < x.Columns; column++) x[row, column] = rng.NextDouble() * 2 - 1;
            y[row] = 3 * x[row, 0] - 2 * x[row, 1] + 5;
        }

        using var trained = Create();
        trained.Train(x, y);
        double[] expected = trained.Predict(x).ToArray();
        using var copy = trained.DeepCopy();
        Assert.Null(Difference(expected, copy.Predict(x).ToArray()));
        using var loaded = Create();
        loaded.Deserialize(trained.Serialize());
        Assert.Null(Difference(expected, loaded.Predict(x).ToArray()));
    }

    /// <summary>Compares what loaded and copied networks answer with the trained one's own answers; null when they agree.</summary>
    internal static string? CompareAnswers<T>(NeuralNetworkBase<T> network, Func<NeuralNetworkBase<T>> create, Tensor<T>[] probes)
    {
        var numbers = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        double[] Answers(NeuralNetworkBase<T> model, bool compiled)
        {
            model.SetTrainingMode(false);
            var predictor = compiled ? new CompiledNeuralPredictor<T>(model, JitCompilationConfig.Default) : null;
            return probes.SelectMany(probe => (predictor is null ? model.Predict(probe) : predictor.Predict(new[] { probe })[0])
                .ToArray().Select(value => numbers.ToDouble(value))).ToArray();
        }

        var plain = Answers(network, compiled: false);
        var problems = new List<string>();
        void Compare(string what, Func<double[]> answers)
        {
            try
            {
                if (Difference(plain, answers()) is { } difference) problems.Add($"{what}: {difference}");
            }
            // Every exception is an answer this model failed to give; the test lists it with the others.
            catch (Exception error) { problems.Add($"{what}: {error.GetType().Name}: {error.Message}"); }
        }

        string path = Path.Combine(Path.GetTempPath(), "aidotnet-answers-" + Guid.NewGuid().ToString("N") + ".bin");
        try
        {
            Compare("asked again", () => Answers(network, compiled: false));
            using (var copy = (NeuralNetworkBase<T>)network.DeepCopy())
            {
                Compare("copied", () => Answers(copy, compiled: false));
                Compare("copied, compiled", () => Answers(copy, compiled: true));
            }

            network.SaveModel(path);
            using (var loaded = create())
            {
                Compare("loaded", () =>
                {
                    loaded.LoadModel(path);
                    return Answers(loaded, compiled: false);
                });
                Compare("loaded, compiled", () => Answers(loaded, compiled: true));
            }

            Compare("after saving", () => Answers(network, compiled: false));
            Compare("compiled", () => Answers(network, compiled: true));
            Compare("after compiling", () => Answers(network, compiled: false));
        }
        catch (Exception error) { problems.Add($"{error.GetType().Name}: {error.Message}"); }
        finally { File.Delete(path); }

        return problems.Count == 0 ? null : string.Join(Environment.NewLine, problems);
    }

    [Fact]
    public void Difference_SeesWhatIsNotFinite()
    {
        const double infinite = double.PositiveInfinity;
        Assert.NotNull(Difference(new[] { infinite, 1 }, new double[] { 0, 99 }));
        Assert.NotNull(Difference(new[] { infinite, 1 }, new[] { infinite, 99 }));
        Assert.NotNull(Difference(new[] { infinite, 1 }, new[] { -infinite, 1 }));
        Assert.NotNull(Difference(new[] { double.NaN, 1 }, new[] { double.NaN, 1 }));
        Assert.Null(Difference(new[] { -infinite, 1 }, new[] { -infinite, 1 }));
        Assert.Null(Difference(new double[] { 1, 2 }, new double[] { 1, 2 }));
    }

    [Fact]
    public void Difference_MeasuresEachAnswerByItsOwnSize()
    {
        Assert.NotNull(Difference(new[] { 1e6, 1 }, new[] { 1e6, 2 }));
        Assert.NotNull(Difference(new[] { 100, 0.01 }, new[] { 100, 0.0101 }));
        Assert.Null(Difference(new[] { 1e6, 1 }, new[] { 1e6, 1.000001 }));
        Assert.Null(Difference(new[] { 1.0, 0 }, new[] { 1.0, 1e-8 }));
    }

    /// <summary>Describes how two lists of answers differ by more than the last digits of a float, or returns null.</summary>
    internal static string? Difference(double[] expected, double[] actual)
    {
        if (expected.Length == 0) return "the model gave no answers";
        if (expected.Length != actual.Length) return $"{expected.Length} answers against {actual.Length}";
        // An infinite answer (a masked score) must be the same one; it says nothing about the size of the others.
        if (expected.Concat(actual).Any(double.IsNaN)) return "an answer is not a number";
        double scale = expected.Select(Math.Abs).Where(value => !double.IsInfinity(value)).DefaultIfEmpty(0).Max();
        // One digit of a float at the largest answer: an answer near zero is the difference of values of that size.
        double lastDigit = scale / (1 << 23);
        int count = 0, worst = 0;
        double largest = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i].Equals(actual[i])) continue;
            double gap = Math.Abs(expected[i] - actual[i]);
            if (gap <= 1e-5 * Math.Abs(expected[i]) + lastDigit) continue;
            count++;
            if (gap <= largest) continue;
            largest = gap;
            worst = i;
        }

        return count == 0 ? null
            : FormattableString.Invariant($"{count} of {expected.Length} answers differ, by up to {largest:E2} (answer {worst}: {expected[worst]:R} against {actual[worst]:R})");
    }
}
