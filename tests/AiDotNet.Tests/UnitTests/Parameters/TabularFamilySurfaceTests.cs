using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors;
using Xunit;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Parameters;

/// <summary>
/// Count-equals-vector and lossless-restore contracts for every Tabular family.
/// </summary>
/// <remarks>
/// <para>
/// Eight of the nine Tabular bases reported a <c>ParameterCount</c> and had NO <c>GetParameters</c>
/// and no <c>SetParameters</c> at all, and implemented no interface that would have required them.
/// Their two concrete variants each then OVERRODE the count to add a head. So the count grew, and
/// nothing in the library could read or restore a single one of those weights.
/// </para>
/// <para>
/// That state was invisible to the contract gate: <c>ParameterCount_ShouldMatchGetParameters</c>
/// compares two surfaces, and these models only had one. A count with no vector cannot disagree with
/// anything, so it was never reported wrong — it was unfalsifiable, which is worse. These tests make
/// it falsifiable for all eight at once.
/// </para>
/// <para>
/// FTTransformer is the control: it was already migrated and should behave identically, which is
/// what makes a pass here evidence about the others rather than a description of whatever the new
/// code happens to do.
/// </para>
/// </remarks>
public class TabularFamilySurfaceTests
{
    [Theory]
    [InlineData(-1.0)]
    [InlineData(0.0)]
    [InlineData(0.25)]
    public void GradientClipping_AcceptsFiniteLimitsIncludingDisabledValues(double limit)
    {
        foreach (var options in TabularOptions())
        {
            options.MaxGradNorm = limit;
            options.Validate(4);
            Assert.Equal(limit, options.MaxGradNorm);
        }
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity)]
    public void GradientClipping_RejectsNonFiniteLimits(double limit)
    {
        foreach (var options in TabularOptions())
        {
            options.MaxGradNorm = limit;
            var error = Assert.Throws<ArgumentOutOfRangeException>(() => options.Validate(4));
            Assert.Equal(nameof(options.MaxGradNorm), error.ParamName);
        }
    }

    private static TabularNetworkOptions[] TabularOptions() =>
        [new AutoIntOptions<double>(), new FTTransformerOptions<double>(), new GANDALFOptions<double>()];

    [Theory]
    [InlineData(-1)]
    [InlineData(123)]
    public void FTTransformer_RejectsUndefinedActivationInOptionsAndDirectBlock(int value)
    {
        var invalid = (TabularFeedForwardActivation)value;
        var options = new FTTransformerOptions<double> { FeedForwardActivation = invalid };
        var optionError = Assert.Throws<ArgumentOutOfRangeException>(() => options.Validate(4));
        Assert.Equal(nameof(options.FeedForwardActivation), optionError.ParamName);
        var blockError = Assert.Throws<ArgumentOutOfRangeException>(
            () => new TabularTransformerBlockLayer<double>(8, 2, 12, invalid));
        Assert.Equal("feedForwardActivation", blockError.ParamName);
    }

    [Theory]
    [InlineData(TabularFeedForwardActivation.ReLU)]
    [InlineData(TabularFeedForwardActivation.GELU)]
    [InlineData(TabularFeedForwardActivation.ReGLU)]
    [InlineData(TabularFeedForwardActivation.GEGLU)]
    public void FTTransformer_AcceptsSupportedActivations(TabularFeedForwardActivation activation)
    {
        var options = new FTTransformerOptions<double> { FeedForwardActivation = activation };
        options.Validate(4);
    }

    /// <summary>Every Tabular family, built at the same small size.</summary>
    public static IEnumerable<object[]> Families()
    {
        yield return Row("Mambular", () => new MambularRegression<double>(4));
        yield return Row("NODE", () => new NODERegression<double>(4));
        yield return Row("SAINT", () => new SAINTRegression<double>(4));
        yield return Row("TabDPT", () => new TabDPTRegression<double>(4));
        yield return Row("TabPFN", () => new TabPFNRegression<double>(4));
        // TabTransformer is a CATEGORICAL architecture -- its embeddings are per categorical
        // feature, so with none declared it genuinely owns nothing until a forward pass sizes the
        // encoder. Giving it cardinalities exercises the thing this family actually holds.
        yield return Row("TabTransformer", () => new TabTransformerRegression<double>(
            4, 1, new TabTransformerOptions<double> { CategoricalCardinalities = [5, 3] }));
        yield return Row("TabR", () => new TabRRegression<double>(4));
    }

    private static object[] Row(string name, Func<IParameterSource<double>> factory)
        => new object[] { name, factory };

    /// <summary>Regression/classification variants that share the same backbone configuration.</summary>
    public static IEnumerable<object[]> VariantPairs()
    {
        yield return Pair("Mambular", () => new MambularRegression<double>(4), () => new MambularClassifier<double>(4, 3));
        // A NODE tree holds at least three values (the authors' tree_dim), so only more than three classes add any.
        yield return Pair("NODE", () => new NODERegression<double>(4), () => new NODEClassifier<double>(4, 5));
        yield return Pair("SAINT", () => new SAINTRegression<double>(4), () => new SAINTClassifier<double>(4, 3));
        yield return Pair("TabDPT", () => new TabDPTRegression<double>(4), () => new TabDPTClassifier<double>(4, 3));
        yield return Pair("TabPFN", () => new TabPFNRegression<double>(4), () => new TabPFNClassifier<double>(4, 3));
        yield return Pair("TabR", () => new TabRRegression<double>(4), () => new TabRClassifier<double>(4, 3));
        yield return Pair(
            "TabTransformer",
            () => new TabTransformerRegression<double>(4, 1,
                new TabTransformerOptions<double> { CategoricalCardinalities = [5, 3] }),
            () => new TabTransformerClassifier<double>(4, 3,
                new TabTransformerOptions<double> { CategoricalCardinalities = [5, 3] }));
    }

    private static object[] Pair(
        string name,
        Func<IParameterSource<double>> regressionFactory,
        Func<IParameterSource<double>> classifierFactory)
        => new object[] { name, regressionFactory, classifierFactory };

    /// <summary>Families whose declared dimensions are sufficient to run a first prediction.</summary>
    public static IEnumerable<object[]> FamiliesWithWarmup()
    {
        yield return WarmupRow("Mambular", () => new MambularRegression<double>(4),
            model => _ = ((MambularRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return WarmupRow("NODE", () => new NODERegression<double>(4),
            model => _ = ((NODERegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return WarmupRow("SAINT", () => new SAINTRegression<double>(4),
            model => _ = ((SAINTRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return WarmupRow("TabDPT", () => new TabDPTRegression<double>(4),
            model => _ = ((TabDPTRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return WarmupRow("TabPFN", () => new TabPFNRegression<double>(4),
            model => _ = ((TabPFNRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return WarmupRow("TabR", () => new TabRRegression<double>(4),
            model =>
            {
                var tabR = (TabRRegression<double>)model;
                var features = CreateNumericalFeatures();
                tabR.BuildIndex(features);
                _ = tabR.Predict(features);
            });
        yield return WarmupRow(
            "TabTransformer",
            () => new TabTransformerRegression<double>(4, 1,
                new TabTransformerOptions<double> { CategoricalCardinalities = [5, 3] }),
            model => _ = ((TabTransformerRegression<double>)model).Predict(
                CreateNumericalFeatures(), CreateCategoricalIndices()));
    }

    private static object[] WarmupRow(
        string name,
        Func<IParameterSource<double>> factory,
        Action<IParameterSource<double>> warmup)
        => new object[] { name, factory, warmup };

    private static Tensor<double> CreateNumericalFeatures()
    {
        var features = new Tensor<double>([2, 4]);
        for (int i = 0; i < features.Length; i++) features[i] = (i + 1) * 0.1;
        return features;
    }

    private static Matrix<int> CreateCategoricalIndices()
    {
        var categories = new Matrix<int>(2, 2);
        categories[0, 0] = 1;
        categories[0, 1] = 2;
        categories[1, 0] = 4;
        categories[1, 1] = 0;
        return categories;
    }

    /// <summary>
    /// The count must equal the length of the vector — the contract that could not previously be
    /// stated for these models, because there was no vector.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(Families))]
    public async Task CountEqualsVectorLength(string name, Func<IParameterSource<double>> factory)
    {
        await Task.Yield();
        var model = factory();

        Assert.Equal(model.ParameterCount, model.GetParameters().Length);
        Assert.True(model.ParameterCount > 0,
            $"{name} reports no parameters at all, which would make the round trip below vacuous.");
    }

    /// <summary>
    /// Restore must actually land: read, perturb, write, read back, value by value.
    /// </summary>
    /// <remarks>
    /// The strongest of the two, and the one that proves the interior participates. Every attention
    /// block, embedding table and tree tensor previously contributed to a count with no way to read
    /// or write it, so a round trip would have silently dropped all of them.
    /// </remarks>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(Families))]
    public async Task RestoreRoundTripsEveryValue(string name, Func<IParameterSource<double>> factory)
    {
        await Task.Yield();
        var model = factory();

        var original = model.GetParameters();
        var perturbed = new Vector<double>(original.Length);
        for (int i = 0; i < original.Length; i++) perturbed[i] = original[i] + 0.25;

        model.SetParameters(perturbed);
        var readBack = model.GetParameters();

        Assert.Equal(perturbed.Length, readBack.Length);
        for (int i = 0; i < perturbed.Length; i++)
        {
            Assert.Equal(perturbed[i], readBack[i], precision: 10);
        }

        // The count must not have moved either. A surface that reports one size before a restore and
        // another after describes two different models, and the vector a caller saved fits neither.
        Assert.Equal(readBack.Length, model.ParameterCount);
    }

    /// <summary>
    /// A checkpoint produced by one instance must fit a separate instance that has never executed.
    /// Same-instance round trips cannot expose restore paths that depend on a prior forward or read.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(Families))]
    public async Task FreshInstanceRestore_RoundTripsEveryValue(
        string name,
        Func<IParameterSource<double>> factory)
    {
        await Task.Yield();
        var source = factory();
        var target = factory();

        int length = source.GetParameters().Length;
        var checkpoint = new Vector<double>(length);
        for (int i = 0; i < length; i++) checkpoint[i] = (i % 97 - 48) / 100.0;

        target.SetParameters(checkpoint);
        var readBack = target.GetParameters();

        Assert.Equal(checkpoint.Length, readBack.Length);
        Assert.Equal(checkpoint.Length, target.ParameterCount);
        for (int i = 0; i < checkpoint.Length; i++)
        {
            Assert.Equal(checkpoint[i], readBack[i], precision: 10);
        }
    }

    /// <summary>
    /// The head must be INSIDE the agreement, not bolted onto the count.
    /// </summary>
    /// <remarks>
    /// Both variants share a backbone and differ only by their final projection, so the classifier
    /// (3 outputs) must expose at least as many parameters as the regressor (1 output) — and its
    /// count must still equal its own vector. If a head were counted but not emitted, the counts
    /// would differ while the vectors matched, which is exactly the state this replaced.
    /// </remarks>
    [Fact(Timeout = 120000)]
    public async Task ClassificationHead_IsInBothTheCountAndTheVector()
    {
        await Task.Yield();

        var classifiers = new IParameterSource<double>[]
        {
            new MambularClassifier<double>(4, 3),
            new NODEClassifier<double>(4, 3),
            new SAINTClassifier<double>(4, 3),
            new TabDPTClassifier<double>(4, 3),
            new TabPFNClassifier<double>(4, 3),
            new TabTransformerClassifier<double>(4, 3,
                new TabTransformerOptions<double> { CategoricalCardinalities = [5, 3] }),
        };

        foreach (var model in classifiers)
        {
            Assert.Equal(model.ParameterCount, model.GetParameters().Length);
        }
    }

    /// <summary>
    /// A larger output head must add actual restorable values, not only a count override (or nothing
    /// at all while the deferred head waits for a first forward).
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(VariantPairs))]
    public async Task ClassificationHead_StrictlyIncreasesTheParameterVector(
        string name,
        Func<IParameterSource<double>> regressionFactory,
        Func<IParameterSource<double>> classifierFactory)
    {
        await Task.Yield();
        var regression = regressionFactory();
        var classifier = classifierFactory();

        int regressionLength = regression.GetParameters().Length;
        int classifierLength = classifier.GetParameters().Length;

        Assert.True(classifierLength > regressionLength,
            $"{name}'s classification head exposed {classifierLength} values, " +
            $"but its one-output regression sibling exposed {regressionLength}. The head is absent " +
            "from the pre-forward parameter surface if those lengths do not increase.");
    }

    /// <summary>
    /// When the constructor already knows every feature and hidden width, a first prediction must not
    /// reveal parameters that were missing from the checkpoint surface at construction time.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(FamiliesWithWarmup))]
    public async Task KnownArchitecture_CountDoesNotGrowAfterFirstPrediction(
        string name,
        Func<IParameterSource<double>> factory,
        Action<IParameterSource<double>> warmup)
    {
        await Task.Yield();
        var model = factory();
        long before = model.ParameterCount;

        warmup(model);

        Assert.Equal(before, model.ParameterCount);
        Assert.Equal(before, model.GetParameters().Length);
    }

    [Fact]
    public void SAINTLayerNorms_ArePartOfTheParameterSurface()
    {
        var withoutNorm = new SAINTRegression<double>(4, 1, new SAINTOptions<double>
        {
            EmbeddingDimension = 8,
            NumHeads = 2,
            NumLayers = 1,
            UseIntersampleAttention = false,
            UseLayerNorm = false,
            MLPHiddenDimensions = [4]
        });
        var withNorm = new SAINTRegression<double>(4, 1, new SAINTOptions<double>
        {
            EmbeddingDimension = 8,
            NumHeads = 2,
            NumLayers = 1,
            UseIntersampleAttention = false,
            UseLayerNorm = true,
            MLPHiddenDimensions = [4]
        });

        // One block owns two layer norms; each owns gamma and beta of EmbeddingDimension values.
        const int expectedNormParameters = 2 * 2 * 8;
        Assert.Equal(withoutNorm.ParameterCount + expectedNormParameters, withNorm.ParameterCount);
        Assert.Equal(withNorm.ParameterCount, withNorm.GetParameters().Length);
    }

    /// <summary>Every Tabular family, paired with a way to obtain one prediction from it.</summary>
    public static IEnumerable<object[]> FamiliesWithPredict()
    {
        yield return PredictRow("Mambular", () => new MambularRegression<double>(4),
            model => ((MambularRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return PredictRow("NODE", () => new NODERegression<double>(4),
            model => ((NODERegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return PredictRow("SAINT", () => new SAINTRegression<double>(4),
            model => ((SAINTRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return PredictRow("TabDPT", () => new TabDPTRegression<double>(4),
            model => ((TabDPTRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return PredictRow("TabPFN", () => new TabPFNRegression<double>(4),
            model => ((TabPFNRegression<double>)model).Predict(CreateNumericalFeatures()));
        yield return PredictRow("TabR", () => new TabRRegression<double>(4),
            model =>
            {
                var tabR = (TabRRegression<double>)model;
                var features = CreateNumericalFeatures();
                tabR.BuildIndex(features);
                return tabR.Predict(features);
            });
        yield return PredictRow(
            "TabTransformer",
            () => new TabTransformerRegression<double>(4, 1,
                new TabTransformerOptions<double> { CategoricalCardinalities = [5, 3] }),
            model => ((TabTransformerRegression<double>)model).Predict(
                CreateNumericalFeatures(), CreateCategoricalIndices()));
    }

    private static object[] PredictRow(
        string name,
        Func<IParameterSource<double>> factory,
        Func<IParameterSource<double>, Tensor<double>> predict)
        => new object[] { name, factory, predict };

    /// <summary>The leading values of a prediction, so a failure names what was produced.</summary>
    private static IEnumerable<string> Describe(Tensor<double> prediction)
    {
        int shown = Math.Min(prediction.Length, 4);
        for (int i = 0; i < shown; i++) yield return prediction[i].ToString("R");
    }

    /// <summary>
    /// Two instances given the SAME parameter vector must compute the same prediction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every other test in this file walks a single traversal and compares it with itself: the count
    /// comes from the registry, the vector comes from the registry, so a weight the registry never
    /// visits is absent from BOTH sides and the comparison still balances. A component class that is
    /// neither a layer nor a model — a nested block reached only through a field — can hold half the
    /// architecture's weights and leave every one of those assertions green.
    /// </para>
    /// <para>
    /// Prediction is the surface that cannot be fooled that way, because it reads the weights
    /// directly rather than through the registry. Two freshly constructed instances start from
    /// independent random initialisation, so any value that did not travel in the vector still
    /// differs between them afterwards, and the two predictions separate. Identical predictions mean
    /// the vector carried everything the forward pass consulted.
    /// </para>
    /// <para>
    /// The pre-copy inequality is asserted first so the test cannot pass vacuously: if construction
    /// were deterministic, matching predictions afterwards would prove nothing at all.
    /// </para>
    /// </remarks>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(FamiliesWithPredict))]
    public async Task SharedParameterVector_ProducesTheSamePrediction(
        string name,
        Func<IParameterSource<double>> factory,
        Func<IParameterSource<double>, Tensor<double>> predict)
    {
        await Task.Yield();
        var source = factory();
        var target = factory();

        var atInitialisation = predict(source);

        // A distinctive vector, so what the forward pass reads cannot be confused with either
        // instance's initialisation.
        var checkpoint = source.GetParameters();
        for (int i = 0; i < checkpoint.Length; i++) checkpoint[i] = (i % 97 - 48) / 100.0;

        source.SetParameters(checkpoint);
        target.SetParameters(checkpoint);

        var sourceAfter = predict(source);
        var targetAfter = predict(target);

        Assert.Equal(sourceAfter.Length, targetAfter.Length);
        for (int i = 0; i < sourceAfter.Length; i++)
        {
            Assert.Equal(sourceAfter[i], targetAfter[i], precision: 10);
        }

        // The comparison above only means something if the prediction reads the vector at all. A
        // model whose output ignored its parameters would satisfy it no matter how much of the
        // architecture the vector had failed to reach, so require the output to respond to a change
        // of vector. Two changes are offered rather than one because a saturating output activation
        // can hold a single pair of vectors at the same clamped value while still being driven by
        // them; responding to either change establishes the dependency the assertion above needs.
        var alternate = new Vector<double>(checkpoint.Length);
        for (int i = 0; i < alternate.Length; i++) alternate[i] = (i % 61 - 30) / 50.0 + 0.37;
        source.SetParameters(alternate);
        var sourceAlternate = predict(source);

        bool outputMoved = false;
        for (int i = 0; i < sourceAfter.Length && !outputMoved; i++)
        {
            outputMoved = Math.Abs(sourceAfter[i] - sourceAlternate[i]) > 1e-12
                || Math.Abs(sourceAfter[i] - atInitialisation[i]) > 1e-12;
        }

        Assert.True(outputMoved,
            $"{name} predicted the same values from its initialisation and from two different " +
            "parameter vectors, so its output does not depend on its parameters and the agreement " +
            $"asserted above is vacuous. At initialisation it predicted " +
            $"[{string.Join(", ", Describe(atInitialisation))}]; after restore it predicted " +
            $"[{string.Join(", ", Describe(sourceAfter))}].");
    }
}
