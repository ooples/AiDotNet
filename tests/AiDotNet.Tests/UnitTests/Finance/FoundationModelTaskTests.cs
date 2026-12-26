using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// GPT4TS and MOMENT do the task their options name, on as many features as their options state, and Time-MoE trains its
/// router with the configured load-balancing weight. All of these options used to be stored and ignored.
/// </summary>
public class FoundationModelTaskTests
{
    private const int Context = 16;
    private const int Classes = 3;

    private static NeuralNetworkArchitecture<double> Arch() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context);

    private static TimeSeriesFoundationModelBase<double> Create(
        string name, TimeSeriesFoundationModelTask task, int features = 1, int? classes = null)
        => name == "GPT4TS"
            ? new GPT4TS<double>(Arch(), new GPT4TSOptions<double>
            {
                ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1,
                NumHeads = 2, DropoutRate = 0, Seed = 3, Task = task, NumFeatures = features, NumClasses = classes,
            })
            : new MOMENT<double>(Arch(), new MOMENTOptions<double>
            {
                ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1,
                NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3, Task = task, NumFeatures = features,
                NumClasses = classes,
            });

    private static Tensor<double> Series(int batch, int features)
    {
        var values = Enumerable.Range(0, batch * Context * features)
            .Select(i => 5 + Math.Sin(0.4 * i) + 0.3 * Math.Cos(1.7 * i)).ToArray();
        return new Tensor<double>(new[] { batch, Context, features }, new Vector<double>(values));
    }

    public static IEnumerable<object[]> ModelsAndFeatures() =>
        from name in new[] { "GPT4TS", "MOMENT" }
        from features in new[] { 1, 3 }
        select new object[] { name, features };

    [Theory]
    [MemberData(nameof(ModelsAndFeatures))]
    public void Classification_PredictsOneScorePerClass_AndTrains(string name, int features)
    {
        var model = Create(name, TimeSeriesFoundationModelTask.Classification, features, Classes);
        var input = Series(2, features);
        var before = model.Predict(input);
        Assert.Equal(new[] { 2, Classes }, before.Shape.ToArray());
        Assert.Equal(before.ToArray(), model.Classify(input, Classes).ToArray());
        Assert.Throws<ArgumentException>(() => model.Classify(input, Classes + 1));

        var labels = new Tensor<double>(new[] { 2, Classes }, new Vector<double>(new double[] { 1, 0, 0, 0, 0, 1 }));
        double Loss(Tensor<double> logits) => Enumerable.Range(0, 2).Sum(row =>
        {
            var scores = Enumerable.Range(0, Classes).Select(c => logits[row, c]).ToArray();
            double total = scores.Sum(Math.Exp);
            return -Enumerable.Range(0, Classes).Sum(c => labels[row, c] * (scores[c] - Math.Log(total)));
        });

        for (int step = 0; step < 30; step++) model.Train(input, labels);
        Assert.True(Loss(model.Predict(input)) < Loss(before), $"{name}: training did not lower the cross-entropy");
    }

    [Theory]
    [MemberData(nameof(ModelsAndFeatures))]
    public void Forecasting_GivesOneForecastPerFeature(string name, int features)
    {
        var model = Create(name, TimeSeriesFoundationModelTask.Forecasting, features);
        var forecast = model.Predict(Series(2, features));
        Assert.Equal(2 * 2 * features, forecast.Length);
        if (features == 1) return;

        Assert.Equal(new[] { 2, 2, features }, forecast.Shape.ToArray());
        // Features are forecast independently: each equals the same series alone in a batch of its own.
        var changed = Series(2, features);
        for (int t = 0; t < Context; t++) changed[0, t, 1] = 40 - changed[0, t, 1];
        var other = model.Predict(changed);
        Assert.Equal(forecast[0, 0, 0], other[0, 0, 0], 10);
        Assert.Equal(forecast[1, 1, 1], other[1, 1, 1], 10);
        Assert.NotEqual(forecast[0, 0, 1], other[0, 0, 1], 6);
    }

    [Theory]
    [MemberData(nameof(ModelsAndFeatures))]
    public void Imputation_KeepsObservedValues_AndIgnoresTheMissingOnes(string name, int features)
    {
        var model = Create(name, TimeSeriesFoundationModelTask.Imputation, features);
        var series = Series(1, features);
        var mask = new Tensor<double>(series.Shape.ToArray(), new Vector<double>(
            Enumerable.Range(0, series.Length).Select(i => i % 5 == 0 ? 0.0 : 1.0).ToArray()));
        var filled = model.Impute(series, mask).ToArray();

        // What stands at a missing position must not matter, NaN included.
        var garbled = series.ToArray();
        var marked = series.ToArray();
        for (int i = 0; i < garbled.Length; i += 5)
        {
            garbled[i] = 1e6;
            marked[i] = double.NaN;
        }

        Assert.Equal(filled, model.Impute(new Tensor<double>(series.Shape.ToArray(), new Vector<double>(garbled)), mask).ToArray());
        var missing = new Tensor<double>(series.Shape.ToArray(), new Vector<double>(marked));
        var reconstruction = model.Predict(missing);
        var activations = model.GetNamedLayerActivations(missing);
        Assert.NotEmpty(activations);
        Assert.All(activations.Values, layer => Assert.All(layer.ToArray(), value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value))));
        Assert.Equal(series.Shape.ToArray(), reconstruction.Shape.ToArray());
        for (int i = 0; i < filled.Length; i++)
            Assert.Equal(i % 5 == 0 ? reconstruction.ToArray()[i] : series.ToArray()[i], filled[i], 10);
    }

    [Theory]
    [MemberData(nameof(ModelsAndFeatures))]
    public void AnomalyDetection_ScoresEachStepByItsReconstructionError(string name, int features)
    {
        var model = Create(name, TimeSeriesFoundationModelTask.AnomalyDetection, features);
        var series = Series(2, features);
        var scores = model.DetectAnomalies(series);
        Assert.Equal(new[] { 2, Context, 1 }, scores.Shape.ToArray());

        var reconstruction = model.Predict(series);
        double expected = Enumerable.Range(0, features)
            .Average(f => Math.Pow(series[1, 4, f] - reconstruction[1, 4, f], 2));
        Assert.Equal(expected, scores[1, 4, 0], 10);
    }

    [Theory]
    [InlineData("GPT4TS", TimeSeriesFoundationModelTask.Classification)]
    [InlineData("GPT4TS", TimeSeriesFoundationModelTask.Imputation)]
    [InlineData("MOMENT", TimeSeriesFoundationModelTask.Classification)]
    [InlineData("MOMENT", TimeSeriesFoundationModelTask.Imputation)]
    [InlineData("MOMENT", TimeSeriesFoundationModelTask.Embedding)]
    public void CloneAndReload_GiveTheSameTaskOutput(string name, TimeSeriesFoundationModelTask task)
    {
        int? classes = task == TimeSeriesFoundationModelTask.Classification ? Classes : null;
        var model = Create(name, task, features: 3, classes);
        var input = Series(2, 3);
        var expected = model.Predict(input).ToArray();

        Assert.Equal(expected, model.DeepCopy().Predict(input).ToArray());
        var restored = Create(name, task, features: 3, classes);
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void MomentImputation_LearnsFromHiddenPatches(int features)
    {
        double[] Train(double maskRatio, out double before, out double after)
        {
            var model = new MOMENT<double>(Arch(), new MOMENTOptions<double>
            {
                ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1,
                NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3, NumFeatures = features,
                Task = TimeSeriesFoundationModelTask.Imputation, MaskRatio = maskRatio,
            });
            var series = Series(2, features);
            var mask = new Tensor<double>(series.Shape.ToArray(), new Vector<double>(
                Enumerable.Range(0, series.Length).Select(i => i / features % Context / 4 == 1 ? 0.0 : 1.0).ToArray()));
            double Error() => model.Impute(series, mask).ToArray()
                .Zip(series.ToArray(), (filled, truth) => (filled - truth) * (filled - truth)).Sum();
            before = Error();
            for (int step = 0; step < 60; step++) model.Train(series, series);
            after = Error();
            return model.Predict(series).ToArray();
        }

        var hidden = Train(0.5, out double untrained, out double trained);
        Assert.True(trained < untrained, $"The imputation error rose from {untrained} to {trained}.");
        Assert.NotEqual(hidden, Train(0, out _, out _));
        Assert.Equal(hidden, Train(0.5, out _, out _));
    }

    [Theory]
    [MemberData(nameof(ModelsAndFeatures))]
    public void Reconstruction_RejectsPartialWindowsAcrossBatchRows(string name, int features)
    {
        var input = Series(1, features).Reshape(new[] { 2, Context / 2, features });
        var model = Create(name, TimeSeriesFoundationModelTask.Imputation, features);
        Assert.Throws<ArgumentException>(() => model.Impute(input, input));
        var detector = Create(name, TimeSeriesFoundationModelTask.AnomalyDetection, features);
        Assert.Throws<ArgumentException>(() => detector.DetectAnomalies(input));
        Assert.Equal(Context, detector.DetectAnomalies(Series(1, features).Reshape(new[] { Context * features })).Length);
    }

    [Fact]
    public void TimesFM_UsesItsOriginalWindowAcrossMultipleOutputPatches()
    {
        var options = new TimesFMOptions<double>
        {
            ContextLength = Context, MaxContextLength = 4, ForecastHorizon = 8, PatchLength = 4, OutputPatchLength = 4,
            HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3
        };
        var model = new TimesFM<double>(Arch(), options);
        var input = Series(1, 1);
        var before = model.Predict(input).ToArray();
        Assert.Equal(8, before.Length);
        options.MaxContextLength = Context;
        Assert.Equal(4, model.MaxContextLength);
        Assert.Equal(1, model.NumPatches);
        Assert.Equal(before, model.Predict(input).ToArray());
    }

    [Fact]
    public void TimesFM_ReadsOnlyTheLastMaxContextLengthSteps()
    {
        TimesFM<double> Build(int context, int limit) => new(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: context),
            new TimesFMOptions<double>
            {
                ContextLength = context, MaxContextLength = limit, ForecastHorizon = 6, PatchLength = 4, OutputPatchLength = 4,
                HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3,
            });

        var values = Enumerable.Range(0, Context).Select(i => 5 + Math.Sin(0.4 * i)).ToArray();
        var older = values.Select((value, i) => i < Context / 2 ? 100 - 3 * value : value).ToArray();
        Tensor<double> Row(double[] row) => new(new[] { 1, row.Length, 1 }, new Vector<double>(row));

        var limited = Build(Context, Context / 2);
        Assert.Equal(2, limited.NumPatches);
        Assert.Equal(limited.Predict(Row(values)).ToArray(), limited.Predict(Row(older)).ToArray());
        Assert.Equal(Build(Context / 2, 16384).Predict(Row(values.Skip(Context / 2).ToArray())).ToArray(),
            limited.Predict(Row(values)).ToArray());
        limited.Train(Row(values), new Tensor<double>(new[] { 1, 6 }, new Vector<double>(new double[6])));

        var full = Build(Context, 16384);
        Assert.NotEqual(full.Predict(Row(values)).ToArray(), full.Predict(Row(older)).ToArray());
        Assert.Throws<ArgumentException>(() => Build(Context, 6));
    }

    [Fact]
    public void TinyTimeMixers_AdaptivePatchingMixesAtThreePatchSizes()
    {
        TinyTimeMixers<double> Build(bool? adaptive, int hidden = 32) => new(Arch(), new TinyTimeMixersOptions<double>
        {
            ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = hidden, NumMixerLayers = 1,
            DropoutRate = 0, Seed = 3, UseAdaptivePatching = adaptive,
        });

        Assert.Single(Build(null).Layers.OfType<MLPMixerBlockLayer<double>>());
        var model = Build(true);
        Assert.Equal(3, model.Layers.OfType<MLPMixerBlockLayer<double>>().Count());
        Assert.Throws<ArgumentException>(() => Build(true, hidden: 30));

        var input = new Tensor<double>(new[] { 1, Context, 1 }, new Vector<double>(
            Enumerable.Range(0, Context).Select(i => 5 + Math.Sin(0.4 * i)).ToArray()));
        var target = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 5.5, 4.5 }));
        double Error() => model.Predict(input).ToArray().Zip(target.ToArray(), (p, t) => (p - t) * (p - t)).Sum();
        double before = Error();
        Assert.Equal(model.GetParameters().Length, Assert.IsType<int>(model.GetModelMetadata().AdditionalInfo["ParameterCount"]));
        for (int step = 0; step < 30; step++) model.Train(input, target);
        Assert.True(Error() < before, "Training with adaptive patching did not lower the error.");
        Assert.Equal(model.Predict(input).ToArray(), model.DeepCopy().Predict(input).ToArray());
    }

    [Fact]
    public void TimeGPT_FineTunesAtItsOwnLearningRate()
    {
        var input = new Tensor<double>(new[] { 1, Context, 1 }, new Vector<double>(
            Enumerable.Range(0, Context).Select(i => 5 + Math.Sin(0.4 * i)).ToArray()));

        double Change(int steps, double rate)
        {
            var model = new TimeGPT<double>(Arch(), new TimeGPTOptions<double>
            {
                ContextLength = Context, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                DropoutRate = 0, Seed = 3, FineTuningSteps = steps, FineTuningLearningRate = rate,
            });
            var before = model.Predict(input);
            var goal = new Tensor<double>(before.Shape.ToArray());
            model.FineTune(new List<Tensor<double>> { input }, new List<Tensor<double>> { goal });
            double change = model.Predict(input).ToArray().Zip(before.ToArray(), (a, b) => Math.Abs(a - b)).Sum();
            // Ordinary training still works afterwards, with the model's own optimizer.
            model.Train(input, goal);
            return change;
        }

        Assert.Equal(0, Change(0, 1e-3));
        double slow = Change(3, 1e-6), fast = Change(3, 1e-3);
        Assert.True(slow > 0 && slow < fast, $"Fine-tuning moved the forecast by {slow} at 1e-6 and {fast} at 1e-3.");
    }

    [Fact]
    public void TimeGPT_RefusesToReplaceACommittedOptimizer()
    {
        using var model = new TimeGPT<double>(Arch(), new TimeGPTOptions<double>
        {
            ContextLength = Context, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            DropoutRate = 0, Seed = 3, FineTuningSteps = 1, FineTuningLearningRate = 1e-4
        });
        var input = Series(1, 1);
        var output = model.Predict(input);
        var previous = model.ActiveStepOptimizer;

        // Exercise the guard independently of whether this host can compile a fused step.
        var session = model.FusedSession;
        var committed = session.GetType().GetProperty(nameof(session.IsCommitted))
            ?? throw new MissingMemberException(nameof(session.IsCommitted));
        committed.SetValue(session, true);
        try
        {
            var error = Assert.Throws<InvalidOperationException>(() => model.FineTune(
                new List<Tensor<double>> { input }, new List<Tensor<double>> { output }));
            Assert.Contains("optimizer moments", error.Message);
            Assert.True(session.IsCommitted);
            Assert.Same(previous, model.ActiveStepOptimizer);
        }
        finally
        {
            committed.SetValue(session, false);
        }
    }

    [Fact]
    public void FinanceFixture_ConfiguresNestedChronosSettings()
    {
        using var model = Assert.IsType<Chronos<double>>(
            AiDotNet.Tests.IntegrationTests.Finance.FinanceModelTestFactory.CreateNativeModel<double>(typeof(Chronos<double>)));
        Assert.Equal(8, model.SequenceLength);
        Assert.Equal(4, model.PredictionHorizon);
        Assert.Equal(32, model.NumTokens);
    }

    [Fact]
    public void Moment_CustomForecastLayersRetainAuxiliaryHeads()
    {
        var layers = LayerHelper<double>.CreateDefaultMOMENTLayers(
            Arch(), Context, 2, 4, 8, 1, 2, 16, 0).ToList();
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, layers: layers);
        using var model = new MOMENT<double>(architecture, new MOMENTOptions<double>
        {
            ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1,
            NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3, NumClasses = Classes
        });
        var input = Series(2, 1);
        var mask = new Tensor<double>(input.Shape.ToArray());
        mask.Fill(1.0);
        mask[1, 4, 0] = 0;
        var filled = model.Impute(input, mask);
        Assert.Equal(input[0, 4, 0], filled[0, 4, 0]);
        double imputed = filled[1, 4, 0];
        Assert.True(!double.IsNaN(imputed) && !double.IsInfinity(imputed));
        Assert.Equal(new[] { 2, Context, 1 }, model.DetectAnomalies(input).Shape.ToArray());
        Assert.Equal(new[] { 2, Classes }, model.Classify(input, Classes).Shape.ToArray());
    }

    [Fact]
    public void Moment_KeepsTheHeadsOfItsOtherTasks()
    {
        var model = Create("MOMENT", TimeSeriesFoundationModelTask.Forecasting, features: 3, Classes);
        var input = Series(2, 3);
        var logits = model.Classify(input, Classes);
        Assert.Equal(new[] { 2, Classes }, logits.Shape.ToArray());
        Assert.Throws<ArgumentException>(() => model.Classify(input, Classes + 1));
        Assert.Equal(new[] { 2, 8 }, model.Embed(input).Shape.ToArray());

        var copy = Assert.IsType<MOMENT<double>>(model.DeepCopy());
        Assert.Equal(logits.ToArray(), copy.Classify(input, Classes).ToArray());
        Assert.Equal(model.DetectAnomalies(input).ToArray(), copy.DetectAnomalies(input).ToArray());
    }

    [Theory]
    [InlineData(nameof(GPT4TSOptions<double>.PatchLength))]
    [InlineData(nameof(GPT4TSOptions<double>.NumHeads))]
    [InlineData(nameof(GPT4TSOptions<double>.ContextLength))]
    [InlineData(nameof(GPT4TSOptions<double>.HiddenDimension))]
    [InlineData(nameof(GPT4TSOptions<double>.NumFeatures))]
    public void TaskOptions_RejectZeroSizesBeforeComputingShapes(string name)
    {
        TimeSeriesFoundationModelOptions[] options = { new MOMENTOptions<double>(), new GPT4TSOptions<double>() };
        foreach (var settings in options)
        {
            var property = settings.GetType().GetProperty(name) ?? throw new MissingMemberException(name);
            property.SetValue(settings, 0);
            Assert.ThrowsAny<ArgumentException>(() => settings.Validate());
        }
    }

    [Fact]
    public void TaskOptions_RejectUnknownTasksAndInvalidProbabilities()
    {
        var unknown = (TimeSeriesFoundationModelTask)99;
        Assert.ThrowsAny<ArgumentException>(() => new GPT4TSOptions<double> { Task = unknown }.Validate());
        Assert.ThrowsAny<ArgumentException>(() => new MOMENTOptions<double> { Task = unknown }.Validate());
        Assert.ThrowsAny<ArgumentException>(() => new MOMENTOptions<double> { MaskRatio = double.NaN }.Validate());
        Assert.ThrowsAny<ArgumentException>(() => new MOMENTOptions<double> { DropoutRate = double.NaN }.Validate());
    }

    [Fact]
    public void ModelsRefuseTasksTheyHaveNoHeadFor()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Create("GPT4TS", TimeSeriesFoundationModelTask.Classification));
        Assert.Throws<ArgumentOutOfRangeException>(() => Create("GPT4TS", TimeSeriesFoundationModelTask.Embedding));
        Assert.Throws<ArgumentException>(() => Create("MOMENT", TimeSeriesFoundationModelTask.Classification));

        var forecaster = Create("GPT4TS", TimeSeriesFoundationModelTask.Forecasting);
        Assert.Throws<NotSupportedException>(() => forecaster.Classify(Series(1, 1), Classes));
        foreach (var name in new[] { "GPT4TS", "MOMENT" })
        {
            var classifier = Create(name, TimeSeriesFoundationModelTask.Classification, classes: Classes);
            Assert.Equal(TimeSeriesFoundationModelTask.Classification, classifier.CurrentTask);
            Assert.Throws<NotSupportedException>(() => classifier.Forecast(Series(1, 1)));
        }
    }

    [Fact]
    public async Task Classification_TrainsThroughTheBuilder()
    {
        const int samples = 12;
        var labels = new double[samples * Classes];
        for (int row = 0; row < samples; row++) labels[row * Classes + row % Classes] = 1;

        var model = Create("GPT4TS", TimeSeriesFoundationModelTask.Classification, features: 2, Classes);
        var probe = Series(2, 2);
        var before = model.Predict(probe).ToArray();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(
                Series(samples, 2), new Tensor<double>(new[] { samples, Classes }, new Vector<double>(labels))))
            .BuildAsync();

        var after = result.Predict(probe);
        Assert.Equal(new[] { 2, Classes }, after.Shape.ToArray());
        Assert.NotEqual(before, after.ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GPT4TS_FreezeBackbone_KeepsAttentionAndFeedForwardUnchanged(bool freeze)
    {
        Assert.False(new GPT4TSOptions<double>().FreezeBackbone);
        using var model = new GPT4TS<double>(Arch(), new GPT4TSOptions<double>
        {
            ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 2,
            NumHeads = 2, DropoutRate = 0, Seed = 3, FreezeBackbone = freeze,
        });
        var input = Series(2, 1);
        model.Predict(input);

        static List<Tensor<double>> ParametersOf(ILayer<double> layer)
        {
            var tensors = new List<Tensor<double>>();
            TapeTrainingStep<double>.CollectLayerParameters(
                layer, tensors, new HashSet<Tensor<double>>(TensorReferenceComparer<Tensor<double>>.Instance), materializedOnly: true);
            return tensors;
        }

        var blocks = model.LayersReadOnly.OfType<TransformerEncoderLayer<double>>().ToList();
        Assert.Equal(2, blocks.Count);
        var norms = blocks.SelectMany(block => block.GetLayerNormalizationTrainableParameters()).ToList();
        var backbone = blocks.SelectMany(ParametersOf).Where(p => !norms.Any(n => ReferenceEquals(n, p))).ToList();
        var others = model.LayersReadOnly.Where(layer => layer is DenseLayer<double>).SelectMany(ParametersOf).ToList();
        Assert.NotEmpty(norms);
        Assert.NotEmpty(backbone);
        Assert.NotEmpty(others);

        List<double[]> Values(List<Tensor<double>> tensors) => tensors.Select(t => t.ToArray()).ToList();
        int Changed(List<Tensor<double>> tensors, List<double[]> old) =>
            tensors.Where((t, i) => !t.ToArray().SequenceEqual(old[i])).Count();
        var (normsBefore, backboneBefore, othersBefore) = (Values(norms), Values(backbone), Values(others));

        var target = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 1, 9, 3, 7 }));
        for (int step = 0; step < 3; step++) model.Train(input, target);

        Assert.Equal(freeze, Changed(backbone, backboneBefore) == 0);
        Assert.True(Changed(norms, normsBefore) > 0, "the layer norms did not train");
        Assert.True(Changed(others, othersBefore) > 0, "the patch embedding and the head did not train");
    }

    [Fact]
    public void TimeMoE_RouterAuxLossWeight_TrainsTheRouter()
    {
        double[] Trained(double weight)
        {
            using var model = new TimeMoE<double>(Arch(), new TimeMoEOptions<double>
            {
                ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 2,
                NumHeads = 2, IntermediateSize = 8, NumExperts = 3, NumActiveExperts = 1, DropoutRate = 0, Seed = 5,
                RouterAuxLossWeight = weight,
            });
            var input = Series(2, 1);
            model.Predict(input);
            model.Train(input, new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 1, 2, 3, 4 })));
            return model.GetParameters().ToArray();
        }

        Assert.Equal(0.02, new TimeMoEOptions<double>().RouterAuxLossWeight);
        Assert.Equal(Trained(0.02), Trained(0.02));
        Assert.NotEqual(Trained(0), Trained(5));
        Assert.Throws<ArgumentOutOfRangeException>(() => Trained(-1));
    }

    // Count only checkpoint segments with actual routing. A plain forward for both configurations
    // would give equal losses without exercising the segmented reduction or its backward replay.
    private sealed class TimeMoEProbe : TimeMoE<double>
    {
        // Negative control: normalize the routing totals within each segment as the former implementation did.
        public bool BalancePerSegment { get; set; }
        public int RouterSegments { get; private set; }
        public int RouterReplays { get; private set; }

        public TimeMoEProbe(NeuralNetworkArchitecture<double> architecture, TimeMoEOptions<double> options)
            : base(architecture, options) { }

        protected override bool FusedTrainingDisabledByConfiguration => true;

        internal override Tensor<double>? ConsumeCheckpointAuxiliary(out double count)
        {
            var totals = base.ConsumeCheckpointAuxiliary(out count);
            if (totals is not null)
            {
                if (AiDotNet.Training.Memory.GradientCheckpointingContext.IsSegmentForward) RouterSegments++;
                if (AiDotNet.Training.Memory.GradientCheckpointingContext.IsRecomputing) RouterReplays++;
                if (BalancePerSegment) return base.FinalizeCheckpointAuxiliary(totals, count);
            }
            return totals;
        }

        internal override Tensor<double> FinalizeCheckpointAuxiliary(Tensor<double> total, double count)
            => BalancePerSegment ? total : base.FinalizeCheckpointAuxiliary(total, count);
    }

    [Fact]
    public void TimeMoE_RouterBalanceAndUpdatesAreIndependentOfCheckpointBoundaries()
    {
        (double Loss, double[] Parameters) Step(int segment, bool balancePerSegment = false)
        {
            var architecture = Arch();
            architecture.RandomSeed = 5;
            // Blocks as separate layers, which checkpointing can cut between; the published network is one layer.
            architecture.Layers.AddRange(LayerHelper<double>.CreateDefaultTimeMoELayers(
                architecture, Context, 2, 4, 8, 3, 2, 8, 3, 1, 0.0));
            using var model = new TimeMoEProbe(architecture, new TimeMoEOptions<double>
            {
                ContextLength = Context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 3,
                NumHeads = 2, IntermediateSize = 8, NumExperts = 3, NumActiveExperts = 1, DropoutRate = 0, Seed = 5,
                RouterAuxLossWeight = 0.7,
            });
            var input = Series(2, 1);
            model.Predict(input);
            model.BalancePerSegment = balancePerSegment;
            if (segment == 0) model.DisableGradientCheckpointing();
            else model.EnableGradientCheckpointing(segment);
            model.Train(input, new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 1, 2, 3, 4 })));
            // The three routing layers are at indices 2, 3 and 4 in a seven-layer stack.
            int expectedSegments = segment == 0 ? 0 : segment == 1 ? 3 : 2;
            Assert.Equal(expectedSegments, model.RouterSegments);
            Assert.Equal(expectedSegments, model.RouterReplays);
            return (model.GetLastLoss(), model.GetParameters().ToArray());
        }

        var expected = Step(0);
        var perSegment = Step(1, balancePerSegment: true);
        Assert.NotEqual(expected.Loss, perSegment.Loss, 9);
        Assert.NotEqual(expected.Parameters, perSegment.Parameters);

        foreach (int segment in new[] { 1, 2 })
        {
            var actual = Step(segment);
            Assert.Equal(expected.Loss, actual.Loss, 9);
            Assert.Equal(expected.Parameters.Length, actual.Parameters.Length);
            for (int i = 0; i < actual.Parameters.Length; i++)
                Assert.Equal(expected.Parameters[i], actual.Parameters[i], 9);
        }
    }
}
