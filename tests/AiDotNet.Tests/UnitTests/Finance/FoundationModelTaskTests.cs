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
        var reconstruction = model.Predict(new Tensor<double>(series.Shape.ToArray(), new Vector<double>(marked)));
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

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Create("GPT4TS", TimeSeriesFoundationModelTask.Classification, features: 2, Classes))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(
                Series(samples, 2), new Tensor<double>(new[] { samples, Classes }, new Vector<double>(labels))))
            .BuildAsync();

        Assert.Equal(new[] { 2, Classes }, result.Predict(Series(2, 2)).Shape.ToArray());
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
}
