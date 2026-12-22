using System;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TOTO against the official Toto 1.0 code (github.com/DataDog/toto, arXiv 2505.14766). The reference numbers come from its
/// TotoBackbone, CombinedLoss and mean decoding in torch float64: 2 samples of 2 series, 16 steps, patches of 4, width 8, 2
/// heads, feed-forward 12, one time layer and one series layer, 3 mixture components. Tensor number n of the network, in
/// forward order, holds 0.3 sin(1.7 i + n) at its flat torch index i, and the norm scales are 1 more.
/// </summary>
public class TotoPaperTests
{
    private const int Steps = 16;
    private const int Patch = 4;

    /// <summary>One series, a context of 4 patches, and enough horizon to pass it several times.</summary>
    private static TOTO<double> LongModel(int horizon, int stride) => new(Arch(Steps, horizon), new TOTOOptions<double>
    {
        ContextLength = Steps, ForecastHorizon = horizon, ContextStride = stride, PatchLength = Patch, HiddenDimension = 8,
        NumLayers = 2, NumHeads = 2, IntermediateSize = 12, NumMixtureComponents = 3, NumSamples = 5, DropoutRate = 0.0, Seed = 5,
    });

    private static Tensor<double> History(int steps) => new(
        Enumerable.Range(0, steps).Select(t => Value(0, 0, t)).ToArray(), new[] { 1, steps });

    private static TOTOOptions<double> SmallOptions(int horizon) => new()
    {
        ContextLength = Steps, ForecastHorizon = horizon, PatchLength = Patch, HiddenDimension = 8, NumLayers = 2, NumHeads = 2,
        IntermediateSize = 12, NumFeatures = 2, SpacewiseLayerCadence = 2, NumMixtureComponents = 3, NumSamples = 32,
        DropoutRate = 0.0, Seed = 5,
    };

    private static NeuralNetworkArchitecture<double> Arch(int input, int output) => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: input, outputSize: output);

    private static double Value(int sample, int series, int t) =>
        (sample + 1) * 3 + (1 + series) * Math.Sin(0.6 * t + sample + 0.5 * series) + 0.05 * t * (1 + sample);

    /// <summary>[2, count, 2] values of the reference series from the given step.</summary>
    private static Tensor<double> Window(int start, int count)
    {
        var window = new Tensor<double>(new[] { 2, count, 2 });
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < count; t++)
                for (int v = 0; v < 2; v++)
                    window[b, t, v] = Value(b, v, start + t);
        return window;
    }

    private static double Weight(int index, int tensor) => 0.3 * Math.Sin(1.7 * index + tensor);

    private static void Fill(LayerBase<double> layer, int inputs, ref int tensor)
    {
        if (layer is RMSNormalizationLayer<double>)
        {
            int norm = ++tensor;
            layer.SetParameters(new Vector<double>(Enumerable.Range(0, inputs).Select(i => 1 + Weight(i, norm)).ToArray()));
            return;
        }

        // Dense weights are [inputs, outputs]; torch stores [outputs, inputs].
        int count = checked((int)layer.ParameterCount), outputs = count / (inputs + 1);
        Assert.Equal(count, (inputs + 1) * outputs);
        int weight = ++tensor, bias = ++tensor;
        var values = new double[count];
        for (int i = 0; i < inputs; i++)
            for (int o = 0; o < outputs; o++)
                values[i * outputs + o] = Weight(o * inputs + i, weight);
        for (int o = 0; o < outputs; o++) values[inputs * outputs + o] = Weight(o, bias);
        layer.SetParameters(new Vector<double>(values));
    }

    private static TOTO<double> ReferenceModel(int horizon)
    {
        var model = new TOTO<double>(Arch(Steps * 2, horizon * 2), SmallOptions(horizon));
        model.Predict(Window(0, Steps));
        int tensor = 0;
        Fill(Assert.IsAssignableFrom<LayerBase<double>>(model.Layers[0]), Patch, ref tensor);
        for (int l = 1; l <= 2; l++)
        {
            var weighted = Assert.IsType<TotoTransformerLayer<double>>(model.Layers[l]).WeightedLayers;
            for (int i = 0; i < weighted.Count; i++) Fill(weighted[i], i == 5 ? 12 : 8, ref tensor);
        }

        var head = Assert.IsType<TotoMixtureLayer<double>>(model.Layers[3]).WeightedLayers;
        Fill(head[0], 8, ref tensor);
        // The reference has four projections of 3 outputs; here they are the columns of one.
        var values = new double[9 * 12];
        for (int group = 0; group < 4; group++)
        {
            int weight = ++tensor, bias = ++tensor;
            for (int k = 0; k < 3; k++)
            {
                for (int i = 0; i < 8; i++) values[i * 12 + group * 3 + k] = Weight(k * 8 + i, weight);
                values[96 + group * 3 + k] = Weight(k, bias);
            }
        }

        head[1].SetParameters(new Vector<double>(values));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"index {i}: expected {expected[i]}, got {actual[i]}");
    }

    [Fact]
    public void PatchStatistics_MatchTheOfficialCausalScaler()
    {
        var values = Enumerable.Range(0, 4 * Steps).Select(i => Value(i / Steps / 2, i / Steps % 2, i % Steps)).ToArray();
        var (location, scale) = TOTO<double>.PatchStatistics(values, 4, Steps, Steps, Patch, 0, Steps);
        AssertClose(new[]
        {
            3.6926322975601, 3.4216270203929, 3.2946844110055, 3.5809463459137, 4.6290014606474, 3.4695671635477,
            3.4277022625584, 3.7790529223725, 6.8961322854562, 6.3618799856421, 6.664324431777, 6.8986434528412,
            7.2151692696718, 6.0971355093923, 6.7986142483436, 6.867734686238,
        }, location, 1e-11);
        AssertClose(new[]
        {
            0.6019317635752, 0.6756513040048, 0.689276361021, 0.8039698025568, 0.576497051203, 1.4842182368376,
            1.4133773076804, 1.4323933536025, 0.3764740725852, 0.6829785181641, 0.8303729458041, 0.8732771546552,
            0.9698802507073, 1.4065969301623, 1.6267366915753, 1.5098988662449,
        }, scale, 1e-11);
    }

    [Fact]
    public void TrainingLoss_MatchesTheOfficialCombinedLossWithTheSameWeights()
    {
        // The loss of a step is measured before its update. The official module scores every patch after the first.
        var model = ReferenceModel(Patch);
        model.Train(Window(0, Steps), Window(Steps, Patch));
        // The shared density adds 1.2e-7 to the scale and the degrees of freedom, where the reference clamps them; the same
        // change in the reference moves its loss by 6.7e-8.
        Assert.InRange(model.GetLastLoss(), 2.9269119506498 - 2e-7, 2.9269119506498 + 2e-7);
    }

    [Theory]
    [InlineData(0, new[]
    {
        3.225172714184, 3.3673933189328, 3.5367545066739, 3.5021045046838, 3.2111315111106, 3.3539034643502,
        3.1820766922148, 3.391488141044, 3.6610985374454, 3.6751796078837, 3.1341967672484, 3.3789093690339,
        6.5334175950577, 6.6596707474091, 6.8303042483951, 6.835670492836, 6.4896062790597, 6.6517624091707,
        6.2510129444077, 6.4522974639791, 6.7334718175073, 6.7731643656363, 6.1723614290305, 6.4445093799126,
    })]
    [InlineData(2, new[]
    {
        3.2779453051241, 3.3957138999986, 3.5403295654557, 3.5643083565331, 3.2595533917863, 3.3834034574335,
        3.1034978446562, 3.2785606080504, 3.5254598847582, 3.6194072535768, 3.0547766922071, 3.2720284137484,
        6.5341189289861, 6.6284439252305, 6.7795218024751, 6.8546984858136, 6.4894702284655, 6.6264776260299,
        6.1196568045196, 6.2825075176631, 6.5421537799366, 6.6580928359267, 6.0467335235342, 6.2840807453779,
    })]
    public void MeanForecast_MatchesTheOfficialDecodingWithTheSameWeights(int missing, double[] expected)
    {
        // Two patches decoded for 6 steps; a history of 14 steps is padded on the left to whole patches.
        var forecast = ReferenceModel(6).ForwardForTraining(Window(missing, Steps - missing));
        Assert.Equal(new[] { 2, 6, 2 }, forecast.Shape.ToArray());
        var bySeries = new double[24];
        for (int i = 0; i < 24; i++) bySeries[i] = forecast[i / 12, i % 6, i / 6 % 2];
        AssertClose(expected, bySeries, 1e-9);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void ContinuingAPath_EqualsTheWholeSequence(int series)
    {
        var layer = new TotoTransformerLayer<double>(8, 2, 12, series, acrossSeries: false, 0.0);
        const int history = 5, sampled = 3, paths = 2;
        int rows = paths * series;
        double At(int row, int patch, int d) => Math.Sin(patch < history
            ? row % series * 100 + patch * 8 + d
            : 1000 + row * 100 + patch * 8 + d);
        Tensor<double> Slice(int count, int from, int length)
        {
            var slice = new Tensor<double>(new[] { count, length, 8 });
            for (int r = 0; r < count; r++)
                for (int p = 0; p < length; p++)
                    for (int d = 0; d < 8; d++) slice[r, p, d] = At(r, from + p, d);
            return slice;
        }

        var whole = layer.Forward(Slice(rows, 0, history + sampled));
        var memory = new TotoAttentionMemory<double>();
        layer.Continue(Slice(series, 0, history), memory);
        for (int p = history; p < history + sampled; p++)
        {
            var next = layer.Continue(Slice(rows, p, 1), memory);
            for (int r = 0; r < rows; r++)
                for (int d = 0; d < 8; d++) Assert.Equal(whole[r, p, d], next[r, 0, d], 10);
        }
    }

    [Theory]
    // The first patch each of six steps reads, once the context of 4 patches is passed. 0 never drops, as the official code.
    [InlineData(0, 16, new[] { 0, 0, 0, 0, 0, 0 })]
    [InlineData(4, 16, new[] { 0, 1, 2, 3, 4, 5 })]
    [InlineData(8, 16, new[] { 0, 2, 2, 4, 4, 6 })]
    [InlineData(12, 16, new[] { 0, 3, 3, 3, 6, 6 })]
    [InlineData(8, 14, new[] { 0, 2, 2, 4, 4, 6 })]
    public void Sampling_EqualsReadingEveryShortenedWindowFromScratch(int stride, int given, int[] starts)
    {
        const int horizon = 6 * Patch, samples = 5, width = 12;
        var model = LongModel(horizon, stride);
        var history = History(given);
        var actual = model.Forecast(history, new[] { 0.25, 0.5, 0.75 }).ToArray();

        // The same draws, with a plain forward pass of the whole window for every path and patch.
        model.SetTrainingMode(false);
        var random = RandomHelper.CreateSeededRandom(5 + 7);
        int padded = (given + Patch - 1) / Patch * Patch, padding = padded - given;
        var paths = Enumerable.Range(0, samples).Select(_ => new double[padding].Concat(history.ToArray()).ToList()).ToArray();
        for (int p = 0; p < starts.Length; p++)
        {
            int first = starts[p] * Patch, length = padded + p * Patch - first;
            foreach (var path in paths)
            {
                var window = path.Skip(first).ToArray();
                Assert.Equal(length, window.Length);
                var (location, scale) = TOTO<double>.PatchStatistics(
                    window, 1, length, length, Patch, Math.Max(0, padding - first), starts[p] == 0 ? padded : length);
                var current = new Tensor<double>(
                    window.Select((x, i) => (x - location[i / Patch]) / scale[i / Patch]).ToArray(), new[] { 1, length / Patch, Patch });
                foreach (var layer in model.Layers) current = layer.Forward(current);
                var parameters = current.ToArray();
                int last = length / Patch - 1;
                for (int t = 0; t < Patch; t++)
                    path.Add(location[last] + scale[last] * TOTO<double>.DrawMixture(
                        parameters, (length - Patch + t) * width, 3, random));
            }
        }

        // With 5 paths these three levels are exactly the second, third and fourth smallest.
        var expected = Enumerable.Range(padded, horizon)
            .SelectMany(t => paths.Select(path => path[t]).OrderBy(x => x).Skip(1).Take(3)).ToArray();
        AssertClose(expected, actual, 1e-8);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(8)]
    public void AutoregressiveForecast_ContinuesTheSamePaths(int stride)
    {
        var (once, stepwise) = (LongModel(24, stride), LongModel(8, stride));
        var history = History(Steps);
        var expected = once.Forecast(history);
        stepwise.Forecast(history);
        stepwise.SetParameters(once.GetParameters());

        var forecast = stepwise.AutoregressiveForecast(history, 24);
        Assert.Equal(new[] { 1, 24, 1 }, forecast.Shape.ToArray());
        AssertClose(expected.ToArray(), forecast.ToArray(), 1e-12);
        Assert.Equal(new[] { 1, 3, 1 }, stepwise.AutoregressiveForecast(history, 3).Shape.ToArray());
    }

    [Theory]
    [InlineData(-4)]
    [InlineData(6)]
    [InlineData(Steps)]
    public void AContextStride_MustBeWholePatchesBelowTheContext(int stride)
    {
        Assert.Equal(0, new TOTOOptions<double>().ContextStride);
        Assert.Throws<ArgumentOutOfRangeException>(() => LongModel(Patch, stride));
        // An architecture may give the model a shorter context than the options do.
        Assert.ThrowsAny<ArgumentException>(() => new TOTO<double>(Arch(8, Patch), new TOTOOptions<double>
        {
            ContextLength = Steps, ContextStride = 8, ForecastHorizon = Patch, PatchLength = Patch, HiddenDimension = 8, NumLayers = 1,
            NumHeads = 2, IntermediateSize = 12,
        }));
    }

    [Fact]
    public void EveryWeight_GetsAGradient()
    {
        var model = ReferenceModel(Patch);
        var before = model.GetParameters().ToArray();
        var options = SmallOptions(Patch);
        Assert.True(options.LearningRate > 0);
        model.Train(Window(0, Steps), Window(Steps, Patch));
        var after = model.GetParameters().ToArray();
        // AdamW moves a weight with a gradient by about the rate, far more than its weight decay alone would.
        double rate = options.LearningRate / options.WarmupSteps;
        int moved = before.Where((value, i) => Math.Abs(value - after[i]) > 0.5 * rate).Count();
        Assert.True(moved > 0.95 * before.Length, $"{moved} of {before.Length} weights moved");
    }

    [Fact]
    public void Defaults_AreTheReleasedModelAndTable6()
    {
        var options = new TOTOOptions<double>();
        Assert.Equal(new[] { 4096, 64, 768, 12, 12, 3072, 12, 24, 256, 1 }, new[]
        {
            options.ContextLength, options.PatchLength, options.HiddenDimension, options.NumLayers, options.NumHeads,
            options.IntermediateSize, options.SpacewiseLayerCadence, options.NumMixtureComponents, options.NumSamples, options.NumFeatures,
        });
        Assert.Equal(new[] { 6784, 112255, 135001 }, new[] { options.WarmupSteps, options.StableSteps, options.TotalTrainingSteps });
        Assert.Equal(new[] { 0.0005, 0.9579, 0.9581, 0.0014, 0.5755, 0.1010, 0.1 }, new[]
        {
            options.LearningRate, options.Beta1, options.Beta2, options.WeightDecay, options.NllLossWeight,
            options.RobustLossDelta, options.DropoutRate,
        });
    }

    [Fact]
    public void OptionsCopy_KeepsEveryOption()
    {
        var copy = new TOTOOptions<double>(new TOTOOptions<double>
        {
            NumFeatures = 3, SpacewiseLayerCadence = -1, StableSteps = 7, NumMixtureComponents = 5, NumSamples = 9,
            NllLossWeight = 0.25, RobustLossDelta = 2, ContextStride = 64,
        });
        Assert.Equal(64, copy.ContextStride);
        Assert.Equal(new[] { 3, -1, 7, 5, 9 }, new[]
            { copy.NumFeatures, copy.SpacewiseLayerCadence, copy.StableSteps, copy.NumMixtureComponents, copy.NumSamples });
        Assert.Equal(0.25, copy.NllLossWeight);
        Assert.Equal(2.0, copy.RobustLossDelta);
    }

    [Fact]
    public void Schedule_WarmsUpHoldsAndDecays()
    {
        var options = SmallOptions(Patch);
        options.LearningRate = 0.01;
        options.WarmupSteps = 4;
        options.StableSteps = 3;
        options.TotalTrainingSteps = 11;
        var model = new TOTO<double>(Arch(Steps * 2, Patch * 2), options);
        var schedule = Assert.IsType<WarmupStableDecayScheduler>(
            Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(typeof(TOTO<double>)
                .GetField("_optimizer", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model)).LearningRateScheduler);
        Assert.Equal(0.0025, schedule.CurrentLearningRate, 12);
        Assert.Equal(0.01, schedule.GetLearningRateAtStep(4), 12);
        Assert.Equal(0.01, schedule.GetLearningRateAtStep(7), 12);
        Assert.Equal(1e-5 + (0.01 - 1e-5) * 0.5, schedule.GetLearningRateAtStep(8), 12);
        Assert.Equal(1e-5, schedule.GetLearningRateAtStep(11), 12);
    }

    [Theory]
    [InlineData("cadence")]
    [InlineData("weight")]
    [InlineData("delta")]
    [InlineData("samples")]
    [InlineData("steps")]
    public void InvalidOptions_AreRefused(string which)
    {
        var options = SmallOptions(Patch);
        if (which == "cadence") options.SpacewiseLayerCadence = 0;
        if (which == "weight") options.NllLossWeight = 1.5;
        if (which == "delta") options.RobustLossDelta = 0;
        if (which == "samples") options.NumSamples = 0;
        if (which == "steps") options.TotalTrainingSteps = options.WarmupSteps + options.StableSteps - 1;
        Assert.ThrowsAny<ArgumentException>(() => new TOTO<double>(Arch(Steps * 2, Patch * 2), options));
    }

    [Fact]
    public void Quantiles_AreOrderedAndRepeatable_ForEveryFeature()
    {
        var model = ReferenceModel(6);
        var levels = new[] { 0.05, 0.5, 0.95 };
        var history = Window(0, Steps);
        var quantiles = model.Forecast(history, levels);
        Assert.Equal(new[] { 2, 6, 2, 3 }, quantiles.Shape.ToArray());
        var values = quantiles.ToArray();
        for (int i = 0; i < values.Length; i += 3)
            Assert.True(values[i] <= values[i + 1] && values[i + 1] <= values[i + 2]);
        Assert.Equal(values, model.Forecast(history, levels).ToArray());
        Assert.Equal(model.Forecast(history).ToArray(), values.Where((_, i) => i % 3 == 1).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Forecast(history, new[] { 1.0 }));
    }

    [Fact]
    public void ACallersLoss_TrainsTheMixtureMean()
    {
        var options = SmallOptions(6);
        options.LearningRate = 0.005;
        options.WarmupSteps = 1;
        var model = new TOTO<double>(Arch(Steps * 2, 12), options, lossFunction: new MeanAbsoluteErrorLoss<double>());
        var (history, future) = (Window(0, Steps), Window(Steps, 6));
        model.Train(history, future);
        double first = model.GetLastLoss();
        for (int i = 0; i < 60; i++) model.Train(history, future);
        Assert.True(model.GetLastLoss() < 0.7 * first, $"{first} -> {model.GetLastLoss()}");
    }

    [Fact]
    public void AModelWithTheOldOutputLayer_FailsToLoadWithAClearMessage()
    {
        var old = ReferenceModel(Patch);
        var dense = new DenseLayer<double>(Patch, new IdentityActivation<double>());
        dense.ResolveShapesOnly(new[] { 8 });
        old.Layers.RemoveAt(old.Layers.Count - 1);
        old.Layers.Add(dense);
        var saved = old.Serialize();
        var error = Assert.ThrowsAny<Exception>(
            () => new TOTO<double>(Arch(Steps * 2, Patch * 2), SmallOptions(Patch)).Deserialize(saved));
        Assert.Contains("train it again", string.Join(" ", QuantileForecasterPaperTests.Messages(error)), StringComparison.Ordinal);
    }
}
