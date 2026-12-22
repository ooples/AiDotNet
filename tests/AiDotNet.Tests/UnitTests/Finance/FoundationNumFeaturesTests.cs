using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>TimeMAE, TimeDiff and TimeGrad forecast several variables jointly, and TimeGrad reads the lags it is given.</summary>
public class FoundationNumFeaturesTests
{
    private const int Context = 16;
    private const int Horizon = 4;
    private const int Features = 3;

    public static IEnumerable<object[]> Models() => new[] { "TimeMAE", "TimeDiff", "TimeGrad" }.Select(name => new object[] { name });

    private static NeuralNetworkArchitecture<double> Arch(int steps = Context) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: steps);

    private static TimeSeriesFoundationModelBase<double> Create(string name, int features = Features) => name switch
    {
        "TimeMAE" => new TimeMAE<double>(Arch(), new TimeMAEOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, PatchLength = 4, HiddenDimension = 8, NumEncoderLayers = 1,
            NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0, NumFeatures = features, Seed = 3,
        }),
        "TimeDiff" => new TimeDiff<double>(Arch(), new TimeDiffOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, DiffusionSteps = 5,
            TrainingBatchSize = 4, DropoutRate = 0, NumFeatures = features, Seed = 3,
        }),
        "TimeGrad" => TimeGradWith(features),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static TimeGrad<double> TimeGradWith(int features, params int[] lags) => new(Arch(Context + lags.DefaultIfEmpty(1).Max() - 1), new TimeGradOptions<double>
    {
        ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumRnnLayers = 1, NumDiffusionSteps = 5,
        NumSamples = 4, DenoisingNetworkDim = 8, ResidualLayers = 2, ResidualChannels = 4, TimeEmbeddingDim = 8,
        DropoutRate = 0, NumFeatures = features, LagsSeq = lags, Seed = 3,
    });

    private static Tensor<double> Series(int batch, int steps, int features) => new(new[] { batch, steps, features },
        new Vector<double>(Enumerable.Range(0, batch * steps * features)
            .Select(i => 5 + 10 * (i % features) + Math.Sin(0.4 * i) + 0.3 * Math.Cos(1.7 * i)).ToArray()));

    // TimeGrad's last layer starts at zero, so a few steps make every path count.
    private static void TrainBriefly(TimeSeriesFoundationModelBase<double> model, int batch, int steps, int features)
    {
        for (int step = 0; step < 5; step++) model.Train(Series(batch, steps, features), Series(batch, Horizon, features));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Forecast_HasEveryFeature_AndEachRowIsForecastAlone(string name)
    {
        using var model = Create(name);
        Assert.Equal(Features, model.NumFeatures);
        Assert.False(model.IsChannelIndependent);
        TrainBriefly(model, 2, Context, Features);

        var batch = Series(2, Context, Features);
        var both = model.Predict(batch);
        Assert.Equal(new[] { 2, Horizon, Features }, both.Shape.ToArray());

        int window = Context * Features;
        for (int row = 0; row < 2; row++)
        {
            var alone = model.Predict(new Tensor<double>(
                new[] { 1, Context, Features }, new Vector<double>(batch.ToArray().Skip(row * window).Take(window).ToArray())));
            Assert.Equal(new[] { 1, Horizon, Features }, alone.Shape.ToArray());
            for (int i = 0; i < alone.Length; i++) Assert.Equal(alone[i], both[row * alone.Length + i], 9);
        }
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void OneFeaturesForecast_DependsOnTheOthers(string name)
    {
        using var model = Create(name);
        TrainBriefly(model, 2, Context, Features);
        var input = Series(1, Context, Features);
        var changed = input.Clone();
        for (int t = 0; t < Context; t += 3) changed[t * Features + 2] += 4;

        var before = model.Predict(input);
        var after = model.Predict(changed);
        Assert.Contains(Enumerable.Range(0, Horizon), t => Math.Abs(before[t * Features] - after[t * Features]) > 1e-12);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Clone_KeepsTheFeatures(string name)
    {
        using var model = Create(name);
        TrainBriefly(model, 2, Context, Features);
        var input = Series(2, Context, Features);
        var copy = Assert.IsAssignableFrom<TimeSeriesFoundationModelBase<double>>(model.Clone());
        Assert.Equal(Features, copy.NumFeatures);
        Assert.Equal(model.Predict(input).ToArray(), copy.Predict(input).ToArray());
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void InvalidFeatures_AreRefused(string name)
    {
        Assert.ThrowsAny<ArgumentException>(() => Create(name, features: 0));
        using var model = Create(name);
        Assert.Throws<ArgumentException>(() => model.Predict(Series(1, Context, Features + 1)));
    }

    [Fact]
    public void TimeMAE_MaskedPretraining_HidesEveryFeatureOfAPatch()
    {
        using var model = (TimeMAE<double>)Create("TimeMAE");
        model.Predict(Series(1, Context, Features));
        var (reconstructed, mask) = model.PretrainMaskedReconstruction(Series(2, Context, Features), seed: 1);
        Assert.Equal(new[] { 2, Context, Features }, reconstructed.Shape.ToArray());
        Assert.Equal(new[] { 2, Context / 4 }, mask.Shape.ToArray());
    }

    [Fact]
    public void TimeDiff_RejectsQuantiles()
    {
        using var model = Create("TimeDiff");
        Assert.Throws<NotSupportedException>(() => model.Forecast(Series(1, Context, Features), new[] { 0.1, 0.9 }));
    }

    [Fact]
    public void TimeGrad_Quantiles_AreOrderedPerFeature()
    {
        using var model = Create("TimeGrad");
        TrainBriefly(model, 2, Context, Features);
        var quantiles = model.Forecast(Series(1, Context, Features), new[] { 0.1, 0.9 });
        Assert.Equal(new[] { 1, Horizon, Features * 2 }, quantiles.Shape.ToArray());
        for (int i = 0; i < quantiles.Length; i += 2) Assert.True(quantiles[i] < quantiles[i + 1]);
    }

    [Fact]
    public void TimeGrad_Lags_NeedTheirHistory_AndLagOneIsTheDefault()
    {
        using var plain = TimeGradWith(1);
        using var one = TimeGradWith(1, 1);
        using var lagged = TimeGradWith(1, 8, 1);
        const int history = Context + 7;
        Assert.Equal(history, lagged.SequenceLength);
        Assert.Throws<ArgumentException>(() => lagged.Predict(Series(1, Context, 1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => TimeGradWith(1, 0));

        foreach (var model in new[] { plain, one, lagged }) TrainBriefly(model, 2, history, 1);
        var input = Series(1, history, 1);
        Assert.Equal(plain.Predict(input).ToArray(), one.Predict(input).ToArray());

        // Only a lag above 1 reaches the steps before the context.
        var changed = input.Clone();
        changed[0] += 3;
        Assert.Equal(plain.Predict(input).ToArray(), plain.Predict(changed).ToArray());
        Assert.NotEqual(lagged.Predict(input).ToArray(), lagged.Predict(changed).ToArray());
    }
}
