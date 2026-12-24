using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>TimeMAE, TimeDiff, TimeGrad, TS2Vec, TimeBridge and CSDI forecast several variables jointly, and TimeGrad reads the lags it is given.</summary>
public class FoundationNumFeaturesTests
{
    private const int Context = 16;
    private const int Horizon = 4;
    private const int Features = 3;

    public static IEnumerable<object[]> Models() => new[] { "TimeMAE", "TimeDiff", "TimeGrad", "TS2Vec", "TimeBridge", "CSDI" }.Select(name => new object[] { name });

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
        "TS2Vec" => TS2VecWith(0.5, 0.5, features),
        "TimeBridge" => TimeBridgeWith(features),
        "CSDI" => CsdiWith(features),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // CSDI forecasts as many steps as it reads.
    private static CSDI<double> CsdiWith(int features, int heads = 2, int time = 8, int feature = 4, double dropout = 0, int samples = 4) =>
        new(Arch(), new CSDIOptions<double>
        {
            SequenceLength = Context, HiddenDimension = 8, NumResidualLayers = 2, NumDiffusionSteps = 5, NumSamples = samples,
            NumHeads = heads, TimeEmbeddingDim = time, FeatureEmbeddingDim = feature, DropoutRate = dropout, NumFeatures = features, Seed = 3,
        });

    private static TimeBridge<double> TimeBridgeWith(int features, int cointegrated = 1, bool stationary = true, int sampled = 3, int patch = 4,
        int samplingLayers = 1, ILossFunction<double>? loss = null, double frequencyWeight = 0.2) =>
        new(Arch(), new TimeBridgeOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, PatchLength = patch, HiddenDimension = 8, NumHeads = 2,
            IntegratedAttentionLayers = 1, PatchSamplingLayers = samplingLayers, CointegratedAttentionLayers = cointegrated,
            IntermediateSize = 12, BridgeDimension = sampled, UseStationarityGating = stationary, AttentionDropoutRate = 0,
            FrequencyLossWeight = frequencyWeight, NumFeatures = features, Seed = 3,
        }, lossFunction: loss);

    private static TS2Vec<double> TS2VecWith(double temporal, double instance, int features = Features) => new(Arch(), new TS2VecOptions<double>
    {
        ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 6, OutputDimension = 8, NumLayers = 2,
        TemporalContrastiveWeight = temporal, InstanceContrastiveWeight = instance, DropoutRate = 0.1, NumFeatures = features, Seed = 3,
    });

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
        for (int step = 0; step < 5; step++)
            model.Train(Series(batch, steps, features), Series(batch, model.PredictionHorizon, features));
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
        Assert.Equal(new[] { 2, model.PredictionHorizon, Features }, both.Shape.ToArray());

        int window = Context * Features;
        for (int row = 0; row < 2; row++)
        {
            var alone = model.Predict(new Tensor<double>(
                new[] { 1, Context, Features }, new Vector<double>(batch.ToArray().Skip(row * window).Take(window).ToArray())));
            Assert.Equal(new[] { 1, model.PredictionHorizon, Features }, alone.Shape.ToArray());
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

    // The projection, the encoder's convolutions (all layers but the last) and the head of a model trained for 3 steps,
    // next to the same model untrained.
    private static (bool EncoderMoved, bool HeadMoved, double[] Encoder) TrainTS2Vec(double temporal, double instance, int batch)
    {
        using var model = TS2VecWith(temporal, instance);
        model.Predict(Series(1, Context, Features));
        double[] Encoder() => model.Layers.Take(model.Layers.Count - 1).SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        double[] Head() => model.Layers[model.Layers.Count - 1].GetParameters().ToArray();
        var encoder = Encoder();
        var head = Head();
        for (int step = 0; step < 3; step++) model.Train(Series(batch, Context, Features), Series(batch, Horizon, Features));
        var trained = Encoder();
        return (!encoder.SequenceEqual(trained), !head.SequenceEqual(Head()), trained);
    }

    [Theory]
    [InlineData(0.5, 0.5, 2, true)]
    [InlineData(0.5, 0.0, 1, true)]
    [InlineData(0.0, 0.5, 2, true)]
    [InlineData(0.0, 0.5, 1, false)] // one series has no other series to contrast with
    [InlineData(0.0, 0.0, 2, false)]
    public void TS2Vec_OnlyTheContrastiveLossesTrainTheEncoder(double temporal, double instance, int batch, bool encoderMoves)
    {
        var (encoderMoved, headMoved, _) = TrainTS2Vec(temporal, instance, batch);
        Assert.Equal(encoderMoves, encoderMoved);
        Assert.True(headMoved);
    }

    [Fact]
    public void TS2Vec_EachContrastTrainsADifferentEncoder()
    {
        var temporal = TrainTS2Vec(0.5, 0, 2).Encoder;
        var instance = TrainTS2Vec(0, 0.5, 2).Encoder;
        var both = TrainTS2Vec(0.5, 0.5, 2).Encoder;
        Assert.NotEqual(temporal, instance);
        Assert.NotEqual(temporal, both);
        Assert.NotEqual(instance, both);
    }

    [Fact]
    public void TS2Vec_KeepsTheUnivariateShapes_AndRejectsQuantilesAndNegativeWeights()
    {
        using var model = TS2VecWith(0.5, 0.5, features: 1);
        Assert.Equal(new[] { Horizon }, model.Forecast(Series(1, Context, 1).Reshape(new[] { Context })).Shape.ToArray());
        Assert.Equal(new[] { 2, Horizon }, model.Predict(Series(2, Context, 1)).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => model.Forecast(Series(1, Context, 1), new[] { 0.1, 0.9 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => TS2VecWith(-0.1, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => TS2VecWith(0.5, -0.1));
    }

    [Fact]
    public void TimeBridge_WithoutCointegratedAttention_ForecastsEachFeatureAlone()
    {
        using var model = TimeBridgeWith(Features, cointegrated: 0);
        Assert.True(model.IsChannelIndependent);
        var input = Series(1, Context, Features);
        var changed = input.Clone();
        for (int t = 0; t < Context; t += 3) changed[t * Features + 2] += 4;
        var before = model.Predict(input);
        var after = model.Predict(changed);
        for (int t = 0; t < Horizon; t++) Assert.Equal(before[t * Features], after[t * Features], 9);
        Assert.Contains(Enumerable.Range(0, Horizon), t => Math.Abs(before[t * Features + 2] - after[t * Features + 2]) > 1e-9);
    }

    [Fact]
    public void TimeBridge_StationarityGating_ChangesTheForecastButNoWeight()
    {
        using var gated = TimeBridgeWith(Features);
        using var plain = TimeBridgeWith(Features, stationary: false);
        var input = Series(1, Context, Features);
        gated.Predict(input);
        plain.Predict(input);
        Assert.Equal(gated.GetParameters().ToArray(), plain.GetParameters().ToArray());
        Assert.NotEqual(gated.Predict(input).ToArray(), plain.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(7)] // more patches than the context has
    public void TimeBridge_SamplesTheGivenNumberOfPatches(int sampled)
    {
        using var model = TimeBridgeWith(5, sampled: sampled);
        TrainBriefly(model, 2, Context, 5);
        Assert.Equal(new[] { 2, Horizon, 5 }, model.Predict(Series(2, Context, 5)).Shape.ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void TimeBridge_RunsWithNoneOrSeveralSamplingLayers(int samplingLayers)
    {
        using var model = TimeBridgeWith(Features, samplingLayers: samplingLayers);
        TrainBriefly(model, 2, Context, Features);
        var input = Series(2, Context, Features);
        using var copy = (TimeBridge<double>)model.Clone();
        Assert.Equal(model.Predict(input).ToArray(), copy.Predict(input).ToArray());
    }

    [Fact]
    public void TimeBridge_Defaults_AreTheOfficialOnes()
    {
        var options = new TimeBridgeOptions<double>();
        Assert.Equal((1, 1, 0), (options.IntegratedAttentionLayers, options.PatchSamplingLayers, options.CointegratedAttentionLayers));
        Assert.Equal((0.0, 0.15, 0.2), (options.DropoutRate, options.AttentionDropoutRate, options.FrequencyLossWeight));
    }

    [Fact]
    public void TimeFrequencyLoss_MatchesAHandComputedValue()
    {
        // Errors 1, -2, 3, 0 over 4 steps: F0 = 2, F1 = (1 - 3) + 2i, F2 = 1 + 2 + 3 = 6.
        // Magnitudes 2, sqrt(8), 6; mean absolute error 1.5.
        double frequency = (2 + Math.Sqrt(8) + 6) / 3;
        var predicted = new Tensor<double>(new[] { 1, 4 }, new Vector<double>(new[] { 2.0, 0, 6, 4 }));
        var target = new Tensor<double>(new[] { 1, 4 }, new Vector<double>(new[] { 1.0, 2, 3, 4 }));
        double Loss(double weight) => new TimeFrequencyLoss<double>(4, 1, weight).ComputeTapeLoss(predicted, target).ToVector()[0];
        Assert.Equal(1.5, Loss(0), 9);
        Assert.Equal(0.8 * 1.5 + 0.2 * frequency, Loss(0.2), 5);
        Assert.Equal(frequency, Loss(1), 5);
        Assert.Equal(0, new TimeFrequencyLoss<double>(4, 1, 0.2).ComputeTapeLoss(target, target).ToVector()[0], 9);
    }

    [Fact]
    public void TimeFrequencyLoss_TransformsEachFeatureOverItsSteps()
    {
        // The features take turns in memory; only the first is wrong, by 1, -2, 3, 0.
        var predicted = new Tensor<double>(new[] { 1, 4, 2 }, new Vector<double>(new[] { 1.0, 5, -2, 5, 3, 5, 0, 5 }));
        var target = new Tensor<double>(new[] { 1, 4, 2 }, new Vector<double>(new[] { 0.0, 5, 0, 5, 0, 5, 0, 5 }));
        double loss = new TimeFrequencyLoss<double>(4, 2, 1).ComputeTapeLoss(predicted, target).ToVector()[0];
        Assert.Equal((2 + Math.Sqrt(8) + 6) / 6, loss, 5);
    }

    [Fact]
    public void TimeBridge_AGivenLossReplacesThePublishedOne()
    {
        double[] Trained(double weight, ILossFunction<double>? loss)
        {
            using var model = TimeBridgeWith(Features, frequencyWeight: weight, loss: loss);
            TrainBriefly(model, 2, Context, Features);
            return model.GetParameters().ToArray();
        }

        Assert.NotEqual(Trained(0.1, null), Trained(0.9, null));
        Assert.Equal(Trained(0.1, new MeanSquaredErrorLoss<double>()), Trained(0.9, new MeanSquaredErrorLoss<double>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => TimeBridgeWith(Features, frequencyWeight: 1.5));
    }

    [Fact]
    public void TimeBridge_KeepsTheUnivariateShapes_AndRejectsQuantilesAndPartialPatches()
    {
        using var model = TimeBridgeWith(1);
        Assert.Equal(new[] { Horizon }, model.Forecast(Series(1, Context, 1).Reshape(new[] { Context })).Shape.ToArray());
        Assert.Equal(new[] { 2, Horizon }, model.Predict(Series(2, Context, 1)).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => model.Forecast(Series(1, Context, 1), new[] { 0.1, 0.9 }));
        Assert.Throws<ArgumentException>(() => TimeBridgeWith(1, patch: 5));
    }

    [Fact]
    public void Csdi_Quantiles_AreOrdered_AndTheirMedianIsTheForecast()
    {
        using var model = CsdiWith(Features);
        TrainBriefly(model, 2, Context, Features);
        var input = Series(2, Context, Features);
        var quantiles = model.Forecast(input, new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 2, Context, Features * 3 }, quantiles.Shape.ToArray());
        var point = model.Predict(input);
        for (int i = 0; i < point.Length; i++)
        {
            Assert.True(quantiles[3 * i] < quantiles[3 * i + 1] && quantiles[3 * i + 1] < quantiles[3 * i + 2]);
            Assert.Equal(point[i], quantiles[3 * i + 1], 9);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => model.Forecast(input, new[] { 1.5 }));
    }

    [Theory]
    [InlineData(4, 8, 4)]
    [InlineData(2, 6, 4)]
    [InlineData(2, 7, 4)] // an odd width has one sine more than cosines
    [InlineData(2, 8, 5)]
    public void Csdi_HeadsAndEmbeddingWidths_ChangeTheForecast(int heads, int time, int feature)
    {
        using var plain = CsdiWith(Features);
        using var other = CsdiWith(Features, heads, time, feature);
        TrainBriefly(plain, 2, Context, Features);
        TrainBriefly(other, 2, Context, Features);
        var input = Series(1, Context, Features);
        Assert.NotEqual(plain.Predict(input).ToArray(), other.Predict(input).ToArray());
        if (heads == 2) Assert.NotEqual(plain.GetParameters().Length, other.GetParameters().Length);
    }

    [Fact]
    public void Csdi_TrainingLowersTheDenoisingLoss_WithDropout()
    {
        using var model = CsdiWith(Features, dropout: 0.1);
        ITrainingObjectiveProvider<double> objective = model;
        var input = Series(2, Context, Features);
        double before = objective.EvaluateTrainingObjective(input, input);
        for (int step = 0; step < 300; step++) model.Train(input, input);
        Assert.True(objective.EvaluateTrainingObjective(input, input) < 0.9 * before);
    }

    [Fact]
    public void Csdi_AtThePublishedSize_HasItsParameters_AndSurvivesSaving()
    {
        // Every network size and the 50 diffusion steps are the defaults; only the number of paths is lower than 100.
        CSDI<double> Published() => new(Arch(100), new CSDIOptions<double> { NumFeatures = 2, NumSamples = 2, Seed = 3 });
        using var model = Published();
        var input = Series(1, 100, 2);
        model.Train(input, input);

        // The authors' network for K = 2: input 192, feature table 32, step embedding 33024, four blocks of 94016, and
        // the output layers 4160 + 65.
        Assert.Equal(192 + 32 + 33024 + 4 * 94016 + 4160 + 65, model.GetParameters().Length);

        using var loaded = Published();
        loaded.Deserialize(model.Serialize());
        var forecast = model.Predict(input);
        Assert.Equal(new[] { 1, 100, 2 }, forecast.Shape.ToArray());
        Assert.Equal(forecast.ToArray(), loaded.Predict(input).ToArray());
    }

    [Fact]
    public void Csdi_ReadsNaNAsMissing_InTheHistoryAndTheTarget()
    {
        using var model = CsdiWith(Features);
        var input = Series(1, Context, Features);
        var gaps = input.Clone();
        gaps[4] = double.NaN;
        gaps[20] = double.NaN;
        for (int step = 0; step < 5; step++) model.Train(gaps, gaps);

        var forecast = model.Predict(gaps).ToArray();
        Assert.DoesNotContain(forecast, value => double.IsNaN(value) || double.IsInfinity(value));
        Assert.NotEqual(model.Predict(input).ToArray(), forecast);
    }

    [Fact]
    public void Csdi_KeepsTheUnivariateShapes_AndForecastsBeyondItsWindow()
    {
        using var model = CsdiWith(1);
        var flat = Series(1, Context, 1).Reshape(new[] { Context });
        Assert.Equal(new[] { Context }, model.Forecast(flat).Shape.ToArray());
        Assert.Equal(new[] { 2, Context }, model.Predict(Series(2, Context, 1)).Shape.ToArray());
        Assert.Equal(new[] { 1, Context, 2 }, model.Forecast(flat, new[] { 0.1, 0.9 }).Shape.ToArray());
        Assert.Equal(Context + 3, model.AutoregressiveForecast(flat, Context + 3).Length);
        Assert.Throws<ArgumentException>(() => CsdiWith(1, heads: 3));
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
