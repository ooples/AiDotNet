using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.DecoderReference;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Kronos (Shi et al. 2025) against the authors' released code (tools/reference-data/kronos_reference.py): the tokenizer with
/// its loss, the forecaster with its loss, one training step of each, the sampling distribution and a whole dated forecast.
/// Then the two training stages, the builder, and persistence.
/// </summary>
public class KronosPaperTests
{
    private const int Features = 3;

    private static NeuralNetworkArchitecture<double> Architecture(int context, int horizon, int features) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: context * features, outputSize: horizon * features);

    private static Kronos<double> Reference() => new(Architecture(5, 4, Features), new KronosOptions<double>
    {
        ContextLength = 5, ForecastHorizon = 4, NumCandlestickFeatures = Features, CoarseBits = 3, FineBits = 3,
        TokenizerHiddenDimension = 8, TokenizerIntermediateSize = 12, TokenizerNumHeads = 2, TokenizerEncoderLayers = 1,
        TokenizerDecoderLayers = 1, HiddenDimension = 8, IntermediateSize = 12, NumLayers = 1, NumHeads = 2,
        NumSamples = 2, Temperature = 1.0, TopK = 1, TopP = 1.0, DropoutRate = 0.0, Seed = 1,
    });

    private static KronosOptions<double> Small(int? tokenizerSteps) => new()
    {
        ContextLength = 12, ForecastHorizon = 2, NumCandlestickFeatures = Features, CoarseBits = 3, FineBits = 3,
        TokenizerHiddenDimension = 8, TokenizerIntermediateSize = 16, TokenizerNumHeads = 2, TokenizerEncoderLayers = 1,
        TokenizerDecoderLayers = 1, HiddenDimension = 8, IntermediateSize = 16, NumLayers = 1, NumHeads = 2,
        NumSamples = 4, DropoutRate = 0.0, Seed = 3, TokenizerTrainingSteps = tokenizerSteps,
    };

    private static Kronos<double> SmallModel(int? tokenizerSteps, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
        => new(Architecture(12, 2, Features), Small(tokenizerSteps), optimizer ?? Adam(1));

    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> Adam(int epochs) =>
        new(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 3e-3, MaxIterations = epochs, BatchSize = 5,
        });

    private static Tensor<double> Candles(int rows, int length, int start = 0)
    {
        var candles = new Tensor<double>(new[] { rows, length, Features });
        for (int row = 0; row < rows; row++)
        for (int t = 0; t < length; t++)
        for (int feature = 0; feature < Features; feature++)
            candles[row, t, feature] = 100.0 * (row + 1) + 3.0 * Math.Sin(0.6 * (start + t) + row + 0.4 * feature);
        return candles;
    }

    private static double[] Weights(Kronos<double> model, bool tokenizer) =>
        (tokenizer ? model.Layers.Take(1) : model.Layers.Skip(1)).SelectMany(Parameters).SelectMany(p => p.ToArray()).ToArray();

    [Fact(Timeout = 120000)]
    public async Task Tokenizer_MatchesTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("kronos_reference.json");
        var model = Reference();
        Load(model.Layers.Take(1), f.GetProperty("tokenizer"));
        var tokenizer = model.Tokenizer;
        var x = DecoderReference.Tensor(f.GetProperty("x"), 2, 6, Features);
        var latent = tokenizer.Encode(x);
        var (coarse, fine) = tokenizer.Codes(latent);
        Assert.Equal(Values(f.GetProperty("coarse")), coarse.ToArray());
        Assert.Equal(Values(f.GetProperty("fine")), fine.ToArray());

        var bits = tokenizer.Bits(latent);
        Close(f.GetProperty("coarse_reconstruction"), tokenizer.DecodeCoarse(bits), "coarse reconstruction");
        Close(f.GetProperty("reconstruction"), tokenizer.Decode(bits), "reconstruction");
        // Decoding the codes is decoding the bits they name.
        Close(f.GetProperty("reconstruction"), tokenizer.Decode(tokenizer.BitsOf(coarse, fine)), "decoded codes");
        Close(f.GetProperty("code_loss"), tokenizer.CodeLoss(latent, bits, 0.05, 1.0, 1.1, 0.05)[0], "code loss");

        var (before, after) = SgdStep(model.Layers.Take(1), () => model.TokenizerLoss(x), 0.001);
        Close(f.GetProperty("tokenizer_loss"), before, "tokenizer loss");
        Close(f.GetProperty("tokenizer_loss_after_sgd"), after, "tokenizer loss after one step");
    }

    [Fact(Timeout = 120000)]
    public async Task Forecaster_MatchesTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("kronos_reference.json");
        var model = Reference();
        Load(model.Layers.Skip(1), f.GetProperty("predictor"));
        var ids = f.GetProperty("ids").EnumerateArray().Select(codes => DecoderReference.Tensor(codes, 2, 5)).ToArray();
        var stamps = DecoderReference.Tensor(f.GetProperty("stamps"), 2, 11, 5);
        var dates = new Tensor<double>(new[] { 2, 5, 5 });
        for (int row = 0; row < 2; row++)
        for (int t = 0; t < 5; t++)
        for (int column = 0; column < 5; column++)
            dates[row, t, column] = stamps[row, t, column];

        var embedding = Assert.IsType<KronosTokenEmbeddingLayer<double>>(model.Layers[1]);
        var output = Assert.IsType<KronosOutputLayer<double>>(model.Layers[model.Layers.Count - 1]);
        var states = model.States(ids[0], ids[1], dates);
        Close(f.GetProperty("coarse_logits"), output.CoarseLogits(states), "coarse logits");
        Close(f.GetProperty("fine_logits"),
            output.FineLogits(output.Condition(states, embedding.EmbedCoarse(ids[4]), queryLast: false)), "fine logits");
        var next = DecoderReference.Tensor(new[] { ids[4][0, 0], ids[4][1, 0] }, 2, 1);
        Close(f.GetProperty("next_fine_logits"),
            output.FineLogits(output.Condition(states, embedding.EmbedCoarse(next), queryLast: true)), "next fine logits");

        var data = new[] { ids[0], ids[1], ids[2], ids[3], ids[4], dates };
        var (before, after) = SgdStep(model.Layers.Skip(1), () => model.ForecasterLoss(data), 0.1);
        Close(f.GetProperty("predictor_loss"), before, "forecaster loss");
        Close(f.GetProperty("predictor_loss_after_sgd"), after, "forecaster loss after one step");
    }

    [Fact(Timeout = 120000)]
    public async Task DatedForecast_LongerThanTheContext_MatchesTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("kronos_reference.json");
        var model = Reference();
        Load(model.Layers.Take(1), f.GetProperty("tokenizer"));
        Load(model.Layers.Skip(1), f.GetProperty("predictor"));
        var candles = DecoderReference.Tensor(f.GetProperty("candles"), 2, 7, Features);
        var stamps = DecoderReference.Tensor(f.GetProperty("stamps"), 2, 11, 5);
        // Seven candles and their dates, then four rows that carry only the dates to forecast.
        var input = new Tensor<double>(new[] { 2, 11, Features + 5 });
        for (int row = 0; row < 2; row++)
        for (int t = 0; t < 11; t++)
        for (int column = 0; column < Features + 5; column++)
            input[row, t, column] = column >= Features ? stamps[row, t, column - Features] : t < 7 ? candles[row, t, column] : 0.0;
        var forecast = model.Forecast(input);
        Assert.Equal(new[] { 2, 4, Features }, forecast.Shape.ToArray());
        Close(f.GetProperty("forecast"), forecast, "forecast");
    }

    [Fact]
    public void SamplingDistribution_MatchesTheReleasedFilters()
    {
        var f = Fixture("kronos_reference.json");
        var logits = Values(f.GetProperty("logits"));
        var cases = f.GetProperty("sampling_cases").EnumerateArray().ToArray();
        var expected = f.GetProperty("distributions").EnumerateArray().ToArray();
        Assert.Equal(cases.Length, expected.Length);
        for (int i = 0; i < cases.Length; i++)
        {
            var setting = Values(cases[i]);
            Close(Values(expected[i]), Kronos<double>.Probabilities(logits, setting[0], (int)setting[1], setting[2]), $"case {i}");
        }
    }

    [Fact]
    public void Defaults_AreTheReleasedBaseModel()
    {
        var options = new KronosOptions<double>();
        Assert.Equal((512, 832, 12, 16, 2048, 10, 10), (options.ContextLength, options.HiddenDimension, options.NumLayers,
            options.NumHeads, options.IntermediateSize, options.CoarseBits, options.FineBits));
        Assert.Equal((256, 512, 4, 3, 3), (options.TokenizerHiddenDimension, options.TokenizerIntermediateSize,
            options.TokenizerNumHeads, options.TokenizerEncoderLayers, options.TokenizerDecoderLayers));
        Assert.Equal(1000, options.TokenizerTrainingSteps);
    }

    // With the output weights zero, the codes follow the biases alone. One bit per code leaves four outcomes with known
    // probabilities, and each decodes to a value of its own.
    [Fact(Timeout = 120000)]
    public async Task SampledPaths_FollowAKnownDistribution()
    {
        await Task.Yield();
        var model = new Kronos<double>(Architecture(6, 1, 1), new KronosOptions<double>
        {
            ContextLength = 8, ForecastHorizon = 1, NumCandlestickFeatures = 1, CoarseBits = 1, FineBits = 1,
            TokenizerHiddenDimension = 8, TokenizerIntermediateSize = 16, TokenizerNumHeads = 2, TokenizerEncoderLayers = 1,
            TokenizerDecoderLayers = 1, HiddenDimension = 8, IntermediateSize = 16, NumLayers = 1, NumHeads = 2,
            NumSamples = 8000, Temperature = 1.0, TopP = 1.0, DropoutRate = 0.0, Seed = 9,
        });
        var coarseOdds = new[] { 0.7, 0.3 };
        var fineOdds = new[] { 0.4, 0.6 };
        foreach (var parameter in Parameters(model.Layers[model.Layers.Count - 1]))
        {
            // Both heads are [codes, width]; their biases are the only [2, 1] parameters.
            if (parameter.Rank == 2 && parameter.Shape[0] == 2) Set(parameter, new double[parameter.Length]);
        }

        var biases = Parameters(model.Layers[model.Layers.Count - 1]).Where(p => p.Length == 2).ToArray();
        Assert.Equal(2, biases.Length);
        Set(biases[0], coarseOdds.Select(p => Math.Log(p)).ToArray());
        Set(biases[1], fineOdds.Select(p => Math.Log(p)).ToArray());

        var history = DecoderReference.Tensor(new[] { -1.2, 0.4, 0.9, -0.3, 1.4, -0.8 }, 1, 6, 1);
        var paths = model.SamplePaths(history, null, 1).ToArray();
        Assert.Equal(8000, paths.Length);

        var tokenizer = model.Tokenizer;
        var (coarse, fine) = tokenizer.Codes(tokenizer.Encode(history));
        int matched = 0;
        for (int c = 0; c < 2; c++)
        for (int g = 0; g < 2; g++)
        {
            var rebuilt = tokenizer.Decode(tokenizer.BitsOf(
                DecoderReference.Tensor(coarse.ToArray().Append(c).ToArray(), 1, 7),
                DecoderReference.Tensor(fine.ToArray().Append(g).ToArray(), 1, 7))).ToArray();
            int count = paths.Count(value => Math.Abs(value - rebuilt[6]) < 1e-9);
            matched += count;
            // Four standard errors over 8000 draws are at most 0.023.
            Assert.InRange(count / 8000.0, coarseOdds[c] * fineOdds[g] - 0.023, coarseOdds[c] * fineOdds[g] + 0.023);
        }

        Assert.Equal(8000, matched);
    }

    [Fact(Timeout = 120000)]
    public async Task Training_TokenizerFirst_ThenTheForecasterWithTheTokenizerFrozen()
    {
        await Task.Yield();
        var model = SmallModel(tokenizerSteps: 3);
        var history = Candles(4, 12);
        var future = Candles(4, 2, start: 12);
        var forecaster = Weights(model, tokenizer: false);
        var tokenizer = Weights(model, tokenizer: true);
        for (int step = 0; step < 3; step++) model.Train(history, future);
        Assert.Equal(forecaster, Weights(model, tokenizer: false));
        Assert.NotEqual(tokenizer, Weights(model, tokenizer: true));

        // The forecaster still holds its random weights, so there is nothing to forecast with.
        var refused = Assert.Throws<InvalidOperationException>(() => model.Forecast(history));
        Assert.Contains("training ended during the tokenizer phase", refused.Message);
        Assert.Contains(nameof(KronosOptions<double>.TokenizerTrainingSteps), refused.Message);

        tokenizer = Weights(model, tokenizer: true);
        model.Train(history, future);
        Assert.Equal(tokenizer, Weights(model, tokenizer: true));
        Assert.NotEqual(forecaster, Weights(model, tokenizer: false));
        Assert.Equal(new[] { 4, 2, Features }, model.Forecast(history).Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Training_WithZeroTokenizerSteps_NeverChangesTheTokenizer_AndNullTrainsBoth()
    {
        await Task.Yield();
        var history = Candles(4, 12);
        var future = Candles(4, 2, start: 12);
        var frozen = SmallModel(tokenizerSteps: 0);
        var before = Weights(frozen, tokenizer: true);
        frozen.Train(history, future);
        Assert.Equal(before, Weights(frozen, tokenizer: true));

        var joint = SmallModel(tokenizerSteps: null);
        var tokenizer = Weights(joint, tokenizer: true);
        var forecaster = Weights(joint, tokenizer: false);
        joint.Train(history, future);
        Assert.NotEqual(tokenizer, Weights(joint, tokenizer: true));
        Assert.NotEqual(forecaster, Weights(joint, tokenizer: false));
    }

    [Theory(Timeout = 180000)]
    [InlineData(1000)]
    [InlineData(0)]
    public async Task Training_LowersTheLossOfItsStage(int tokenizerSteps)
    {
        await Task.Yield();
        var model = SmallModel(tokenizerSteps);
        var objective = (ITrainingObjectiveProvider<double>)model;
        var history = Candles(4, 12);
        var future = Candles(4, 2, start: 12);
        double before = objective.EvaluateTrainingObjective(history, future);
        for (int step = 0; step < 100; step++) model.Train(history, future);
        double after = objective.EvaluateTrainingObjective(history, future);
        Assert.True(after < 0.8 * before, $"{before} -> {after}");
    }

    [Fact]
    public void Calendar_ReadsDates_AndRefusesImpossibleOnes()
    {
        // 2024-02-29 was a Thursday, and 2024-03-03 a Sunday.
        var calendar = Kronos<double>.CalendarFeatures(new[] { new DateTime(2024, 2, 29, 9, 35, 0), new DateTime(2024, 3, 3, 23, 0, 0) });
        Assert.Equal(new[] { 2, 5 }, calendar.Shape.ToArray());
        Assert.Equal(new double[] { 35, 9, 3, 29, 2, 0, 23, 6, 3, 3 }, calendar.ToArray());

        var model = SmallModel(tokenizerSteps: null);
        var input = new Tensor<double>(new[] { 14, Features + 5 });
        for (int t = 0; t < 14; t++)
        {
            input[t, 0] = input[t, 1] = input[t, 2] = 10 + t;
            input[t, Features + 3] = input[t, Features + 4] = 1;
        }

        Assert.Equal(new[] { 2, Features }, model.Forecast(input).Shape.ToArray());
        input[13, Features + 1] = 24;
        Assert.Throws<ArgumentException>(() => model.Forecast(input));
    }

    [Fact(Timeout = 120000)]
    public async Task Forecast_IsRepeatable_AndDoesNotDependOnTheBatch()
    {
        await Task.Yield();
        var model = SmallModel(tokenizerSteps: null);
        var rows = Candles(2, 9);
        var both = model.Forecast(rows, new[] { 0.25, 0.75 });
        Assert.Equal(new[] { 2, 2, Features, 2 }, both.Shape.ToArray());
        Assert.Equal(both.ToArray(), model.Forecast(rows, new[] { 0.25, 0.75 }).ToArray());
        int size = 9 * Features;
        var alone = Enumerable.Range(0, 2).SelectMany(row => model.Forecast(
            DecoderReference.Tensor(rows.ToArray().Skip(row * size).Take(size).ToArray(), 9, Features), new[] { 0.25, 0.75 }).ToArray());
        Close(alone.ToArray(), both.ToArray(), "batched forecast");
    }

    [Fact(Timeout = 120000)]
    public async Task SaveLoadAndClone_KeepTheForecastAndTheStage_AndOlderSavesAreRefused()
    {
        await Task.Yield();
        var history = Candles(2, 12);
        var future = Candles(2, 2, start: 12);
        var model = SmallModel(tokenizerSteps: 1);
        model.Train(history, future);
        // Saved between the stages: the loaded model still knows that its forecaster is untrained.
        var between = SmallModel(tokenizerSteps: 1);
        between.Deserialize(model.Serialize());
        Assert.Throws<InvalidOperationException>(() => between.Forecast(history));

        model.Train(history, future);
        var expected = model.Forecast(history).ToArray();
        var payload = model.Serialize();
        var loaded = SmallModel(tokenizerSteps: 1);
        loaded.Deserialize(payload);
        Assert.Equal(expected, loaded.Forecast(history).ToArray());
        var clone = Assert.IsType<Kronos<double>>(model.Clone());
        Assert.Equal(expected, clone.Forecast(history).ToArray());

        var refused = Assert.Throws<InvalidDataException>(
            () => SmallModel(tokenizerSteps: 1).Deserialize(WithoutState(payload, "_tokenizerSteps")));
        Assert.Contains("Refit the model", refused.Message);
    }

    private static IAiModelBuilder<double, Tensor<double>, Tensor<double>> Builder(Kronos<double> model, int epochs, bool streaming)
    {
        var history = Candles(20, 12);
        var future = Candles(20, 2, start: 12);
        Tensor<double> Row(Tensor<double> rows, int index, int length) => DecoderReference.Tensor(
            rows.ToArray().Skip(index * length * Features).Take(length * Features).ToArray(), length, Features);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureOptimizer(Adam(epochs));
        return streaming
            ? builder.ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                20, (index, _) => Task.FromResult((Row(history, index, 12), Row(future, index, 2))), batchSize: 5, prefetchCount: 1, numWorkers: 1))
            : builder.ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(history, future));
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_TrainsBothStages(bool streaming)
    {
        // At least two steps per epoch: four epochs pass the two tokenizer steps on either path.
        var result = await Builder(SmallModel(tokenizerSteps: 2), epochs: 4, streaming).BuildAsync();
        var forecast = result.Predict(Candles(2, 12));
        Assert.Equal(new[] { 2, 2, Features }, forecast.Shape.ToArray());
        Assert.All(forecast.ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_RefusesARunThatEndsInTheTokenizerStage_BeforeTraining(bool streaming)
    {
        var model = SmallModel(tokenizerSteps: 1000);
        var before = Weights(model, tokenizer: true);
        var refused = await Assert.ThrowsAsync<InvalidOperationException>(() => Builder(model, epochs: 2, streaming).BuildAsync());
        Assert.Contains(nameof(KronosOptions<double>.TokenizerTrainingSteps), refused.Message);
        Assert.Equal(before, Weights(model, tokenizer: true));
    }
}
