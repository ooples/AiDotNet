using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Graph;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Issue #2915 items 3 and 4: a series' forecast must not depend on the other series in its batch. The probe is the
/// issue's [A; B] pair, A a sine near 10 and B a cosine near 1000: predicting [A; B] as one [2, 32, 1] batch must give
/// two forecasts, each equal to that series predicted alone. Before the fix PatchTST/ITransformer pooled their RevIN
/// statistics over the batch (A's forecast moved from about 10 to 205..1867), and the six foundation models returned a
/// single forecast for the whole batch.
/// </summary>
public class ForecastBatchRowIndependenceTests
{
    private const int Context = 32;
    private const int Horizon = 4;

    private static readonly double[] A = Enumerable.Range(0, Context).Select(t => Math.Sin(t / 3.0) + 10).ToArray();
    private static readonly double[] B = Enumerable.Range(0, Context).Select(t => 1000 + 50 * Math.Cos(t / 5.0)).ToArray();

    private static NeuralNetworkArchitecture<double> Arch() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon);

    private static Tensor<double> Series(params double[][] rows) =>
        new(new[] { rows.Length, Context, 1 }, new Vector<double>(rows.SelectMany(r => r).ToArray()));

    private static void AssertBatchEqualsRowsAlone(Func<Tensor<double>, Tensor<double>> predict)
    {
        var alone = new[] { predict(Series(A)).ToArray(), predict(Series(B)).ToArray() };
        var batched = predict(Series(A, B));

        Assert.Equal(2, batched.Shape[0]);
        var values = batched.ToArray();
        Assert.Equal(alone[0].Length + alone[1].Length, values.Length);
        int width = alone[0].Length;
        for (int row = 0; row < 2; row++)
        {
            for (int i = 0; i < width; i++)
            {
                double expected = alone[row][i];
                double actual = values[row * width + i];
                Assert.True(Math.Abs(expected - actual) <= 1e-9 * Math.Max(1.0, Math.Abs(expected)),
                    $"row {row}, step {i}: batched {actual} vs alone {expected}");
            }
        }
    }

    private static PatchTST<double> NewPatchTST() => new(Arch(), options: new PatchTSTOptions<double>
    {
        SequenceLength = Context, PredictionHorizon = Horizon, NumFeatures = 1, PatchSize = 8, Stride = 4,
        NumLayers = 1, NumHeads = 2, ModelDimension = 16, FeedForwardDimension = 16, Dropout = 0, Seed = 1,
    });

    private static ITransformer<double> NewITransformer() => new(Arch(), options: new ITransformerOptions<double>
    {
        SequenceLength = Context, PredictionHorizon = Horizon, NumFeatures = 1,
        NumLayers = 1, NumHeads = 2, ModelDimension = 16, FeedForwardDimension = 16, Dropout = 0, Seed = 1,
    });

    [Fact]
    public void PatchTST_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(NewPatchTST().Predict);

    [Fact]
    public void ITransformer_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(NewITransformer().Predict);

    // The training forward runs the same RevIN: each sample of a mini-batch must be normalized by its own statistics.
    [Fact]
    public void PatchTST_RevIN_NormalizesEachBatchRowByItsOwnStatistics()
    {
        var model = NewPatchTST();
        AssertBatchEqualsRowsAlone(model.ApplyInstanceNormalization);
        AssertStandardized(model.ApplyInstanceNormalization(Series(A, B)).ToArray());
    }

    [Fact]
    public void ITransformer_RevIN_NormalizesEachBatchRowByItsOwnStatistics()
    {
        var model = NewITransformer();
        AssertBatchEqualsRowsAlone(model.ApplyInstanceNormalization);
        AssertStandardized(model.ApplyInstanceNormalization(Series(A, B)).ToArray());
    }

    // RevIN reference: per (instance, feature) over time, mean 0 and population variance var / (var + 1e-5) ~ 1.
    private static void AssertStandardized(double[] normalized)
    {
        var raw = new[] { A, B };
        for (int row = 0; row < 2; row++)
        {
            double mean = raw[row].Average();
            double std = Math.Sqrt(raw[row].Select(v => (v - mean) * (v - mean)).Average() + 1e-5);
            for (int t = 0; t < Context; t++)
                Assert.Equal((raw[row][t] - mean) / std, normalized[row * Context + t], 9);
        }
    }

    [Fact]
    public void LagLlama_RefusesNegativeLags()
        => Assert.ThrowsAny<ArgumentException>(() => new LagLlama<double>(Arch(), new LagLlamaOptions<double> { LagIndices = new[] { 1, -1 } }));

    [Fact]
    public void LagLlama_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new LagLlama<double>(Arch(),
        new LagLlamaOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 16, Seed = 1,
        }).Predict);

    [Fact]
    public void TOTEM_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new TOTEM<double>(Arch(),
        new TOTEMOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
            CodebookSize = 16, CodebookDimension = 8, NumCodebooks = 1, Seed = 1,
        }).Predict);

    [Fact]
    public void MGTSD_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new MGTSD<double>(Arch(),
        new MGTSDOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
            DiffusionSteps = 5, Seed = 1,
        }).Predict);

    [Fact]
    public void MOIRAI_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new MOIRAI<double>(Arch(),
        new MOIRAIOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 16, PatchSize = 8, NumMixtures = 2, Seed = 1,
        }).Predict);

    [Fact]
    public void TSDiff_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new TSDiff<double>(Arch(),
        new TSDiffOptions<double>
        {
            SequenceLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumResidualBlocks = 1,
            NumDiffusionSteps = 5, NumSamples = 1, Seed = 1,
        }).Predict);

    [Fact]
    public void TimeDiff_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new TimeDiff<double>(Arch(),
        new TimeDiffOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1,
            DiffusionSteps = 5, Seed = 1,
        }).Predict);

    // #3004 item 5: TimeGrad and DiffusionTS returned both rows, but every row drew from one shared generator, so a
    // row's sampled paths depended on the other rows of the batch.
    [Fact]
    public void TimeGrad_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(new TimeGrad<double>(Arch(),
        new TimeGradOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumRnnLayers = 1,
            NumDiffusionSteps = 5, NumSamples = 4, DenoisingNetworkDim = 8, ResidualLayers = 2, ResidualChannels = 4,
            TimeEmbeddingDim = 8, Seed = 1,
        }).Predict);

    [Fact]
    public void DiffusionTS_BatchedForecast_EqualsEachSeriesAlone() => AssertBatchEqualsRowsAlone(
        new AiDotNet.Finance.Probabilistic.DiffusionTS<double>(Arch(), new DiffusionTSOptions<double>
        {
            SequenceLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumHeads = 2, NumEncoderLayers = 1,
            NumDecoderLayers = 1, NumDiffusionSteps = 5, NumSamples = 4, Seed = 1,
        }).Predict);

    [Fact]
    public void TemporalGCN_SingleNode_BatchedForecastAndTraining_EqualsEachSeriesAlone()
    {
        using var model = new TemporalGCN<double>(Arch(), new TemporalGCNOptions<double>
        {
            SequenceLength = Context, ForecastHorizon = Horizon, NumNodes = 1, NumFeatures = 1,
            HiddenDimension = 8, NumGCNLayers = 1, NumTemporalLayers = 1, DropoutRate = 0, Seed = 1,
        });
        AssertBatchEqualsRowsAlone(model.Predict);

        var targets = new Tensor<double>(new[] { 2, Horizon });
        model.Train(Series(A, B), targets);
        AssertBatchEqualsRowsAlone(model.Predict);
    }

    [Fact]
    public void GraphWaveNet_SingleNode_BatchedForecastAndTraining_EqualsEachSeriesAlone()
    {
        using var model = new GraphWaveNet<double>(Arch(), new GraphWaveNetOptions<double>
        {
            SequenceLength = Context, ForecastHorizon = Horizon, NumNodes = 1, NumFeatures = 1,
            ResidualChannels = 8, DilationChannels = 8, SkipChannels = 8, EndChannels = 8,
            NodeEmbeddingDim = 4, NumBlocks = 1, LayersPerBlock = 1, DiffusionSteps = 1, Seed = 1,
        });
        AssertBatchEqualsRowsAlone(model.Predict);

        var targets = new Tensor<double>(new[] { 2, Horizon });
        model.Train(Series(A, B), targets);
        AssertBatchEqualsRowsAlone(model.Predict);
    }

    [Fact]
    public void RelationalGCN_SingleNode_BatchedForecastAndTraining_EqualsEachSeriesAlone()
    {
        using var model = new RelationalGCN<double>(Arch(), new RelationalGCNOptions<double>
        {
            SequenceLength = Context, ForecastHorizon = Horizon, NumNodes = 1, NumFeatures = 1,
            NumRelations = 2, HiddenDimension = 8, NumLayers = 1, NumBases = 2, DropoutRate = 0, Seed = 1,
        });
        AssertBatchEqualsRowsAlone(model.Predict);

        var targets = new Tensor<double>(new[] { 2, Horizon });
        model.Train(Series(A, B), targets);
        AssertBatchEqualsRowsAlone(model.Predict);
    }

    [Fact]
    public void DCRNN_SingleNode_BatchedForecastAndTraining_EqualsEachSeriesAlone()
    {
        using var model = new DCRNN<double>(Arch(), new DCRNNOptions<double>
        {
            SequenceLength = Context, ForecastHorizon = Horizon, NumNodes = 1, NumFeatures = 1,
            HiddenDimension = 8, NumEncoderLayers = 1, NumDecoderLayers = 1, DiffusionSteps = 1,
            MaxDiffusionStep = 1, NumSamples = 1, Seed = 1,
        });
        AssertBatchEqualsRowsAlone(model.Predict);

        using var built = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .BuildForInference();
        AssertBatchEqualsRowsAlone(built.Predict);

        var targets = new Tensor<double>(new[] { 2, Horizon });
        model.Train(Series(A, B), targets);
        model.Train(Series(A, B), targets);
        AssertBatchEqualsRowsAlone(model.Predict);
    }
}
