using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TSMixer against the official network (google-research/tsmixer, tsmixer_basic: <c>res_block</c>, <c>build_model</c> and
/// <c>RevNorm</c>), written out here in plain loops over the model's own weights.
/// </summary>
public class TSMixerOfficialNetworkTests
{
    private const int Window = 6, Horizon = 2, Features = 3, Wide = 5;

    private static TSMixerOptions<double> Options(bool batchNorm, bool featuresFirst = false) => new()
    {
        SequenceLength = Window, PredictionHorizon = Horizon, NumFeatures = Features, FeedForwardDimension = Wide, NumBlocks = 2,
        Dropout = 0, UseBatchNorm = batchNorm, FeaturesFirst = featuresFirst, Seed = 11,
    };

    private static TSMixer<double> Model(TSMixerOptions<double> options) => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Features, outputSize: Features),
        options);

    private static Tensor<double> Input() =>
        new(Enumerable.Range(0, Window * Features).Select(i => 4 + 3 * Math.Sin(1.7 * i) + i % Features).ToArray(), new[] { 1, Window, Features });

    /// <summary>x W + b over the last axis of [rows, width], with an optional ReLU.</summary>
    private static double[,] Dense(double[,] x, object layer, bool relu)
    {
        var dense = Assert.IsType<DenseLayer<double>>(layer);
        var weights = dense.GetWeights();
        var biases = dense.GetBiases();
        Assert.NotNull(weights);
        Assert.NotNull(biases);
        if (weights is null || biases is null) return x;
        int rows = x.GetLength(0), width = x.GetLength(1), outputs = biases.Length;
        double[] w = weights.ToArray(), bias = biases.ToArray();
        var y = new double[rows, outputs];
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outputs; o++)
            {
                double sum = bias[o];
                for (int i = 0; i < width; i++) sum += x[r, i] * w[i * outputs + o];
                y[r, o] = relu ? Math.Max(0, sum) : sum;
            }

        return y;
    }

    private static double[,] Transpose(double[,] x)
    {
        var y = new double[x.GetLength(1), x.GetLength(0)];
        for (int i = 0; i < x.GetLength(0); i++)
            for (int j = 0; j < x.GetLength(1); j++) y[j, i] = x[i, j];
        return y;
    }

    private static double[,] Add(double[,] a, double[,] b)
    {
        var y = (double[,])a.Clone();
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++) y[i, j] += b[i, j];
        return y;
    }

    /// <summary>
    /// The untrained normalization over the whole [time, features] window: layer normalization with gain 1 and offset 0,
    /// or batch normalization with its initial statistics, mean 0 and variance 1. Epsilon is Keras' 1e-3.
    /// </summary>
    private static double[,] Norm(double[,] x, bool batchNorm)
    {
        double[] values = x.Cast<double>().ToArray();
        double mean = batchNorm ? 0 : values.Average();
        double variance = batchNorm ? 1 : values.Average(v => (v - mean) * (v - mean));
        var y = new double[x.GetLength(0), x.GetLength(1)];
        for (int i = 0; i < y.GetLength(0); i++)
            for (int j = 0; j < y.GetLength(1); j++) y[i, j] = (x[i, j] - mean) / Math.Sqrt(variance + 1e-3);
        return y;
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void Forward_MatchesTheOfficialNetwork(bool batchNorm, bool featuresFirst)
    {
        var model = Model(Options(batchNorm, featuresFirst));
        var input = Input();
        var actual = model.Predict(input).ToArray();
        var layers = model.Layers;
        Assert.Equal(2 * 8 + 1, layers.Count);

        double[] raw = input.ToArray(), mean = new double[Features], deviation = new double[Features];
        var x = new double[Window, Features];
        for (int f = 0; f < Features; f++)
        {
            var column = Enumerable.Range(0, Window).Select(t => raw[t * Features + f]).ToArray();
            mean[f] = column.Average();
            deviation[f] = Math.Sqrt(column.Average(v => (v - mean[f]) * (v - mean[f])) + 1e-5);
            for (int t = 0; t < Window; t++) x[t, f] = (column[t] - mean[f]) / deviation[f];
        }

        for (int block = 0; block < 2; block++)
        {
            int first = 8 * block;
            double[,] Time(double[,] v) => Add(v, Transpose(Dense(Transpose(Norm(v, batchNorm)), layers[first + 1], relu: true)));
            double[,] Feature(double[,] v) => Add(v, Dense(Dense(Norm(v, batchNorm), layers[first + 4], relu: true), layers[first + 6], relu: false));
            x = featuresFirst ? Time(Feature(x)) : Feature(Time(x));
        }

        var expected = Transpose(Dense(Transpose(x), layers[16], relu: false));
        for (int h = 0; h < Horizon; h++)
            for (int f = 0; f < Features; f++)
                Assert.Equal(expected[h, f] * deviation[f] + mean[f], actual[h * Features + f], 9);
    }

    [Fact]
    public void AffineRevIN_AddsAGainAndAnOffsetPerFeature()
    {
        var with = Options(batchNorm: true);
        var without = Options(batchNorm: true);
        without.UseAffineRevIN = false;
        TSMixer<double> a = Model(with), b = Model(without);
        a.Predict(Input());
        b.Predict(Input());

        Assert.Equal(2 * Features, a.GetParameters().Length - b.GetParameters().Length);
    }

    [Theory]
    [InlineData(2048, 3, 2.0, 2048)]   // The official setting wins.
    [InlineData(0, 3, 2.0, 6)]         // 0 hands the width to HiddenDimension x FeedForwardExpansion.
    [InlineData(0, 5, 1.0, 5)]
    public void FeatureMixingWidth_ComesFromTheOfficialOptionUnlessItIsZero(int explicitWidth, int hidden, double expansion, int width)
    {
        var options = Options(batchNorm: true);
        options.FeedForwardDimension = explicitWidth;
        options.HiddenDimension = hidden;
        options.FeedForwardExpansion = expansion;
        var model = Model(options);
        model.Predict(Input());

        Assert.Equal(width, Assert.IsType<DenseLayer<double>>(model.Layers[4]).GetBiases()?.Length);
    }

    [Fact]
    public void Validate_RefusesAWidthBelowOne()
    {
        var options = Options(batchNorm: true);
        Assert.Empty(options.Validate());
        options.FeedForwardDimension = -1;
        Assert.Contains(options.Validate(), e => e.Contains("FeedForwardDimension"));
        options.FeedForwardDimension = 0;
        options.HiddenDimension = 1;
        options.FeedForwardExpansion = 0.5;
        Assert.Contains(options.Validate(), e => e.Contains("HiddenDimension x FeedForwardExpansion"));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_TrainsAndPredicts(bool counts)
    {
        var random = new Random(4);
        double[] Fill(int count) => Enumerable.Range(0, count).Select(_ => (double)random.Next(20)).ToArray();
        var options = Options(batchNorm: true);
        options.UseNegativeBinomialOutput = counts;
        var x = new Tensor<double>(Fill(40 * Window * Features), new[] { 40, Window, Features });
        var y = new Tensor<double>(Fill(40 * Horizon * Features), new[] { 40, Horizon, Features });

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model(options))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        var forecast = result.Predict(x);
        Assert.Equal(new[] { 40, Horizon, Features }, forecast.Shape.ToArray());
        Assert.All(forecast.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }
}
