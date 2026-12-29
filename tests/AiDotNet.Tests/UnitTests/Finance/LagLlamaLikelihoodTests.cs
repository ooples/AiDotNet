using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using Result = AiDotNet.Models.Results.AiModelResult<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.Finance;

public sealed class LagLlamaLikelihoodTests
{
    private const string Recipe = """
                model:
                  type: LagLlama
                  inputHeight: 12
                  inputWidth: 1
                  outputSize: 1
                  options:
                    seed: 401
                    contextLength: 12
                    forecastHorizon: 1
                    hiddenDimension: 32
                    numLayers: 1
                    numHeads: 4
                    intermediateSize: 64
                    lagIndices: [1, 2, 3, 12]
                    dropoutRate: 0
                optimizer:
                  type: Adam
                  options:
                    initialLearningRate: 0.0001
                    useAdaptiveBetas: false
                    maxIterations: 2
                    batchSize: 1
                    seed: 401
                """;

    private static async Task<Result> Fit(bool usePointLoss = false)
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, Recipe);
            var builder = new Builder(path);
            if (usePointLoss) builder.ConfigureLossFunction(new MeanSquaredErrorLoss<double>());
            var windows = new Tensor<double>([8, 12, 1], new Vector<double>(
                Enumerable.Range(0, 8).SelectMany(row => Enumerable.Range(row, 12).Select(i => Math.Sin(i * .3))).ToArray()));
            var targets = new Tensor<double>([8, 1], new Vector<double>(
                Enumerable.Range(12, 8).Select(i => Math.Sin(i * .3)).ToArray()));
            return await builder.BuildAsync(windows, targets, CancellationToken.None);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static Tensor<double> Input() => new([1, 12, 1],
        new Vector<double>(Enumerable.Range(0, 12).Select(i => i % 2 == 0 ? 0.0 : 2.0).ToArray()));

    private static Tensor<double> Target() => new([1, 1], new Vector<double>(new[] { 3.25 }));

    [Fact]
    public void TensorMedianSharesTheSelectedSinglePrecisionPointRoute()
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, Recipe);
            using var model = new AiModelBuilder<float, Tensor<float>, Tensor<float>>(path).BuildForInference();
            var history = new Vector<float>(Enumerable.Range(12, 12).Select(i => (float)Math.Sin(.3 * i)).ToArray());
            var point = model.Predict(new Tensor<float>([1, 12, 1], history)).GetFlat(0);
            var quantiles = model.ForecastQuantiles(history, 1, [0.9, 0.5, 0.1]);
            Assert.Equal(point, quantiles[0, 1]);
            Assert.True(quantiles[0, 0] > point && point > quantiles[0, 2]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task TrainedTensorQuantilesKeepTheRequestedOrderAndAvailableLagHistory()
    {
        using var result = await Fit();
        using var clone = Assert.IsType<Result>(result.Clone());
        using var restored = new Builder().DeserializeModel(result.Serialize());
        var values = Enumerable.Range(0, 18).Select(i => Math.Sin(i * 0.4)).ToArray();
        var history = new Vector<double>(values);
        var window = new Tensor<double>([1, values.Length, 1], history);
        var levels = new[] { 0.975, 0.5, 0.025, 0.5 };
        var median = result.Predict(window).GetFlat(0);
        var expected = result.ForecastQuantiles(history, 1, levels);
        Assert.Equal(1, expected.Rows);
        Assert.Equal(4, expected.Columns);
        Assert.Equal(median, expected[0, 1]);
        Assert.Equal(median, expected[0, 3]);
        Assert.True(expected[0, 2] < median && median < expected[0, 0]);
        var sampling = new ForecastSamplingOptions { Seed = 12, Samples = 8, MaxPathsPerBatch = 4 };
        var paths = result.ForecastQuantiles(history, 2, levels, sampling);
        Assert.Equal(2, paths.Rows);
        Assert.True(paths[1, 2] <= paths[1, 1] && paths[1, 1] <= paths[1, 0]);
        foreach (var model in new[] { result, clone, restored })
        {
            var defaults = model.ForecastQuantiles(history, 1);
            Assert.Equal(9, defaults.Columns);
            Assert.Equal(median, defaults[0, 4]);
            var replay = model.ForecastQuantiles(history, 2, levels, sampling);
            for (int i = 0; i < levels.Length; i++)
            {
                Assert.Equal(expected[0, i], replay[0, i]);
                Assert.Equal(paths[1, i], replay[1, i]);
            }
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => result.ForecastQuantiles(history, 1, [double.NaN]));
        Assert.Throws<ArgumentOutOfRangeException>(() => result.ForecastQuantiles(history, 0));
        Assert.Throws<ArgumentException>(() => result.ForecastQuantiles(new Vector<double>(11), 1));
        Assert.Throws<NotSupportedException>(() => result.ForecastQuantiles(history, 1, exogenousVariables: new Matrix<double>(1, 1)));
    }

    // 65-digit mpmath loggamma and numerical differentiation on a scalar Student-t
    // density. Window mean 1 and std sqrt(1+1e-5), raw biases (0.4, -0.3, dfLogit).
    [Theory]
    [InlineData(1.5, 3.6597154288474156, -1.9073856501505401, -1.9411424965317077, 0.16345538253420622)]
    [InlineData(110, 5.687276905503814, -5.524375836511255, -7.077869544593548, 0.001753602796711653)]
    public async Task ObjectiveAndOutputGradientsAgreeWithScalarDensity(
        double dfLogit, double loss, double location, double scale, double degrees)
    {
        using var fitted = await Fit();
        var parameters = fitted.GetParameters().ToArray();
        Array.Clear(parameters, parameters.Length - 33 * 3, 33 * 3);
        parameters[^3] = 0.4;
        parameters[^2] = -0.3;
        parameters[^1] = dfLogit;
        using var result = Assert.IsType<Result>(fitted.WithParameters(new Vector<double>(parameters)));
        var scoring = Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.Model);
        Assert.Equal(loss, scoring.EvaluateTrainingObjective(Input(), Target()), 10);
        var gradient = result.ComputeGradients(Input(), Target()).ToArray();
        Assert.Equal(location, gradient[^3], 9);
        Assert.Equal(scale, gradient[^2], 9);
        Assert.Equal(degrees, gradient[^1], 9);
        var mse = result.ComputeGradients(Input(), Target(), new MeanSquaredErrorLoss<double>()).ToArray();
        Assert.Equal(0, mse[^2]);
        Assert.Equal(0, mse[^1]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ExplicitPointLossAndDistributionFitSurviveCloneAndReload(bool point)
    {
        using var result = await Fit(point);
        using var cloned = Assert.IsType<Result>(result.Clone());
        using var loaded = new Builder().DeserializeModel(result.Serialize());
        var prediction = result.Predict(Input()).ToArray();
        foreach (var model in new[] { result, cloned, loaded })
        {
            Assert.Equal(prediction, model.Predict(Input()).ToArray());
            var gradient = model.ComputeGradients(Input(), Target()).ToArray();
            Assert.All(gradient, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
            Assert.NotEqual(0, gradient[^3]);
            Assert.Equal(point, gradient[^2] == 0);
            Assert.Equal(point, gradient[^1] == 0);
        }
    }
}
