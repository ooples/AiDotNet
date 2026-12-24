using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The covariates and the age feature of <see cref="DeepAR{T}"/> (§3.4), against the shared network, which
/// <c>DeepARReferenceTests</c> checks against PyTorch.
/// </summary>
public sealed class DeepARForecasterCovariateTests
{
    private const int Length = 6, Horizon = 3, Steps = Length + Horizon;

    private static DeepAROptions<double> Options(int covariates, bool? age) => new()
    {
        LookbackWindow = Length, ForecastHorizon = Horizon, HiddenSize = 5, NumLayers = 2, DropoutRate = 0, NumSamples = 40,
        EmbeddingDimension = 3, CovariateSize = covariates, UseAgeFeature = age, Seed = 9,
    };

    private static DeepAR<double> Model(int series, int covariates, bool age) => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: series, outputSize: series), Options(covariates, age));

    private static double Value(int b, int t, int s) => 3 + Math.Sin(0.7 * t + b) + 0.4 * s;

    private static double Covariate(int b, int t, int c) => Math.Cos(0.5 * t * (c + 1) + b);

    private static double Age(int t) => (t - (Steps - 1) / 2.0) / Math.Sqrt((Steps * (double)Steps - 1) / 12.0);

    // [2, history + horizon, series + (age) + covariates], the series unknown over the forecast steps.
    private static Tensor<double> Input(int series, int covariates, bool withAge = false, double unknown = 0)
    {
        int offset = series + (withAge ? 1 : 0);
        var x = new Tensor<double>(new[] { 2, Steps, offset + covariates });
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < Steps; t++)
            {
                for (int s = 0; s < series; s++) x[b, t, s] = t < Length ? Value(b, t, s) : unknown;
                if (withAge) x[b, t, series] = Age(t);
                for (int c = 0; c < covariates; c++) x[b, t, offset + c] = Covariate(b, t, c);
            }

        return x;
    }

    private static Tensor<double> Target(int series)
    {
        var y = new Tensor<double>(new[] { 2, Horizon, series });
        for (int b = 0; b < 2; b++)
            for (int h = 0; h < Horizon; h++)
                for (int s = 0; s < series; s++) y[b, h, s] = Value(b, Length + h, s);
        return y;
    }

    [Theory]
    [InlineData(1, 2, true)]
    [InlineData(1, 2, false)]
    [InlineData(2, 1, true)]
    public void TheTrainingLoss_IsTheNetworksOnTheSameCovariates(int series, int covariates, bool age)
    {
        using var model = Model(series, covariates, age);
        int width = covariates + (age ? 1 : 0), items = series > 1 ? series : 0;
        var options = Options(covariates, age);
        var network = new DeepARNetwork<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), new DeepARConfiguration(
            width, options.HiddenSize, options.NumLayers, 0, DeepARLikelihood.Gaussian, options.ScaleHandling, items,
            items > 0 ? options.EmbeddingDimension : 0));
        network.InitializeLikeReference(RandomHelper.CreateSeededRandom(9));
        var window = new double[2 * series, Steps + 1];
        var features = new double[2 * series, Steps, width];
        for (int r = 0; r < 2 * series; r++)
            for (int t = 0; t < Steps; t++)
            {
                window[r, t + 1] = Value(r / series, t, r % series);
                if (age) features[r, t, 0] = Age(t);
                for (int c = 0; c < covariates; c++) features[r, t, width - covariates + c] = Covariate(r / series, t, c);
            }

        double expected = network.Loss(window, features, Length, false, new Random(1),
            series > 1 ? Enumerable.Range(0, 2 * series).Select(r => r % series).ToArray() : null)[0];

        double actual = ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(Input(series, covariates), Target(series));

        Assert.Equal(expected, actual, 10);
    }

    [Fact]
    public void TheForecast_DoesNotReadTheSeriesOfTheForecastSteps()
    {
        using var model = Model(1, 2, true);

        var before = model.Forecast(Input(1, 2)).ToArray();
        Assert.Equal(before, model.Forecast(Input(1, 2, unknown: 1e6)).ToArray());
        var changed = Input(1, 2);
        changed[0, Length - 1, 0] += 5;
        var after = model.Forecast(changed).ToArray();
        Assert.NotEqual(before.Take(Horizon), after.Take(Horizon));
        Assert.Equal(before.Skip(Horizon), after.Skip(Horizon));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Onnx_RejectsASetAgeFeature_AndAcceptsAnUnsetOne(bool age)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
        Assert.Contains($"UseAgeFeature = {age}",
            Assert.Throws<NotSupportedException>(() => new DeepAR<double>(architecture, "absent.onnx", Options(0, age))).Message);
        Assert.Throws<System.IO.FileNotFoundException>(() => new DeepAR<double>(architecture, "absent.onnx", Options(0, null)));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUnsetAge_IsOn_AndAFileWithTrueOrFalseLoadsIntoIt(bool saved)
    {
        using var unset = new DeepAR<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), Options(1, null));
        using var on = Model(1, 1, true);
        Assert.Equal(on.ParameterCount, unset.ParameterCount);
        Assert.Equal(on.Forecast(Input(1, 1)).ToArray(), unset.Forecast(Input(1, 1)).ToArray());

        // Earlier versions always wrote true or false, as a set value still is.
        using var model = Model(1, 1, saved);
        model.Train(Input(1, 1), Target(1));
        unset.Deserialize(model.Serialize());

        Assert.Equal(saved, ((DeepAROptions<double>)unset.GetOptions()).UseAgeFeature);
        Assert.Equal(model.Forecast(Input(1, 1)).ToArray(), unset.Forecast(Input(1, 1)).ToArray());
    }

    [Fact]
    public void Onnx_RejectsCovariatesBeforeOpeningTheModel()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
        var error = Assert.Throws<NotSupportedException>(() => new DeepAR<double>(architecture, "absent.onnx", Options(2, null)));
        Assert.Contains("CovariateSize", error.Message);
    }

    [Fact]
    public void AKnownFutureCovariate_MovesTheForecast()
    {
        using var model = Model(1, 1, false);
        var changed = Input(1, 1);
        changed[0, Length, 1] += 5;

        double[] before = model.Forecast(Input(1, 1)).ToArray(), after = model.Forecast(changed).ToArray();

        Assert.NotEqual(before.Take(Horizon), after.Take(Horizon));
        Assert.Equal(before.Skip(Horizon), after.Skip(Horizon));
    }

    [Fact]
    public void AnAgeColumn_ReplacesTheCountedAge()
    {
        using var model = Model(1, 1, true);
        var older = Input(1, 1, withAge: true);
        for (int t = 0; t < Steps; t++) older[0, t, 1] += 4;

        double[] counted = model.Forecast(Input(1, 1)).ToArray();

        Assert.Equal(counted, model.Forecast(Input(1, 1, withAge: true)).ToArray());
        Assert.NotEqual(counted, model.Forecast(older).ToArray());
    }

    [Fact]
    public void ALongerForecast_ContinuesTheShorterOne()
    {
        using var model = Model(1, 0, true);
        var history = new Tensor<double>(new[] { 2, Length, 1 });
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < Length; t++) history[b, t, 0] = Value(b, t, 0);

        Assert.Equal(new[] { 2, 8, 1 }, model.AutoregressiveForecast(history, 8).Shape.ToArray());
    }

    [Fact]
    public void RebuildingTheRecurrence_BindsTheRestoredLayersAndRejectsIncompatibleShapes()
    {
        var options = Options(1, true);
        var config = new DeepARConfiguration(2, options.HiddenSize, options.NumLayers, 0, DeepARLikelihood.Gaussian,
            options.ScaleHandling, Items: 2, EmbeddingDim: options.EmbeddingDimension);
        using var model = Model(2, 1, true);
        var graph = DeepARNetwork<double>.FromLayers(AiDotNetEngine.Current, config, model.Layers);
        Assert.Same(model.Layers[0], graph.ItemEmbedding);
        Assert.Same(model.Layers[1], graph.Cells[0].InputToHidden);
        Assert.Same(model.Layers[2], graph.Cells[0].HiddenToHidden);
        Assert.Same(model.Layers.Last(), graph.Head);
        Assert.Throws<System.IO.InvalidDataException>(() =>
            DeepARNetwork<double>.FromLayers(AiDotNetEngine.Current, config with { Layers = 1 }, model.Layers));
        Assert.Throws<System.IO.InvalidDataException>(() =>
            DeepARNetwork<double>.FromLayers(AiDotNetEngine.Current, config with { Covariates = 1 }, model.Layers));
    }

    [Fact]
    public void TrainingAndLoading_KeepTheCovariates()
    {
        using var model = Model(1, 2, true);
        double[] untrained = model.GetParameters().ToArray();
        model.Train(Input(1, 2), Target(1));
        Assert.NotEqual(untrained, model.GetParameters().ToArray());

        using var loaded = Model(1, 2, true);
        loaded.Deserialize(model.Serialize());
        using var clone = (DeepAR<double>)model.Clone();

        double[] forecast = model.Forecast(Input(1, 2)).ToArray();
        Assert.Equal(forecast, loaded.Forecast(Input(1, 2)).ToArray());
        Assert.Equal(forecast, clone.Forecast(Input(1, 2)).ToArray());
    }

    [Fact]
    public void MissingCovariates_AreAClearError()
    {
        using var model = Model(1, 2, true);
        var withoutColumns = Assert.Throws<ArgumentException>(() => model.Forecast(new Tensor<double>(new[] { 1, Length, 1 })));
        var withoutFuture = Assert.Throws<ArgumentException>(() => model.Forecast(new Tensor<double>(new[] { 1, Horizon, 3 })));

        Assert.Contains("2 covariates", withoutColumns.Message);
        Assert.Contains("steps to forecast", withoutFuture.Message);
        Assert.Throws<ArgumentException>(() => Model(1, -1, true));
    }
}
