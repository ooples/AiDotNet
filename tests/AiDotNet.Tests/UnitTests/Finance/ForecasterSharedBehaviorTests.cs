using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.StateSpace;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.Finance;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The contracts every forecaster shares: Evaluate runs the model and scores its forecast, AutoregressiveForecast returns
/// exactly the requested steps for every row of a batch, the training options reach the optimizer and the loss, and
/// custom layers run.
/// </summary>
public class ForecasterSharedBehaviorTests
{
    private const int Batch = 2;

    private static readonly Type[] PointForecasters =
    {
        typeof(Informer<double>), typeof(Autoformer<double>), typeof(FEDformer<double>), typeof(ITransformer<double>),
        typeof(TimesNet<double>), typeof(Crossformer<double>), typeof(ETSformer<double>),
        typeof(NonStationaryTransformer<double>), typeof(TCN<double>), typeof(LSTNet<double>), typeof(NBEATSFinance<double>),
        typeof(NHiTSFinance<double>), typeof(DeepFactor<double>), typeof(Mamba<double>), typeof(Mamba2<double>),
        typeof(RWKVForecaster<double>), typeof(S4<double>), typeof(Hippo<double>), typeof(TimeMachine<double>),
    };

    public static IEnumerable<object[]> PointForecasterTypes() => PointForecasters.Select(t => new object[] { t });

    /// <summary>DeepFactor trains on its likelihood, so no loss option applies to it.</summary>
    public static IEnumerable<object[]> ConfigurableLossTypes()
        => PointForecasters.Where(t => t != typeof(DeepFactor<double>)).Select(t => new object[] { t });

    /// <summary>The reference trainers that never clip: no <c>clip_grad</c> call and no gradient_clip_val in their repositories.</summary>
    public static IEnumerable<object[]> UnclippedTypes() => new[]
    {
        typeof(Informer<double>), typeof(Autoformer<double>), typeof(FEDformer<double>), typeof(ITransformer<double>),
        typeof(TimesNet<double>), typeof(Crossformer<double>), typeof(NonStationaryTransformer<double>),
        typeof(NHiTSFinance<double>), typeof(S4<double>), typeof(Hippo<double>), typeof(TimeMachine<double>),
    }.Select(t => new object[] { t });

    private static ForecastingModelBase<double> Create(Type type, Action<object>? configure = null)
    {
        var model = Assert.IsAssignableFrom<ForecastingModelBase<double>>(
            FinanceModelTestFactory.CreateNativeModel<double>(type, options =>
            {
                Set(options, "Seed", 5);
                configure?.Invoke(options);
            }));
        model.SetTrainingMode(false);
        return model;
    }

    private static void Set(object options, string property, object? value)
        => options.GetType().GetProperty(property)?.SetValue(options, value);

    private static Tensor<double> Windows(ForecastingModelBase<double> model, int batch = Batch)
    {
        int steps = model.SequenceLength, features = Math.Max(1, model.NumFeatures);
        var x = new Tensor<double>(new[] { batch, steps, features });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < steps; t++)
                for (int f = 0; f < features; f++)
                    x[b, t, f] = Math.Sin(0.7 * t + 0.4 * f + 1.3 * b) + 0.1 * (b + 1) * t;
        return x;
    }

    private static Tensor<double> Row(Tensor<double> x, int row)
    {
        var result = new Tensor<double>(new[] { 1, x.Shape[1], x.Shape[2] });
        for (int t = 0; t < x.Shape[1]; t++)
            for (int f = 0; f < x.Shape[2]; f++)
                result[0, t, f] = x[row, t, f];
        return result;
    }

    private static void AssertClose(IReadOnlyList<double> expected, IReadOnlyList<double> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(expected[i])),
                $"[{i}] expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(PointForecasterTypes))]
    public void Evaluate_RunsTheModelAndScoresItsForecast(Type type)
    {
        using var model = Create(type);
        var x = Windows(model);
        var forecast = model.Forecast(x).ToArray();
        var targets = forecast.Select((v, i) => v + 0.5 * Math.Cos(i)).ToArray();
        double mse = forecast.Zip(targets, (p, y) => (p - y) * (p - y)).Average();
        double mae = forecast.Zip(targets, (p, y) => Math.Abs(p - y)).Average();

        var metrics = model.Evaluate(x, new Tensor<double>(targets, new[] { targets.Length }));

        Assert.Equal(mse, metrics["MSE"], 9);
        Assert.Equal(mae, metrics["MAE"], 9);
        Assert.Equal(Math.Sqrt(mse), metrics["RMSE"], 9);
    }

    [Theory]
    [MemberData(nameof(PointForecasterTypes))]
    public void Evaluate_RejectsTargetsThatDoNotMatchTheForecast(Type type)
    {
        using var model = Create(type);
        var x = Windows(model);
        int count = model.Forecast(x).Length;

        Assert.Throws<ArgumentException>(() => model.Evaluate(x, new Tensor<double>(new[] { count - 1 })));
        Assert.Throws<ArgumentException>(() => model.Evaluate(x, new Tensor<double>(new[] { count + 1 })));
    }

    [Theory]
    [MemberData(nameof(PointForecasterTypes))]
    public void AutoregressiveForecast_ReturnsTheRequestedStepsForEveryRow(Type type)
    {
        using var model = Create(type);
        var x = Windows(model);
        int horizon = model.PredictionHorizon, features = x.Shape[2], length = x.Shape[1];
        var first = model.Forecast(x).ToArray();
        int outputs = first.Length / (Batch * horizon);

        // Fewer steps than one horizon: the head of one forecast.
        var one = model.AutoregressiveForecast(x, 1);
        Assert.Equal(new[] { Batch, 1, outputs }, one.Shape.ToArray());
        for (int b = 0; b < Batch; b++)
            for (int f = 0; f < outputs; f++)
                Assert.Equal(first[b * horizon * outputs + f], one[b, 0, f], 9);

        if (outputs != features)
        {
            var error = Assert.Throws<NotSupportedException>(() => model.AutoregressiveForecast(x, horizon + 1));
            Assert.Contains("cannot fill the next input window", error.Message);
            return;
        }

        // One step more: the window slides over the first forecast, row by row.
        var next = new Tensor<double>(new[] { Batch, length, features });
        for (int b = 0; b < Batch; b++)
            for (int t = 0; t < length; t++)
                for (int f = 0; f < features; f++)
                {
                    int source = t + horizon;
                    next[b, t, f] = source < length
                        ? x[b, source, f]
                        : first[(b * horizon + source - length) * features + f];
                }

        var second = model.Forecast(next).ToArray();
        var rolled = model.AutoregressiveForecast(x, horizon + 1);
        Assert.Equal(new[] { Batch, horizon + 1, features }, rolled.Shape.ToArray());
        for (int b = 0; b < Batch; b++)
        {
            for (int t = 0; t < horizon; t++)
                for (int f = 0; f < features; f++)
                    Assert.Equal(first[(b * horizon + t) * features + f], rolled[b, t, f], 9);
            for (int f = 0; f < features; f++)
                Assert.Equal(second[b * horizon * features + f], rolled[b, horizon, f], 9);
        }
    }

    [Theory]
    [MemberData(nameof(PointForecasterTypes))]
    public void AutoregressiveForecast_RowsDoNotDependOnEachOther(Type type)
    {
        using var model = Create(type);
        var x = Windows(model);
        var forecast = model.AutoregressiveForecast(x, 2);
        for (int b = 0; b < Batch; b++)
        {
            var alone = model.AutoregressiveForecast(Row(x, b), 2);
            AssertClose(alone.ToArray(), Row(forecast, b).ToArray());
        }
    }

    [Fact]
    public void AutoregressiveForecast_RejectsInvalidArguments()
    {
        using var model = Create(typeof(TCN<double>));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.AutoregressiveForecast(Windows(model), 0));
        Assert.Throws<ArgumentException>(() => model.AutoregressiveForecast(new Tensor<double>(new[] { 1, 2, 3, 4 }), 1));
    }

    [Fact]
    public void AutoregressiveForecast_HorizonLongerThanTheWindow_FeedsBackTheNewestPredictions()
    {
        using var model = Create(typeof(LSTNet<double>), o =>
        {
            Set(o, "ForecastHorizon", 11);
            Set(o, "ConvolutionKernelSize", 3);
            Set(o, "SkipPeriod", 2);
        });
        var x = Windows(model);
        int length = x.Shape[1], features = x.Shape[2];
        Assert.Equal(11, model.PredictionHorizon);
        var first = model.Forecast(x).ToArray();
        if (first.Length != Batch * 11 * features) throw new InvalidOperationException("LSTNet forecasts every series.");
        var next = new Tensor<double>(new[] { Batch, length, features });
        for (int b = 0; b < Batch; b++)
            for (int t = 0; t < length; t++)
                for (int f = 0; f < features; f++)
                    next[b, t, f] = first[(b * 11 + 11 - length + t) * features + f];
        var second = model.Forecast(next).ToArray();

        var rolled = model.AutoregressiveForecast(x, 12);

        for (int b = 0; b < Batch; b++)
            for (int f = 0; f < features; f++)
                Assert.Equal(second[b * 11 * features + f], rolled[b, 11, f], 9);
    }

    [Fact]
    public void Mqcnn_EvaluateAndAutoregressiveForecast_CoverEveryRowOfABatch()
    {
        using var model = Assert.IsType<MQCNN<double>>(Create(typeof(MQCNN<double>)));
        var x = Windows(model);
        int horizon = model.PredictionHorizon;
        int levels = model.Quantiles.Length;
        int median = Enumerable.Range(0, levels).OrderBy(q => Math.Abs(model.Quantiles[q] - 0.5)).First();
        var forecast = model.Forecast(x).ToArray();
        Assert.Equal(Batch * horizon * levels, forecast.Length);

        var rolled = model.AutoregressiveForecast(x, horizon);
        Assert.Equal(new[] { Batch, horizon, levels }, rolled.Shape.ToArray());
        AssertClose(forecast, rolled.ToArray());

        var targets = Enumerable.Range(0, Batch * horizon).Select(i => 0.3 * i - 1.0).ToArray();
        double mse = targets.Select((y, i) => Math.Pow(forecast[i * levels + median] - y, 2)).Average();
        var metrics = model.Evaluate(x, new Tensor<double>(targets, new[] { Batch, horizon }));
        Assert.Equal(mse, metrics["MSE"], 9);
        Assert.Throws<ArgumentException>(() => model.Evaluate(x, new Tensor<double>(new[] { horizon })));
    }

    [Theory]
    [MemberData(nameof(UnclippedTypes))]
    public void DefaultTraining_DoesNotClip_WhereTheReferenceTrainerDoesNot(Type type)
    {
        using var model = Create(type);
        Assert.Equal(0.0, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(
            model.TrainingOptimizer, model.EffectiveMaxGradNormValue));
    }

    [Fact]
    public void LstNet_ClipsAtTheReferenceBound()
    {
        // laiguokun/LSTNet main.py: --clip, default 10.
        using var model = Create(typeof(LSTNet<double>));
        Assert.Equal(10.0, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(
            model.TrainingOptimizer, model.EffectiveMaxGradNormValue));
    }

    [Theory]
    [InlineData(typeof(Informer<double>))]
    [InlineData(typeof(Autoformer<double>))]
    [InlineData(typeof(TCN<double>))]
    [InlineData(typeof(LSTNet<double>))]
    [InlineData(typeof(NBEATSFinance<double>))]
    [InlineData(typeof(NHiTSFinance<double>))]
    public void EpochsAndBatchSize_ReachTheOptimizer(Type type)
    {
        using var model = Create(type, o =>
        {
            Set(o, "Epochs", 7);
            Set(o, "BatchSize", 5);
        });
        var optimizer = model.TrainingOptimizer ?? throw new InvalidOperationException("No training optimizer.");
        var options = Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.Equal(7, options.MaxIterations);
        Assert.Equal(5, options.BatchSize);
    }

    [Theory]
    [MemberData(nameof(ConfigurableLossTypes))]
    public void LossFunctionOption_IsTheTrainingLoss(Type type)
    {
        var loss = new MeanAbsoluteErrorLoss<double>();
        using var model = Create(type, o => Set(o, "LossFunction", loss));
        Assert.Same(loss, model.DefaultLossFunction);
    }

    public static IEnumerable<object[]> CustomLayerModels()
    {
        var tcn = new TCNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, NumChannels = 4, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3,
        };
        yield return new object[]
        {
            "TCN",
            new Func<List<ILayer<double>>?, ForecastingModelBase<double>>(l => new TCN<double>(Architecture(l), tcn)),
            new Func<List<ILayer<double>>>(() => LayerHelper<double>.CreateDefaultTCNLayers(8, 3, 1, 4, 2, 2, 0.0, true).ToList()),
        };
        var lstNet = new LSTNetOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, ConvolutionFilters = 5, ConvolutionKernelSize = 3, HiddenRecurrentSize = 4,
            HiddenSkipSize = 2, SkipPeriod = 2, AutoregressiveWindow = 4, DropoutRate = 0, Seed = 3,
        };
        yield return new object[]
        {
            "LSTNet",
            new Func<List<ILayer<double>>?, ForecastingModelBase<double>>(l => new LSTNet<double>(Architecture(l), lstNet)),
            new Func<List<ILayer<double>>>(() => LayerHelper<double>.CreateDefaultLSTNetLayers(8, 3, 1, 5, 3, 4, 2, 2, 0.0).ToList()),
        };
        var crossformer = new CrossformerOptions<double>
        {
            SequenceLength = 8, PredictionHorizon = 4, NumFeatures = 1, SegmentLength = 4, ModelDimension = 8, NumHeads = 2,
            NumLayers = 1, Dropout = 0, AttentionDropout = 0, Seed = 3,
        };
        yield return new object[]
        {
            "Crossformer",
            new Func<List<ILayer<double>>?, ForecastingModelBase<double>>(l => new Crossformer<double>(Architecture(l, 4), crossformer)),
            new Func<List<ILayer<double>>>(() => LayerHelper<double>.CreateDefaultCrossformerLayers(8, 4, 1, 4, 8, 2, 1, 0.0).ToList()),
        };
    }

    private static NeuralNetworkArchitecture<double> Architecture(List<ILayer<double>>? layers, int horizon = 3)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: horizon, layers: layers);

    [Theory]
    [MemberData(nameof(CustomLayerModels))]
    public void CustomArchitectureLayers_AreRun(string name, Func<List<ILayer<double>>?, ForecastingModelBase<double>> create,
        Func<List<ILayer<double>>> layers)
    {
        using var standard = create(null);
        using var custom = create(layers());
        standard.SetTrainingMode(false);
        custom.SetTrainingMode(false);
        var x = Windows(standard);
        standard.Predict(x);
        custom.Predict(x);
        Assert.True(standard.GetParameterCount() == custom.GetParameterCount(), $"{name}: different parameter counts");

        custom.SetParameters(standard.GetParameters());

        AssertClose(standard.Predict(x).ToArray(), custom.Predict(x).ToArray());
    }

    [Fact]
    public void CustomArchitectureLayers_ThatFitNoRole_AreRejected()
    {
        var layers = LayerHelper<double>.CreateDefaultTCNLayers(8, 3, 1, 4, 2, 3, 0.0, true).ToList();
        var options = new TCNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, NumChannels = 4, KernelSize = 2, NumLayers = 2, DropoutRate = 0,
        };
        var error = Assert.ThrowsAny<ArgumentException>(() => new TCN<double>(Architecture(layers), options));
        Assert.Contains("NumLayers = 2", error.Message);
    }
}
