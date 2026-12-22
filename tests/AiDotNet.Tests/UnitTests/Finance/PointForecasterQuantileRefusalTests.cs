using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Finance.Evaluation;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.StateSpace;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Graph;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.Finance;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Forecasters whose published model gives point forecasts only refuse quantile requests instead of returning the point
/// forecast, or a spread made from input noise, under the name of quantiles. MQCNN returns the levels asked for.
/// </summary>
public class PointForecasterQuantileRefusalTests
{
    private static readonly double[] Levels = { 0.1, 0.5, 0.9 };

    public static TheoryData<Type> PointForecasters => new()
    {
        typeof(Autoformer<double>), typeof(Crossformer<double>), typeof(ETSformer<double>), typeof(FEDformer<double>),
        typeof(ITransformer<double>), typeof(Informer<double>), typeof(NonStationaryTransformer<double>), typeof(TimesNet<double>),
        typeof(LSTNet<double>), typeof(NBEATSFinance<double>), typeof(NHiTSFinance<double>), typeof(TCN<double>),
        typeof(S4<double>), typeof(Hippo<double>), typeof(TimeMachine<double>), typeof(Mamba<double>), typeof(Mamba2<double>),
        typeof(RWKVForecaster<double>), typeof(TimeLLM<double>), typeof(UniTS<double>),
        typeof(DCRNN<double>), typeof(GraphWaveNet<double>), typeof(MTGNN<double>), typeof(STGNN<double>),
        typeof(TemporalGCN<double>), typeof(RelationalGCN<double>),
    };

    public static TheoryData<Type> IntervalForecasters => new()
    {
        typeof(S4<double>), typeof(Hippo<double>), typeof(TimeMachine<double>),
        typeof(DCRNN<double>), typeof(GraphWaveNet<double>), typeof(MTGNN<double>), typeof(STGNN<double>),
        typeof(TemporalGCN<double>), typeof(RelationalGCN<double>),
    };

    private static Tensor<double> History()
        => new(Enumerable.Range(0, 32).Select(i => Math.Sin(i / 3.0)).ToArray(), new[] { 1, 32, 1 });

    private static void AssertRefusal(NotSupportedException error)
    {
        Assert.Contains("does not support quantile forecasting", error.Message, StringComparison.Ordinal);
        Assert.Contains("ConformalPrediction", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(PointForecasters))]
    public void Forecast_RefusesQuantiles(Type modelType)
    {
        var model = Assert.IsAssignableFrom<IForecastingModel<double>>(
            FinanceModelTestFactory.CreateNativeModel<double>(modelType));

        AssertRefusal(Assert.Throws<NotSupportedException>(() => model.Forecast(History(), Levels)));
    }

    [Theory]
    [MemberData(nameof(IntervalForecasters))]
    public void ForecastWithIntervals_IsRefused(Type modelType)
    {
        object model = FinanceModelTestFactory.CreateNativeModel<double>(modelType);
        var method = Assert.Single(modelType.GetMethods(), m => m.Name == "ForecastWithIntervals");
        var arguments = method.GetParameters()
            .Select(p => p.ParameterType == typeof(Tensor<double>) ? History() : p.DefaultValue).ToArray();

        var error = Assert.Throws<TargetInvocationException>(() => method.Invoke(model, arguments));
        AssertRefusal(Assert.IsType<NotSupportedException>(error.InnerException));
    }

    [Fact]
    public void GiftEval_ScoresAPointForecasterOnMaseOnly()
    {
        var series = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 5.0, 2.0 }, new[] { 8 });
        int quantileCalls = 0;
        var model = new Mock<ITimeSeriesFoundationModel<double>>();
        model.Setup(m => m.Forecast(It.IsAny<Tensor<double>>(), It.IsAny<double[]?>()))
            .Returns((Tensor<double> _, double[]? quantiles) =>
            {
                if (quantiles is null) return new Tensor<double>(new[] { 4.0, 2.0 }, new[] { 2 });
                quantileCalls++;
                throw new NotSupportedException("does not support quantile forecasting");
            });

        var results = new GIFTEvalBenchmark<double>().RunBenchmark(
            model.Object, new[] { series, series }, new[] { 6, 6 }, new[] { 1, 1 }, Levels);

        // Errors 1 and 0 (mean 0.5) over the context's mean absolute first difference (1 + 1 + 1 + 1 + 1) / 5 = 1.
        Assert.Equal(0.5, results["MASE"], 12);
        Assert.True(double.IsNaN(results["CRPS"]));
        Assert.Equal(0.0, results["NumCRPSEvaluated"]);
        Assert.Equal(1, quantileCalls);
    }

    [Fact]
    public void GiftEval_DoesNotHideOtherErrors()
    {
        var series = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 5.0, 2.0 }, new[] { 8 });
        var model = new Mock<ITimeSeriesFoundationModel<double>>();
        model.Setup(m => m.Forecast(It.IsAny<Tensor<double>>(), It.IsAny<double[]?>()))
            .Returns((Tensor<double> _, double[]? quantiles) => quantiles is null
                ? new Tensor<double>(new[] { 4.0, 2.0 }, new[] { 2 })
                : throw new InvalidOperationException("broken model"));

        Assert.Throws<InvalidOperationException>(() => new GIFTEvalBenchmark<double>().RunBenchmark(
            model.Object, new[] { series }, new[] { 6 }, new[] { 1 }, Levels));
    }

    private static MQCNN<double> Mqcnn() => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 2 * 3),
        new MQCNNOptions<double>
        {
            Seed = 7, LookbackWindow = 8, ForecastHorizon = 2, Quantiles = new[] { 0.1, 0.5, 0.9 },
            EncoderChannels = 4, DecoderChannels = 4, NumEncoderLayers = 1, NumDecoderLayers = 1, DropoutRate = 0.0,
        });

    [Fact]
    public void Mqcnn_ReturnsTheRequestedLevelsInTheRequestedOrder()
    {
        var model = Mqcnn();
        var history = new Tensor<double>(Enumerable.Range(0, 16).Select(i => Math.Cos(i)).ToArray(), new[] { 2, 8, 1 });

        var all = model.Forecast(history, null).ToArray();                    // [2 rows, 2 steps x 3 levels]
        var picked = model.Forecast(history, new[] { 0.9, 0.1 });

        Assert.Equal(12, all.Length);
        Assert.Equal(new[] { 2, 4 }, picked.Shape.ToArray());
        Assert.Equal(
            new[] { all[2], all[0], all[5], all[3], all[8], all[6], all[11], all[9] }, picked.ToArray());
    }

    [Fact]
    public void Mqcnn_RefusesALevelItWasNotTrainedOn()
    {
        var history = new Tensor<double>(new double[8], new[] { 1, 8, 1 });

        Assert.Throws<ArgumentException>(() => Mqcnn().Forecast(history, new[] { 0.25 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Mqcnn().Forecast(history, new[] { 1.5 }));
    }
}
