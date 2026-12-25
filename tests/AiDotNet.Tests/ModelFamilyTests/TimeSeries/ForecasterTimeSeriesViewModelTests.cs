using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

/// <summary>A neural forecaster on a table, through <c>AsTimeSeriesModel()</c>.</summary>
public class ForecasterTimeSeriesViewModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TCN<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 3),
            new TCNOptions<double>
            {
                LookbackWindow = 20, ForecastHorizon = 3, NumChannels = 8, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3,
                LearningRate = 0.01, Epochs = 40, BatchSize = 16,
            }).AsTimeSeriesModel();

    public override ReferenceExemption? ReferenceExemption => new(
        "The view is this library's adapter from a table to a forecast network, so no library implements it; each network is "
        + "checked against its own reference. The adapter's tests check that its parameters are the network's, that it trains "
        + "with the network's own rate, epochs and batches, and that forecasts are mapped back to the scale of the series.",
        typeof(AiDotNetTests.IntegrationTests.Finance.ForecasterTimeSeriesViewTests));
}
