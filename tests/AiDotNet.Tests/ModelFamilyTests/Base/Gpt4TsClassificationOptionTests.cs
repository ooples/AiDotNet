using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

public class Gpt4TsClassificationOptionTests
{
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void ClassCountProbeTrainsTheRequestedHeadThroughTheBuilder(int classes)
    {
        const int context = 16;
        var options = new GPT4TSOptions<double>
        {
            ContextLength = context, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8,
            NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3, NumFeatures = 1,
        };
        ForecasterOptionFixture.PrepareOptions(options, nameof(options.ForecastHorizon));
        Assert.Equal(TimeSeriesFoundationModelTask.Forecasting, options.Task);
        Assert.Null(options.NumClasses);

        ForecasterOptionFixture.PrepareOptions(options, nameof(options.NumClasses));
        Assert.Equal(TimeSeriesFoundationModelTask.Classification, options.Task);
        Assert.Equal(2, options.NumClasses);
        options.NumClasses = classes;
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: context);
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new GPT4TS<double>(architecture, options))
            .BuildForInference();

        var input = new Tensor<double>(new[] { 3, context, 1 });
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(0.4 * i);
        var target = new Tensor<double>(new[] { 3, classes });
        for (int row = 0; row < 3; row++) target[row, row % classes] = 1;

        var before = result.Predict(input).ToArray();
        result.FineTune(input, target, epochs: 1);
        var after = result.Predict(input);
        Assert.Equal(new[] { 3, classes }, after.Shape.ToArray());
        Assert.All(after.ToArray(), value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
        Assert.NotEqual(before, after.ToArray());
    }
}
