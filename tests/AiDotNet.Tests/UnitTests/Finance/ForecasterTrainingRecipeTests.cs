using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using Builder = AiDotNet.AiModelBuilder<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The learning rate that halves after every epoch is a forecaster's default recipe only: an optimizer or a schedule the
/// user sets takes its place.
/// </summary>
public class ForecasterTrainingRecipeTests
{
    private const int Epochs = 3;
    private const double Rate = 0.004;

    private static ForecastingModelBase<double> Model(
        string name, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2);
        return name switch
        {
            "TimesNet" => new TimesNet<double>(architecture, new TimesNetOptions<double>
            {
                SequenceLength = 8, PredictionHorizon = 3, NumFeatures = 2, ModelDimension = 4, NumLayers = 1, TopK = 1, ConvKernelSize = 1,
                Dropout = 0, LearningRate = Rate, Epochs = Epochs, BatchSize = 4, Seed = 1,
            }, optimizer),
            "FEDformer" => new FEDformer<double>(architecture, optimizer, options: new FEDformerOptions<double>
            {
                SequenceLength = 8, LabelLength = 4, PredictionHorizon = 3, NumFeatures = 2, ModelDimension = 4, NumHeads = 2,
                FeedForwardDimension = 4, NumEncoderLayers = 1, NumDecoderLayers = 1, NumModes = 2, MovingAverageKernels = new[] { 3 },
                Dropout = 0, LearningRate = Rate, Epochs = Epochs, BatchSize = 4, Seed = 1,
            }),
            "ITransformer" => new ITransformer<double>(architecture, optimizer, options: new ITransformerOptions<double>
            {
                SequenceLength = 8, PredictionHorizon = 3, NumFeatures = 2, ModelDimension = 4, NumHeads = 2, FeedForwardDimension = 4,
                NumLayers = 1, Dropout = 0, LearningRate = Rate, Epochs = Epochs, BatchSize = 4, Seed = 1,
            }),
            "DLinear" => new DLinear<double>(architecture, new DLinearOptions<double>
            {
                LookbackWindow = 8, ForecastHorizon = 3, MovingAverageKernel = 3, LearningRate = Rate, Epochs = Epochs, BatchSize = 4, Seed = 1,
            }, optimizer),
            "NLinear" => new NLinear<double>(architecture, new NLinearOptions<double>
            {
                LookbackWindow = 8, ForecastHorizon = 3, LearningRate = Rate, Epochs = Epochs, BatchSize = 4, Seed = 1,
            }, optimizer),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
        };
    }

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> OwnOptimizer(ForecastingModelBase<double> model)
        => Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(model.ResolveTrainingOptimizer());

    private static Adam ConstantRate() => new(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
    {
        InitialLearningRate = Rate, MaxIterations = Epochs, BatchSize = 4, UseAdaptiveLearningRate = false, UseEarlyStopping = false,
    });

    private static async Task Build(IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder)
    {
        const int rows = 20;
        var random = new Random(5);
        Tensor<double> Series(int steps) => new(new[] { rows, steps, 2 },
            new Vector<double>(Enumerable.Range(0, rows * steps * 2).Select(_ => random.NextDouble() * 2 - 1).ToArray()));
        await builder.ConfigureDataLoader(DataLoaders.FromTensors(Series(8), Series(3))).BuildAsync();
    }

    [Theory(Timeout = 120000)]
    [InlineData("TimesNet")]
    [InlineData("FEDformer")]
    [InlineData("ITransformer")]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task ByDefault_TheRateHalvesAfterEveryEpoch(string name)
    {
        var model = Model(name);

        await Build(new Builder().ConfigureModel(model));

        var own = OwnOptimizer(model);
        Assert.Equal(Epochs, own.CurrentEpoch);
        Assert.Equal(Rate * Math.Pow(0.5, Epochs), own.GetCurrentLearningRate(), 12);
    }

    [Theory(Timeout = 120000)]
    [InlineData("TimesNet")]
    [InlineData("FEDformer")]
    [InlineData("ITransformer")]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task AnOptimizerSetOnTheBuilder_KeepsItsOwnRate(string name)
    {
        var model = Model(name);
        var own = OwnOptimizer(model);
        var configured = ConstantRate();

        await Build(new Builder().ConfigureModel(model).ConfigureOptimizer(configured));

        Assert.Equal(0, own.CurrentStep);
        Assert.True(configured.CurrentStep >= Epochs, $"{configured.CurrentStep} steps");
        Assert.Equal(Rate, configured.GetCurrentLearningRate(), 12);
    }

    [Theory(Timeout = 120000)]
    [InlineData("TimesNet")]
    [InlineData("FEDformer")]
    [InlineData("ITransformer")]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task AnOptimizerGivenToTheModel_KeepsItsOwnRate(string name)
    {
        var given = ConstantRate();

        await Build(new Builder().ConfigureModel(Model(name, given)));

        Assert.True(given.CurrentStep >= Epochs, $"{given.CurrentStep} steps");
        Assert.Equal(Rate, given.GetCurrentLearningRate(), 12);
    }

    [Theory(Timeout = 120000)]
    [InlineData("TimesNet")]
    [InlineData("FEDformer")]
    [InlineData("ITransformer")]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task AScheduleSetOnTheBuilder_ReplacesTheHalving(string name)
    {
        var model = Model(name);
        // One tenth of the rate after every second epoch, so 3 epochs end on a single drop.
        var schedule = new StepLRScheduler(Rate, stepSize: 2, gamma: 0.1);

        await Build(new Builder().ConfigureModel(model).ConfigureLearningRateScheduler(schedule));

        Assert.Equal(Rate * 0.1, OwnOptimizer(model).GetCurrentLearningRate(), 12);
    }
}
