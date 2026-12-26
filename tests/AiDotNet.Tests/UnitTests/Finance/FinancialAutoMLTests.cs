using System;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Finance.AutoML;
using AiDotNet.Finance.Base;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// AutoML over the finance model families (He et al. 2021 survey): random search over the domain's candidate
/// models, returning the best trained model.
/// </summary>
public class FinancialAutoMLTests
{
    [Fact]
    public void OnlyRandomSearch_IsAccepted()
    {
        Assert.Throws<NotSupportedException>(() => new FinancialAutoML<double>(
            new FinancialAutoMLOptions<double> { SearchStrategy = AutoMLSearchStrategy.BayesianOptimization }));
    }

    [Theory]
    [InlineData(FinancialDomain.Forecasting)]
    [InlineData(FinancialDomain.Risk)]
    public async Task Trials_ProposeOnlyTheDomainsCandidateModels(FinancialDomain domain)
    {
        var automl = new FinancialAutoML<double>(new FinancialAutoMLOptions<double> { Domain = domain },
            RandomHelper.CreateSeededRandom(3));
        string expectedNamespace = domain == FinancialDomain.Risk ? "AiDotNet.Finance.Risk" : "AiDotNet.Finance.Forecasting";

        for (int i = 0; i < 8; i++)
        {
            var trial = await automl.SuggestNextTrialAsync();
            var modelType = Assert.IsAssignableFrom<Type>(trial["ModelType"]);
            Assert.StartsWith(expectedNamespace, modelType.Namespace);
        }
    }

    // Every candidate used to fail before training: its options kept their own default sizes (10 risk features,
    // a 96 x 7 window) against the search's architecture, DeepAR was offered likelihoods it does not implement, and
    // TFT drew hidden sizes its head count could not split. A one-trial search per candidate must now finish.
    [Theory]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.ITransformer<>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Neural.DeepAR<>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Neural.NBEATSFinance<>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.TFT<>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Risk.NeuralVaR<>), FinancialDomain.Risk)]
    [InlineData(typeof(AiDotNet.Finance.Risk.TabNet<>), FinancialDomain.Risk)]
    [InlineData(typeof(AiDotNet.Finance.Risk.TabTransformer<>), FinancialDomain.Risk)]
    public async Task OneTrialSearch_TrainsTheCandidate(Type candidate, FinancialDomain domain)
    {
        var options = new FinancialAutoMLOptions<double>
        {
            Domain = domain,
            CandidateModels = new() { candidate },
            Budget = new AutoMLBudgetOptions { TrialLimitOverride = 1 },
        };
        var automl = new FinancialAutoML<double>(options, RandomHelper.CreateSeededRandom(5));
        var random = RandomHelper.CreateSeededRandom(9);
        // The default architecture is 16 inputs and 1 output: 16 features for a risk model, a univariate
        // 16-step window for a forecaster.
        Tensor<double> Inputs(int rows)
        {
            var t = new Tensor<double>(domain == FinancialDomain.Forecasting ? new[] { rows, 16, 1 } : new[] { rows, 16 });
            for (int i = 0; i < t.Length; i++)
                t.SetFlat(i, random.NextDouble() - 0.5);
            return t;
        }
        Tensor<double> Targets(int rows)
        {
            var t = new Tensor<double>(new[] { rows, 1 });
            for (int i = 0; i < t.Length; i++)
                t.SetFlat(i, random.NextDouble() - 0.5);
            return t;
        }

        var best = await automl.SearchAsync(Inputs(24), Targets(24), Inputs(8), Targets(8), TimeSpan.FromMinutes(2));

        Assert.Equal(AutoMLStatus.Completed, automl.Status);
        Assert.All(best.Predict(Inputs(4)).ToArray(), v => Assert.False(double.IsNaN(v)));
    }

    // Without an architecture the search assumed 16 inputs and 1 output, so any other table failed in every trial.
    [Theory]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting, new[] { 8, 1 }, 1)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting, new[] { 8 }, 1)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Neural.DeepAR<>), FinancialDomain.Forecasting, new[] { 8 }, 1)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting, new[] { 8, 1 }, 3)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.ITransformer<>), FinancialDomain.Forecasting, new[] { 12, 3 }, 1)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting, new[] { 6, 6 }, 1)]
    [InlineData(typeof(AiDotNet.Finance.Risk.NeuralVaR<>), FinancialDomain.Risk, new[] { 9 }, 1)]
    [InlineData(typeof(AiDotNet.Finance.Risk.NeuralVaR<>), FinancialDomain.Forecasting, new[] { 9 }, 1)] // A table a risk model can read.
    public async Task WithoutAnArchitecture_TheModelsAreSizedFromTheData(Type candidate, FinancialDomain domain, int[] sample, int outputs)
    {
        var automl = OneTrial(candidate, domain);
        Tensor<double> Inputs(int rows) => Filled(sample.Length == 1 ? new[] { rows, sample[0] } : new[] { rows, sample[0], sample[1] });

        var best = await automl.SearchAsync(Inputs(24), Filled(24, outputs), Inputs(8), Filled(8, outputs), TimeSpan.FromMinutes(2));

        Assert.Equal(AutoMLStatus.Completed, automl.Status);
        var model = Assert.IsAssignableFrom<FinancialModelBase<double>>(best);
        bool forecasts = model is ForecastingModelBase<double>;
        int features = sample.Length == 1 && forecasts ? 1 : sample[sample.Length - 1];
        Assert.Equal(features, model.NumFeatures);
        Assert.Equal(outputs, model.Architecture.OutputSize);
        if (forecasts)
        {
            Assert.Equal(sample[0], model.SequenceLength);
            Assert.Equal(outputs, model.PredictionHorizon);
        }
        else
        {
            Assert.Equal(InputType.OneDimensional, model.Architecture.InputType);
        }

        // A forecaster takes windows, also when it was searched on a table.
        var predictions = best.Predict(forecasts && sample.Length == 1 ? Filled(4, sample[0], 1) : Inputs(4));
        Assert.Equal(4, predictions.Shape[0]);
        Assert.Equal(4 * outputs * (forecasts ? features : 1), predictions.Length);
        Assert.All(predictions.ToArray(), v => Assert.False(double.IsNaN(v)));
    }

    /// <summary>The horizon is the targets' second axis, not every value a sample's target holds.</summary>
    [Theory]
    [InlineData(new[] { 2, 3 }, 2)]
    [InlineData(new[] { 2, 1 }, 2)]
    public async Task AForecastOfSeveralFeatures_TakesItsHorizonFromTheTimeAxis(int[] target, int horizon)
    {
        var automl = OneTrial(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting);
        FinancialModelBase<double>? created = null;
        automl.OnCandidateCreated += model => created = (FinancialModelBase<double>)model;

        // One target feature for three input features is up to the model's loss.
        var error = await Record.ExceptionAsync(() => automl.SearchAsync(Filled(24, 12, 3), Filled(24, target[0], target[1]),
            Filled(8, 12, 3), Filled(8, target[0], target[1]), TimeSpan.FromMinutes(2)));

        Assert.Equal((12, 3, horizon), (created!.SequenceLength, created.NumFeatures, created.PredictionHorizon));
        if (target[1] == 3)
        {
            Assert.Null(error);
            Assert.Equal(new[] { 4, 2, 3 }, created.Predict(Filled(4, 12, 3)).Shape.ToArray());
        }
    }

    [Theory]
    [InlineData(new[] { 24, 2, 4 })] // Another number of features than the inputs have.
    [InlineData(new[] { 24, 2, 3, 1 })]
    public async Task ForecastTargetsOfAnotherLayout_AreRefusedBeforeATrial(int[] targets)
    {
        var automl = OneTrial(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting);

        await Assert.ThrowsAsync<ArgumentException>(() => automl.SearchAsync(
            Filled(24, 12, 3), Filled(targets), Filled(8, 12, 3), Filled(targets), TimeSpan.FromMinutes(2)));

        Assert.Empty(automl.GetTrialHistory());
    }

    /// <summary>A risk model reads rows of features, so windows of several time steps are not turned into a size for it.</summary>
    [Fact]
    public async Task ARiskModel_DoesNotTakeItsSizeFromAForecastingWindow()
    {
        var automl = OneTrial(typeof(AiDotNet.Finance.Risk.NeuralVaR<>), FinancialDomain.Forecasting);

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => automl.SearchAsync(
            Filled(24, 12, 3), Filled(24, 1), Filled(8, 12, 3), Filled(8, 1), TimeSpan.FromMinutes(2)));

        Assert.Contains("reads one row of features per sample", error.Message);
    }

    [Fact]
    public async Task AGivenArchitecture_IsUsedInsteadOfTheDatasShape()
    {
        var automl = OneTrial(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), FinancialDomain.Forecasting,
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 2));
        FinancialModelBase<double>? created = null;
        automl.OnCandidateCreated += model => created = (FinancialModelBase<double>)model;

        // Whether windows of another length can be trained on is up to the model.
        await Record.ExceptionAsync(() => automl.SearchAsync(
            Filled(24, 16, 1), Filled(24, 1), Filled(8, 16, 1), Filled(8, 1), TimeSpan.FromMinutes(2)));

        Assert.NotNull(created);
        Assert.Equal((8, 1, 2), (created!.SequenceLength, created.NumFeatures, created.PredictionHorizon));
    }

    [Theory]
    [InlineData(false, new[] { 24, 16 }, new[] { 23, 1 })] // Another number of targets.
    [InlineData(true, new[] { 24, 16 }, new[] { 23, 1 })]
    [InlineData(false, new[] { 0, 16 }, new[] { 0, 1 })] // No samples.
    [InlineData(true, new[] { 0, 16 }, new[] { 0, 1 })]
    [InlineData(false, new[] { 24 }, new[] { 24, 1 })] // Without an architecture, no sample shape either.
    public async Task DataWithoutOneTargetPerSample_IsRefusedBeforeATrial(bool givenArchitecture, int[] inputs, int[] targets)
    {
        var automl = OneTrial(typeof(AiDotNet.Finance.Risk.NeuralVaR<>), FinancialDomain.Risk, givenArchitecture
            ? new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 1)
            : null);

        await Assert.ThrowsAsync<ArgumentException>(() => automl.SearchAsync(
            Filled(inputs), Filled(targets), Filled(8, 16), Filled(8, 1), TimeSpan.FromMinutes(2)));

        Assert.Equal(AutoMLStatus.Failed, automl.Status);
        Assert.Empty(automl.GetTrialHistory());
    }

    private static FinancialAutoML<double> OneTrial(
        Type candidate, FinancialDomain domain, NeuralNetworkArchitecture<double>? architecture = null) => new(
        new FinancialAutoMLOptions<double>
        {
            Architecture = architecture,
            Domain = domain,
            CandidateModels = new() { candidate },
            Budget = new AutoMLBudgetOptions { TrialLimitOverride = 1 },
        }, RandomHelper.CreateSeededRandom(5));

    private static Tensor<double> Filled(params int[] shape)
    {
        var random = RandomHelper.CreateSeededRandom(9);
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor.SetFlat(i, random.NextDouble() - 0.5);
        return tensor;
    }

    // The applicator sets an option only when a property has the key's exact name and skips the rest silently,
    // so a key the factory does not map to a real option is a hyperparameter the search claims to tune and never
    // does. A key the factory drops on purpose (a training-loop setting the model has no option for) maps to null.
    [Theory]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.PatchTST<>), typeof(PatchTSTOptions<double>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.ITransformer<>), typeof(ITransformerOptions<double>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Neural.DeepAR<>), typeof(DeepAROptions<double>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Neural.NBEATSFinance<>), typeof(NBEATSModelOptions<double>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Forecasting.Transformers.TFT<>), typeof(TemporalFusionTransformerOptions<double>), FinancialDomain.Forecasting)]
    [InlineData(typeof(AiDotNet.Finance.Risk.NeuralVaR<>), typeof(NeuralVaROptions<double>), FinancialDomain.Risk)]
    [InlineData(typeof(AiDotNet.Finance.Risk.TabNet<>), typeof(TabNetOptions<double>), FinancialDomain.Risk)]
    [InlineData(typeof(AiDotNet.Finance.Risk.TabTransformer<>), typeof(TabTransformerOptions<double>), FinancialDomain.Risk)]
    public void EverySearchSpaceKey_NamesAWritableOption(Type candidate, Type optionsType, FinancialDomain domain)
    {
        foreach (var key in new FinancialSearchSpace(domain).GetSearchSpace(candidate).Keys)
        {
            if (FinancialModelFactory<double>.OptionName(candidate, key) is not { } name)
                continue;
            var property = optionsType.GetProperty(name, BindingFlags.Public | BindingFlags.Instance | BindingFlags.IgnoreCase);
            Assert.True(property is { CanWrite: true }, $"{candidate.Name} search key '{key}' (option '{name}') sets nothing.");
        }
    }
}
