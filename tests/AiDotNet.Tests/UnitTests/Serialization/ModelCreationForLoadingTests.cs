using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.OnlineLearning;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using OtherCompany.Models;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>How a saved file gets its model back, for models that can't simply be created and for old files.</summary>
public class ModelCreationForLoadingTests
{
    private static readonly double[][] Rows = Enumerable.Range(0, 12).Select(i => new[] { i, 0.5 * i * i }).ToArray();

    private static Matrix<double> X
    {
        get
        {
            var x = new Matrix<double>(Rows.Length, 2);
            for (int i = 0; i < Rows.Length; i++)
                for (int j = 0; j < 2; j++) x[i, j] = Rows[i][j];
            return x;
        }
    }

    private static Vector<double> Y => new(Rows.Select(row => 3 * row[0] - row[1] + 7).ToArray());

    private static T Fitted<T>(T model) where T : IFullModel<double, Matrix<double>, Vector<double>>
    {
        model.Train(X, Y);
        return model;
    }

    private static AiModelResult<double, TInput, TOutput> ResultOf<TInput, TOutput>(IFullModel<double, TInput, TOutput> model)
    {
        var result = new AiModelResult<double, TInput, TOutput> { Model = model };
        result.OptimizationResult.BestSolution = model;
        return result;
    }

    private static async Task WithFile(Func<string, Task> body)
    {
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.model");
        try
        {
            await Task.Yield();
            await body(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void SaveBothWays(IFullModel<double, Matrix<double>, Vector<double>> model, string path, bool throughBuilder)
    {
        if (throughBuilder) new AiModelBuilder<double, Matrix<double>, Vector<double>>().SaveModel(ResultOf(model), path);
        else ResultOf(model).SaveModel(path);
    }

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task CustomModel_WithARegisteredFactory_IsLoaded(bool throughBuilder) => WithFile(path =>
    {
        var model = Fitted(new LabelledRidge("trained"));
        SaveBothWays(model, path, throughBuilder);
        ModelTypeRegistry.RegisterFactory(nameof(LabelledRidge), _ => new LabelledRidge("loaded"));
        try
        {
            var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
            Assert.Equal("loaded", Assert.IsType<LabelledRidge>(loaded.Model).Describe());
            Assert.Equal(model.Predict(X).ToArray(), loaded.Predict(X).ToArray());
        }
        finally
        {
            ModelTypeRegistry.RegisterFactory(nameof(LabelledRidge), null);
        }

        return Task.CompletedTask;
    });

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task CustomModel_WithTheCallersFactory_IsLoaded(bool throughBuilder) => WithFile(path =>
    {
        var model = Fitted(new LabelledRidge("trained"));
        SaveBothWays(model, path, throughBuilder);
        IAiModelBuilder<double, Matrix<double>, Vector<double>> builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        foreach (var loaded in new[]
                 {
                     builder.LoadModel(path, _ => new LabelledRidge("mine")),
                     AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new LabelledRidge("mine"))
                 })
        {
            Assert.Equal("mine", Assert.IsType<LabelledRidge>(loaded.Model).Describe());
            Assert.Equal(model.Predict(X).ToArray(), loaded.Predict(X).ToArray());
        }

        return Task.CompletedTask;
    });

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task CustomModel_ThatIsNotRegistered_IsRefusedWithAdvice(bool throughBuilder) => WithFile(path =>
    {
        SaveBothWays(Fitted(new LabelledRidge("trained")), path, throughBuilder);
        var error = Assert.Throws<InvalidOperationException>(
            () => new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path));
        Assert.Contains(nameof(LabelledRidge), error.Message);
        Assert.Contains("modelFactory", error.Message);
        return Task.CompletedTask;
    });

    /// <summary>A custom model from an old file is refused too, never handed out without its constructor having run.</summary>
    [Fact(Timeout = 60000)]
    public Task CustomModel_FromAnOldFile_IsRefusedWithAdvice() => WithFile(path =>
    {
        SaveOld(Fitted(new LabelledRidge("trained")), path);
        var error = Assert.Throws<InvalidOperationException>(
            () => new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path));
        Assert.Contains("modelFactory", error.Message);
        return Task.CompletedTask;
    });

    /// <summary>The file AiModelBuilder.SaveModel wrote before results were saved as a whole: the model alone, encrypted.</summary>
    private static void SaveOld(IFullModel<double, Matrix<double>, Vector<double>> model, string path)
    {
        var key = ModelFileKey.ForSaving(null);
        using (ModelPersistenceGuard.InternalOperation())
            ModelLoader.SaveEncrypted(model, path, key.Key, [], [], decryptionToken: key.DecryptionToken);
    }

    [Fact(Timeout = 60000)]
    public Task OldEncryptedFile_OpensWithANotice() => WithFile(path =>
    {
        var model = Fitted(new RidgeRegression<double>());
        SaveOld(model, path);
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
        Assert.Equal(model.Predict(X).ToArray(), loaded.Predict(X).ToArray());
        Assert.Contains(ModelResultLoader.ModelOnlyNotice, loaded.TrainingNotices);
        return Task.CompletedTask;
    });

    [Fact(Timeout = 60000)]
    public Task OldJsonFile_OpensThroughBothDoors() => WithFile(path =>
    {
        var model = Fitted(new RidgeRegression<double>());
        using (ModelPersistenceGuard.InternalOperation()) File.WriteAllBytes(path, ResultOf(model).Serialize());
        var expected = model.Predict(X).ToArray();

        var throughBuilder = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
        Assert.Equal(expected, throughBuilder.Predict(X).ToArray());
        Assert.DoesNotContain(ModelResultLoader.ModelOnlyNotice, throughBuilder.TrainingNotices);
        var throughResult = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new RidgeRegression<double>());
        Assert.Equal(expected, throughResult.Predict(X).ToArray());
        return Task.CompletedTask;
    });

    private static NBEATSFinance<double> NBeats() => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 6, outputSize: 5),
        new NBEATSModelOptions<double>
        {
            LookbackWindow = 6, ForecastHorizon = 5, NumStacks = 2, NumBlocksPerStack = 1, HiddenLayerSize = 8,
            NumHiddenLayers = 2, PolynomialDegree = 2, Seed = 3
        });

    private static readonly double[][] NBeatsInput = [Enumerable.Range(0, 6).Select(i => Math.Sin(i)).ToArray()];

    private static double[] Answers(AiModelResult<double, Tensor<double>, Tensor<double>> result)
    {
        var input = new Tensor<double>(new[] { 1, 6 });
        for (int i = 0; i < 6; i++) input[0, i] = NBeatsInput[0][i];
        return result.Predict(input).ToArray();
    }

    /// <summary>
    /// This network has several constructors, and all need an architecture. Loading it through the builder used to fail with
    /// a NullReferenceException.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task NBeats_LoadsWithoutAFactory(bool throughBuilder) => WithFile(path =>
    {
        var result = ResultOf(NBeats());
        var expected = Answers(result);
        if (throughBuilder) new AiModelBuilder<double, Tensor<double>, Tensor<double>>().SaveModel(result, path);
        else result.SaveModel(path);

        var loaded = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().LoadModel(path);
        Assert.Equal(expected, Answers(loaded));
        var options = Assert.IsType<NBEATSModelOptions<double>>(Assert.IsType<NBEATSFinance<double>>(loaded.Model).GetOptions());
        Assert.Equal(8, options.HiddenLayerSize);
        Assert.Equal(2, options.NumStacks);
        return Task.CompletedTask;
    });

    /// <summary>A file from before the architecture was saved this way can't create the network, and says what to do.</summary>
    [Fact(Timeout = 120000)]
    public Task NBeats_FromAFileWithoutItsArchitecture_IsRefusedWithAdvice() => WithFile(path =>
    {
        var result = ResultOf(NBeats());
        var expected = Answers(result);
        byte[] bytes;
        using (ModelPersistenceGuard.InternalOperation()) bytes = CompressionHelper.DecompressIfNeeded(result.Serialize());
        var json = JObject.Parse(System.Text.Encoding.UTF8.GetString(bytes));
        var arguments = json.Descendants().OfType<JProperty>().Where(property => property.Name == ModelConstructorArguments.Member).ToArray();
        Assert.NotEmpty(arguments);
        foreach (var property in arguments) property.Remove();
        File.WriteAllText(path, json.ToString());

        var error = Assert.Throws<InvalidOperationException>(
            () => new AiModelBuilder<double, Tensor<double>, Tensor<double>>().LoadModel(path));
        Assert.Contains("modelFactory", error.Message);
        Assert.Equal(expected, Answers(AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => NBeats())));
        return Task.CompletedTask;
    });

    [Fact]
    public void SavedArguments_OfAKindThatIsNotSaved_AreRefused()
    {
        var arguments = ModelConstructorArguments.Save(NBeats()) ?? throw new InvalidOperationException("Nothing was saved.");
        arguments["onnxModelPath"] = "other.onnx";
        Assert.Throws<Newtonsoft.Json.JsonSerializationException>(
            () => ModelConstructorArguments.Create(arguments, typeof(NBEATSFinance<double>)));
    }

    /// <summary>An online model goes on learning after loading as if it had never been saved, and keeps its scaling.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task OnlineModel_KeepsItsEarlierTraining(bool throughBuilder) => WithFile(async path =>
    {
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureModel(new OnlineSGDRegressor<double>());
        builder.ConfigurePreprocessing(pipeline => pipeline.Add(new StandardScaler<double>()));
        builder.ConfigureDataLoader(DataLoaders.FromMatrixVector(X, Y));
        var result = await builder.BuildAsync();
        if (throughBuilder) builder.SaveModel(result, path);
        else result.SaveModel(path);

        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
        Assert.Equal(result.Predict(X).ToArray(), loaded.Predict(X).ToArray());

        var before = Assert.IsType<OnlineSGDRegressor<double>>(result.Model);
        var after = Assert.IsType<OnlineSGDRegressor<double>>(loaded.Model);
        Assert.True(before.GetSampleCount() > 0);
        Assert.Equal(before.GetSampleCount(), after.GetSampleCount());
        var next = new Vector<double>(new[] { 0.3, -0.8 });
        for (int i = 0; i < 5; i++)
        {
            before.PartialFit(next, 2.5);
            after.PartialFit(next, 2.5);
        }

        Assert.Equal(before.GetLearningRate(), after.GetLearningRate());
        Assert.Equal(result.Predict(X).ToArray(), loaded.Predict(X).ToArray());
    });

#if NET10_0_OR_GREATER
    /// <summary>Every kind of file gives the same answers in a process that didn't write it.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("builder", "builder")]
    [InlineData("result", "builder")]
    [InlineData("result", "result")]
    [InlineData("builder", "result")]
    [InlineData("json", "builder")]
    [InlineData("json", "result")]
    [InlineData("old", "builder")]
    [InlineData("old", "result")]
    public Task NewProcess_GivesTheSameAnswers(string savedBy, string loadedBy) => WithFile(async path =>
    {
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureModel(new RidgeRegression<double>());
        if (savedBy != "old")
        {
            builder.ConfigurePreprocessing(pipeline => pipeline.Add(new StandardScaler<double>()));
            builder.ConfigureTargetScaling();
        }

        builder.ConfigureDataLoader(DataLoaders.FromMatrixVector(X, Y));
        var result = await builder.BuildAsync();
        switch (savedBy)
        {
            case "builder": builder.SaveModel(result, path); break;
            case "result": result.SaveModel(path); break;
            case "json": File.WriteAllBytes(path, result.Serialize()); break;
            default: SaveOld(result.Model ?? throw new InvalidOperationException("No model."), path); break;
        }

        Assert.Equal(result.Predict(X).ToArray(),
            await SavedModelProcess.PredictAsync(path, loadedBy == "builder", SavedModelProcess.InputKind.Matrix, Rows));
    });

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task NewProcess_LoadsANetworkThatNeedsItsArchitecture(bool loadedByBuilder) => WithFile(async path =>
    {
        var result = ResultOf(NBeats());
        result.SaveModel(path);
        Assert.Equal(Answers(result), await SavedModelProcess.PredictAsync(path, loadedByBuilder, SavedModelProcess.InputKind.Tensor, NBeatsInput));
    });
#endif
}
