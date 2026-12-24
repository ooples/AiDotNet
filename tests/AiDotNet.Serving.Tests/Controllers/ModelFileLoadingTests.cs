using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Regression;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Controllers;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Security;
using AiDotNet.Serving.Security.Attestation;
using AiDotNet.Serving.Services;
using AiDotNet.Tensors.LinearAlgebra;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Xunit;

namespace AiDotNet.Serving.Tests.Controllers;

public sealed class ModelFileLoadingTests
{
    [Theory]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, true, true)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, true, true)]
    public async Task Registered_file_predicts_every_output_for_each_row(bool startup, bool facade, bool json)
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            const string name = "prediction";
            string path = Path.Combine(directory.FullName, "model.bin");
            var batch = facade ? new Matrix<double>(new double[,] { { 2 }, { 5 } })
                               : new Matrix<double>(new double[,] { { 2, 1 }, { 5, -2 } });
            var expected = new double[2][];
            if (facade)
            {
                var regression = new SimpleRegression<double>();
                regression.Train(new Matrix<double>(new double[,] { { 1 }, { 2 }, { 3 } }),
                    new Vector<double>(new double[] { 3, 5, 7 }));
                var result = new AiModelResult<double, Matrix<double>, Vector<double>> { Model = regression };
                result.OptimizationResult.BestSolution = regression;
                using (ModelPersistenceGuard.InternalOperation())
                {
                    // Before results had a file format of their own, SaveModel wrote these bytes.
                    if (json) File.WriteAllBytes(path, result.Serialize());
                    else result.SaveModel(path);
                }

                Assert.Equal(!json, ModelLoader.IsSelfDescribing(path));
                var predictions = result.Predict(batch);
                for (int i = 0; i < batch.Rows; i++) expected[i] = new[] { predictions[i] };
            }
            else
            {
                var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                    InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 3));
                using (ModelPersistenceGuard.InternalOperation()) network.SaveModel(path);
                Assert.True(ModelLoader.IsSelfDescribing(path));
                for (int i = 0; i < batch.Rows; i++)
                    expected[i] = network.Predict(new Tensor<double>(new[] { 2 }, batch.GetRow(i))).ToArray();
                Assert.Equal(3, expected[0].Length);
            }

            var repository = new ModelRepository();
            var options = Options.Create(new ServingOptions { ModelDirectory = directory.FullName });
            if (startup)
            {
                options.Value.StartupModels.Add(new StartupModel { Name = name, Path = Path.GetFileName(path) });
                var service = new ModelStartupService(repository, NullLogger<ModelStartupService>.Instance, options);
                await service.StartAsync(CancellationToken.None);
            }
            else
            {
                var controller = new ModelsController(repository, NullLogger<ModelsController>.Instance, options,
                    Unused<ITierResolver>(), Unused<ITierPolicyProvider>(), Unused<IModelArtifactService>(),
                    Unused<IAttestationVerifier>(), Unused<ITokenizerRegistry>());
                var response = Assert.IsType<OkObjectResult>(controller.LoadModel(
                    new LoadModelRequest { Name = name, Path = Path.GetFileName(path) }));
                var loaded = Assert.IsType<LoadModelResponse>(response.Value);
                Assert.Equal(expected[0].Length, loaded.ModelInfo!.OutputDimension);
            }

            var model = Assert.IsAssignableFrom<IServableModel<double>>(repository.GetModel<double>(name));
            var registered = repository.GetModelInfo(name)!;
            Assert.Equal(expected[0].Length, registered.OutputDimension);
            Assert.Equal(model.InputShape, registered.InputShape);
            Assert.Equal(model.OutputShape, registered.OutputShape);
            var actual = model.PredictBatch(batch);
            Assert.Equal(expected.Length, actual.Rows);
            Assert.Equal(expected[0].Length, actual.Columns);
            for (int i = 0; i < batch.Rows; i++)
                for (int j = 0; j < actual.Columns; j++)
                    Assert.Equal(expected[i][j], actual[i, j], 10);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    /// <summary>A served model answers in the units it was trained on: with its feature scaling and target scaling.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Result_with_scaling_is_served_with_its_scaling(bool json)
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(directory.FullName, "scaled.bin");
            var x = new Matrix<double>(20, 2);
            var y = new Vector<double>(20);
            for (int i = 0; i < 20; i++)
            {
                x[i, 0] = 1000 + 10 * i;
                x[i, 1] = 0.01 * (i % 5);
                y[i] = 50000 + 30 * x[i, 0] - 4000 * x[i, 1];
            }

            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
            builder.ConfigureModel(new RidgeRegression<double>());
            builder.ConfigurePreprocessing(pipeline => pipeline.Add(new AiDotNet.Preprocessing.Scalers.StandardScaler<double>()));
            builder.ConfigureTargetScaling();
            builder.ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(x, y));
            var result = await builder.BuildAsync();
            using (ModelPersistenceGuard.InternalOperation())
            {
                if (json) File.WriteAllBytes(path, result.Serialize());
                else result.SaveModel(path);
            }

            var expected = result.Predict(x);
            using var served = ServableModelWrapper<double>.LoadServable(path, "scaled");
            Assert.Null(served.LoadNotice);
            var actual = served.PredictBatch(x);
            for (int i = 0; i < 20; i++)
            {
                Assert.Equal(expected[i], actual[i, 0], 8);
                Assert.Equal(expected[i], served.Predict(x.GetRow(i))[0], 8);
            }
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    /// <summary>An agent trained on normalized observations is served raw observations and acts as it did after training.</summary>
    [Fact]
    public async Task Agent_with_normalized_observations_is_served_with_them()
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(directory.FullName, "agent.bin");
            var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
                .ConfigureReinforcementLearning(new AiDotNet.Configuration.RLTrainingOptions<double>
                {
                    Environment = new AiDotNet.ReinforcementLearning.Environments.CartPoleEnvironment<double>(maxSteps: 30, seed: 5),
                    Episodes = 10, LogFrequency = 0, NormalizeObservations = true,
                })
                .ConfigureModel(new AiDotNet.ReinforcementLearning.Agents.DQN.DQNAgent<double>(new AiDotNet.Models.Options.DQNOptions<double>
                {
                    StateSize = 4, ActionSize = 2, HiddenLayers = [8, 6], BatchSize = 4, WarmupSteps = 4, TrainFrequency = 1, Seed = 7,
                }))
                .BuildAsync();
            using (ModelPersistenceGuard.InternalOperation()) result.SaveModel(path);

            using var served = ServableModelWrapper<double>.LoadServable(path, "agent");

            Assert.Null(served.LoadNotice);
            Assert.Equal(new[] { 4 }, served.InputShape);
            var random = new Random(3);
            for (int i = 0; i < 50; i++)
            {
                var raw = new Vector<double>(Enumerable.Range(0, 4).Select(_ => random.NextDouble() - 0.5).ToArray());
                Assert.Equal(result.Predict(raw).ToArray(), served.Predict(raw).ToArray());
            }
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    private static T Unused<T>() where T : class => DispatchProxy.Create<T, UnusedDependency>();

    [Fact]
    public void Repository_returns_independent_shape_snapshots_for_explicit_interface_members()
    {
        var repository = new ModelRepository();
        repository.LoadModel("dynamic", new ExplicitShapeModel());
        var info = repository.GetModelInfo("dynamic")!;
        Assert.Equal(2, info.InputDimension);
        Assert.Equal(3, info.OutputDimension);
        info.InputShape[0] = info.OutputShape[0] = 99;
        info.DynamicShapeInfo.DynamicInputDimensions[0] = info.DynamicShapeInfo.DynamicOutputDimensions[0] = 99;
        info.DynamicShapeInfo.MinInputDimensions[0] = info.DynamicShapeInfo.MaxInputDimensions[0] = 99;
        var snapshot = Assert.Single(repository.GetAllModelInfo());
        Assert.Equal(new[] { -1, 2 }, snapshot.InputShape);
        Assert.Equal(new[] { -1, 3 }, snapshot.OutputShape);
        Assert.Equal(new[] { 0 }, snapshot.DynamicShapeInfo.DynamicInputDimensions);
        Assert.Equal(new[] { 0 }, snapshot.DynamicShapeInfo.DynamicOutputDimensions);
        Assert.Equal(new[] { 1, 2 }, snapshot.DynamicShapeInfo.MinInputDimensions);
        Assert.Equal(new[] { 16, 2 }, snapshot.DynamicShapeInfo.MaxInputDimensions);
    }

    private sealed class ExplicitShapeModel : IServableModel<decimal>
    {
        string IServableModel<decimal>.ModelName => "dynamic";
        int IServableModel<decimal>.InputDimension => 2;
        int IServableModel<decimal>.OutputDimension => 3;
        int[] IServableModel<decimal>.InputShape { get; } = [-1, 2];
        int[] IServableModel<decimal>.OutputShape { get; } = [-1, 3];
        AiDotNet.Models.DynamicShapeInfo IServableModel<decimal>.DynamicShapeInfo { get; } = new()
        {
            DynamicInputDimensions = [0], DynamicOutputDimensions = [0],
            MinInputDimensions = [1, 2], MaxInputDimensions = [16, 2]
        };
        public Vector<decimal> Predict(Vector<decimal> input) => throw new NotSupportedException();
        public Matrix<decimal> PredictBatch(Matrix<decimal> inputs) => throw new NotSupportedException();
    }

    public class UnusedDependency : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            throw new NotSupportedException(targetMethod?.Name);
    }
}
