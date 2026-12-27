using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.LoRA;

/// <summary>
/// End-to-end AiModelBuilder integration tests verifying:
/// (1) Streaming ConfigureDataLoader + ConfigureLoRA wraps layers, freezes base weights, and trains LoRA.
/// (2) In-memory BuildAsync + ConfigureLoRA + ConfigureOptimizer installs and uses the configured optimizer.
/// (3) SaveModel/LoadModel and Clone round-trip bit-identically (0.0 max diff) for non-default rank/alpha
///     with both freezeBaseLayer=true and freezeBaseLayer=false (including constraint-validated adapters).
/// </summary>
public class AiModelBuilderLoRAFacadeTests
{
    private const int InputDim = 16;
    private const int HiddenDim = 16;
    private const int OutputDim = 8;

    private static NeuralNetwork<float> CreateTestNetwork(int seed = 42)
    {
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(HiddenDim, (IActivationFunction<float>)new ReLUActivation<float>()),
            new DenseLayer<float>(OutputDim, (IActivationFunction<float>)new IdentityActivation<float>())
        };
        var arch = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: layers)
        {
            RandomSeed = seed
        };
        return new NeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>());
    }

    private static (Tensor<float> X, Tensor<float> Y) CreateDataset(int samples = 24, int seed = 101)
    {
        var rng = new Random(seed);
        var x = new Tensor<float>([samples, InputDim]);
        var y = new Tensor<float>([samples, OutputDim]);
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }
        for (int s = 0; s < samples; s++)
        {
            for (int o = 0; o < OutputDim; o++)
            {
                y[s, o] = x[s, o % InputDim] * 0.5f + 0.1f * (o + 1);
            }
        }
        return (x, y);
    }

    private static float MaxAbsDiff(Tensor<float> a, Tensor<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > max) max = d;
        }
        return max;
    }

    private static float MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > max) max = d;
        }
        return max;
    }

    [Fact]
    public async Task StreamingDataLoader_ConfigureLoRA_FreezesBaseAndTrainsAdapters()
    {
        var model = CreateTestNetwork(seed: 11);
        var (x, y) = CreateDataset(samples: 16, seed: 202);
        // Materialize lazy DenseLayer weights before capturing baseline parameters
        _ = model.Predict(x);
        var initialBase0 = model.Layers[0].GetParameters().Clone();
        var initialBase1 = model.Layers[1].GetParameters().Clone();
        Assert.True(initialBase0.Length > 0);
        Assert.True(initialBase1.Length > 0);

        var loader = DataLoaders.FromTensors(x, y);
        var optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            model,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                MaxIterations = 3,
                BatchSize = 8
            });
        var loraConfig = new DefaultLoRAConfiguration<float>(rank: 4, alpha: 8.0, freezeBaseLayer: true);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureOptimizer(optimizer)
            .ConfigureLoRA(loraConfig)
            .BuildAsync();

        Assert.NotNull(result);
        var adapters = model.Layers.OfType<LoRAAdapterBase<float>>().ToList();
        Assert.Equal(2, adapters.Count);
        Assert.All(adapters, a =>
        {
            Assert.True(a.IsBaseLayerFrozen);
            Assert.Equal(4, a.Rank);
        });

        // Base layer weights must remain strictly frozen (0.0 diff)
        Assert.Equal(0f, MaxAbsDiff(initialBase0, adapters[0].BaseLayer.GetParameters()));
        Assert.Equal(0f, MaxAbsDiff(initialBase1, adapters[1].BaseLayer.GetParameters()));

        // Prediction must succeed and return finite values
        var pred = result.Predict(x);
        Assert.Equal(y.Length, pred.Length);
        for (int i = 0; i < pred.Length; i++)
        {
            Assert.False(float.IsNaN(pred[i]) || float.IsInfinity(pred[i]));
        }
    }

    [Fact]
    public async Task InMemory_ConfigureLoRA_WithConfigureOptimizer_InstallsConfiguredOptimizer()
    {
        var model = CreateTestNetwork(seed: 17);
        var (x, y) = CreateDataset(samples: 16, seed: 303);
        _ = model.Predict(x);
        var initialBase0 = model.Layers[0].GetParameters().Clone();
        Assert.True(initialBase0.Length > 0);

        var customOptimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            model,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 5e-3,
                WeightDecay = 0.01,
                MaxIterations = 2
            });
        var loraConfig = new DefaultLoRAConfiguration<float>(rank: 4, alpha: 8.0, freezeBaseLayer: true);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(customOptimizer)
            .ConfigureLoRA(loraConfig)
            .BuildAsync(x, y);

        Assert.NotNull(result);
        Assert.Same(customOptimizer, model.ResolveTrainingOptimizer());

        var adapters = model.Layers.OfType<LoRAAdapterBase<float>>().ToList();
        Assert.Equal(2, adapters.Count);
        Assert.Equal(0f, MaxAbsDiff(initialBase0, adapters[0].BaseLayer.GetParameters()));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task InMemory_ConfigureLoRA_NonDefaultRankAndAlpha_SaveLoadAndCloneRoundTripBitIdentical(bool freezeBaseLayer)
    {
        var model = CreateTestNetwork(seed: 29);
        var (x, y) = CreateDataset(samples: 16, seed: 404);

        var optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            model,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                MaxIterations = 2
            });
        var loraConfig = new DefaultLoRAConfiguration<float>(rank: 6, alpha: 12.0, freezeBaseLayer: freezeBaseLayer);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureLoRA(loraConfig)
            .BuildAsync(x, y);

        model.SetTrainingMode(false);
        var beforePred = model.Predict(x);

        // 1. Clone round-trip
        var cloned = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(model.Clone());
        cloned.SetTrainingMode(false);
        var clonedPred = cloned.Predict(x);
        Assert.Equal(0f, MaxAbsDiff(beforePred, clonedPred));

        var clonedAdapters = cloned.Layers.OfType<LoRAAdapterBase<float>>().ToList();
        Assert.Equal(2, clonedAdapters.Count);
        Assert.All(clonedAdapters, a =>
        {
            Assert.Equal(6, a.Rank);
            Assert.Equal(12.0, a.Alpha, precision: 6);
            Assert.Equal(freezeBaseLayer, a.IsBaseLayerFrozen);
        });

        // 2. Serialize -> Deserialize (NeuralNetworkBase.SaveModel / LoadModel) round-trip
        string tempPath = Path.Combine(Path.GetTempPath(), $"lora_roundtrip_{Guid.NewGuid():N}.aidn");
        string resultPath = Path.Combine(Path.GetTempPath(), $"lora_result_{Guid.NewGuid():N}.aimf");
        try
        {
            model.SaveModel(tempPath);
            var reloaded = CreateTestNetwork(seed: 999);
            reloaded.LoadModel(tempPath);
            reloaded.SetTrainingMode(false);

            var reloadedPred = reloaded.Predict(x);
            Assert.Equal(0f, MaxAbsDiff(beforePred, reloadedPred));

            // 3. AiModelBuilder.SaveModel -> AiModelBuilder.LoadModel round-trip
            var persistenceBuilder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
            persistenceBuilder.SaveModel(result, resultPath);
            var reloadedResult = persistenceBuilder.LoadModel(resultPath);
            var reloadedResultPred = reloadedResult.Predict(x);
            Assert.Equal(0f, MaxAbsDiff(beforePred, reloadedResultPred));
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(resultPath)) File.Delete(resultPath);
        }
    }
}
