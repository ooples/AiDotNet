#if NET5_0_OR_GREATER
using AiDotNet.ActivationFunctions;
using AiDotNet.Caching;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

// A recycled evaluation snapshot must hold the same state a fresh DeepCopy of the live model would: the parameters
// and every buffer that changes in training (batch normalization's running statistics), or a snapshot that becomes
// the best solution predicts with statistics from an earlier epoch.
public class SnapshotRecyclingStateTests
{
    private sealed class ProbeAdam : AdamOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public ProbeAdam(IFullModel<float, Tensor<float>, Tensor<float>> model, IModelCache<float, Tensor<float>, Tensor<float>> cache)
            : base(model, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { ModelCache = cache })
        {
        }

        public IFullModel<float, Tensor<float>, Tensor<float>> Snapshot(IFullModel<float, Tensor<float>, Tensor<float>> model)
            => SnapshotSolution(model);
    }

    private static NeuralNetwork<float> Model()
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 6,
            outputSize: 3,
            layers: new List<ILayer<float>>
            {
                new FullyConnectedLayer<float>(6, 5, new ReLUActivation<float>()),
                new BatchNormalizationLayer<float>(),
                new FullyConnectedLayer<float>(5, 3, (IActivationFunction<float>?)null),
            })
        { RandomSeed = 13 };
        var model = new NeuralNetwork<float>(architecture);
        model.Predict(new Tensor<float>(new[] { 4, 6 }));
        return model;
    }

    private static Tensor<float> Batch(int seed, int rows, int columns)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(new[] { rows, columns });
        for (int i = 0; i < t.Length; i++) t[i] = (float)(rng.NextDouble() * 4 - 1);
        return t;
    }

    [Fact]
    public void ARecycledSnapshot_PredictsLikeAFreshCopyOfTheLiveModel()
    {
        var model = Model();
        var cache = new DefaultModelCache<float, Tensor<float>, Tensor<float>>(1);
        var optimizer = new ProbeAdam(model, cache);

        var s1 = optimizer.Snapshot(model);
        cache.CacheStepData("k1", new OptimizationStepData<float, Tensor<float>, Tensor<float>> { Solution = s1 });
        var s2 = optimizer.Snapshot(model);
        cache.CacheStepData("k2", new OptimizationStepData<float, Tensor<float>, Tensor<float>> { Solution = s2 });   // evicts s1

        // Training moves the parameters and the running statistics.
        for (int i = 0; i < 5; i++) model.Train(Batch(i, 8, 6), Batch(100 + i, 8, 3));

        var recycled = optimizer.Snapshot(model);
        Assert.Same(s1, recycled);
        var fresh = model.DeepCopy();

        var probe = Batch(999, 4, 6);
        Assert.Equal(fresh.Predict(probe).ToArray(), recycled.Predict(probe).ToArray());
    }
}
#endif
