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

// A gradient-based optimizer reuses an evaluation snapshot the model cache evicted, copying the live state into it
// instead of a fresh DeepCopy. It must never reuse the best solution, nor a snapshot the cache handed out.
public class SnapshotRecyclingTests
{
    private sealed class ProbeAdam : AdamOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public ProbeAdam(IFullModel<float, Tensor<float>, Tensor<float>> model, IModelCache<float, Tensor<float>, Tensor<float>> cache)
            : base(model, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { ModelCache = cache })
        {
        }

        public IFullModel<float, Tensor<float>, Tensor<float>> Snapshot(IFullModel<float, Tensor<float>, Tensor<float>> model)
            => SnapshotSolution(model);

        public void RecordBest(IFullModel<float, Tensor<float>, Tensor<float>> solution, float fitness,
            ref OptimizationStepData<float, Tensor<float>, Tensor<float>> best)
            => UpdateBestSolution(new OptimizationStepData<float, Tensor<float>, Tensor<float>>
            {
                Solution = solution,
                FitnessScore = fitness,
            }, ref best);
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
                new FullyConnectedLayer<float>(5, 3, (IActivationFunction<float>?)null),
            })
        { RandomSeed = 11 };
        var model = new NeuralNetwork<float>(architecture);
        model.Predict(new Tensor<float>(new[] { 2, 6 }));
        return model;
    }

    private static float[] Parameters(IFullModel<float, Tensor<float>, Tensor<float>> model)
        => ((IParameterizable<float, Tensor<float>, Tensor<float>>)model).GetParameters().ToArray();

    private static void Shift(NeuralNetwork<float> model, float by)
    {
        var p = model.GetParameters();
        var next = new Vector<float>(p.Length);
        for (int i = 0; i < p.Length; i++) next[i] = p[i] + by;
        model.SetParameters(next);
    }

    private static OptimizationStepData<float, Tensor<float>, Tensor<float>> Step(IFullModel<float, Tensor<float>, Tensor<float>> s)
        => new() { Solution = s };

    [Fact]
    public void AnEvictedUnheldSnapshotIsReused_TheBestAndAHeldOneNeverAre()
    {
        var model = Model();
        var cache = new DefaultModelCache<float, Tensor<float>, Tensor<float>>(1);
        var optimizer = new ProbeAdam(model, cache);
        var best = new OptimizationStepData<float, Tensor<float>, Tensor<float>>();

        // The best solution, evicted: never reused.
        var s1 = optimizer.Snapshot(model);
        cache.CacheStepData("k1", Step(s1));
        optimizer.RecordBest(s1, 1f, ref best);
        var bestValues = Parameters(s1);
        Shift(model, .5f);
        var s2 = optimizer.Snapshot(model);
        cache.CacheStepData("k2", Step(s2));   // evicts k1 (the best)
        Shift(model, .5f);
        var s3 = optimizer.Snapshot(model);
        Assert.NotSame(s1, s3);
        Assert.Same(s1, best.Solution);
        Assert.Equal(bestValues, Parameters(s1));

        // An unheld, non-best snapshot, evicted: the next snapshot reuses it, holding the live state.
        cache.CacheStepData("k3", Step(s3));   // evicts k2 (s2: unheld, not best)
        Shift(model, .5f);
        var s4 = optimizer.Snapshot(model);
        Assert.Same(s2, s4);
        Assert.Equal(Parameters(model), Parameters(s4));
        Assert.Equal(bestValues, Parameters(s1));

        // A snapshot the cache handed out, evicted: never reused.
        var held = cache.GetCachedStepData("k3");
        Assert.NotNull(held);
        var heldValues = Parameters(s3);
        cache.CacheStepData("k4", Step(s4));   // evicts k3 (s3: handed out)
        Shift(model, .5f);
        var s5 = optimizer.Snapshot(model);
        Assert.NotSame(s3, s5);
        Assert.Equal(heldValues, Parameters(s3));
        Assert.Equal(Parameters(model), Parameters(s5));
        Assert.Equal(bestValues, Parameters(s1));
    }
}
#endif
