using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Caching;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

// As a run ends, a gradient-based optimizer empties the model cache it created itself (its entries pin model
// snapshots), but leaves a cache the caller supplied through the options as it was.
public class RunEndModelCacheReleaseTests
{
    private const int Inputs = 8, Classes = 3, Samples = 48, Batch = 16;
    private const string SentinelKey = "caller-entry";

    private sealed class CacheProbeAdam : AdamOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public CacheProbeAdam(IFullModel<float, Tensor<float>, Tensor<float>> model,
            AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> options)
            : base(model, options)
        {
        }

        public IModelCache<float, Tensor<float>, Tensor<float>> Cache => ModelCache;
    }

    private static AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> Options() => new()
    {
        InitialLearningRate = 1e-2,
        MaxIterations = 4,
        BatchSize = Batch,
        UseEarlyStopping = false,
        Tolerance = 0,
    };

    private static NeuralNetwork<float> Mlp()
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: Inputs,
            outputSize: Classes,
            layers: new List<ILayer<float>>
            {
                new FullyConnectedLayer<float>(Inputs, 12, new ReLUActivation<float>()),
                new FullyConnectedLayer<float>(12, Classes, new SoftmaxActivation<float>()),
            })
        { RandomSeed = 5 };
        return new NeuralNetwork<float>(architecture);
    }

    private static OptimizationInputData<float, Tensor<float>, Tensor<float>> Data()
    {
        var rng = new Random(7);
        Tensor<float> X(int n)
        {
            var x = new Tensor<float>(new[] { n, Inputs });
            for (int r = 0; r < n; r++)
                for (int c = 0; c < Inputs; c++) x[r, c] = (float)(rng.NextDouble() - 0.5 + (c % Classes == r % Classes ? 1 : 0));
            return x;
        }
        Tensor<float> Y(int n)
        {
            var y = new Tensor<float>(new[] { n, Classes });
            for (int r = 0; r < n; r++) y[r, r % Classes] = 1f;
            return y;
        }
        return new OptimizationInputData<float, Tensor<float>, Tensor<float>>
        {
            XTrain = X(Samples), YTrain = Y(Samples),
            XValidation = X(Batch), YValidation = Y(Batch),
            XTest = X(Batch), YTest = Y(Batch),
        };
    }

    [Fact]
    public void CallerSuppliedCache_KeepsItsEntries_AfterOptimize()
    {
        var cache = new DefaultModelCache<float, Tensor<float>, Tensor<float>>();
        var sentinel = new OptimizationStepData<float, Tensor<float>, Tensor<float>>();
        cache.CacheStepData(SentinelKey, sentinel);
        var options = Options();
        options.ModelCache = cache;
        var optimizer = new CacheProbeAdam(Mlp(), options);

        optimizer.Optimize(Data());

        Assert.Same(cache, optimizer.Cache);
        Assert.Same(sentinel, cache.GetCachedStepData(SentinelKey));
    }

    [Fact]
    public void CallerSuppliedCache_NoLongerReportsEvictionsToTheOptimizer_AfterOptimize()
    {
        // The eviction callback holds the optimizer, its model and its state; a cache the caller keeps must not.
        var cache = new DefaultModelCache<float, Tensor<float>, Tensor<float>>();
        var options = Options();
        options.ModelCache = cache;
        var optimizer = new CacheProbeAdam(Mlp(), options);

        optimizer.Optimize(Data());

        Assert.Null(cache.EvictedUnheld);
    }

    [Fact]
    public void CallerSuppliedCache_KeepsItsEntries_AfterRestoringACheckpointOfAnOptimizerThatOwnedItsCache()
    {
        // The restore keeps the live cache, so it must keep the live ownership too: taking the checkpoint's ("owned")
        // made the run end empty the caller's cache.
        var cache = new DefaultModelCache<float, Tensor<float>, Tensor<float>>();
        var sentinel = new OptimizationStepData<float, Tensor<float>, Tensor<float>>();
        cache.CacheStepData(SentinelKey, sentinel);
        var options = Options();
        options.ModelCache = cache;
        var optimizer = new CacheProbeAdam(Mlp(), options);
        var owning = new CacheProbeAdam(Mlp(), Options());

        optimizer.Deserialize(owning.Serialize());
        optimizer.Optimize(Data());

        Assert.Same(cache, optimizer.Cache);
        Assert.Same(sentinel, cache.GetCachedStepData(SentinelKey));
    }

    [Fact]
    public void Optimizer_DoesNotKeepItsLastTrainingSetAlive_AfterOptimize()
    {
        // The optimizer remembers which training set its fit ran over only to tell a new fit from the same one; holding
        // that set strongly kept XTrain, YTrain and the rest alive for as long as the optimizer.
        var optimizer = new CacheProbeAdam(Mlp(), Options());
        var trainingSet = OptimizeOnFreshData(optimizer);

        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        Assert.False(trainingSet.IsAlive);
        GC.KeepAlive(optimizer);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference OptimizeOnFreshData(CacheProbeAdam optimizer)
    {
        var data = Data();
        optimizer.Optimize(data);
        return new WeakReference(data);
    }

    [Fact]
    public void OptimizerCreatedCache_IsEmptied_AfterOptimize()
    {
        var optimizer = new CacheProbeAdam(Mlp(), Options());
        var sentinel = new OptimizationStepData<float, Tensor<float>, Tensor<float>>();
        optimizer.Cache.CacheStepData(SentinelKey, sentinel);

        optimizer.Optimize(Data());

        Assert.Null(optimizer.Cache.GetCachedStepData(SentinelKey));
    }
}
