using System.Diagnostics;
using AiDotNet.CausalDiscovery.Bayesian;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.CausalDiscovery.DeepLearning;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Data.Structures;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies cooperative <see cref="BuildCancellation"/> handling in iterative
/// MetaLearning and CausalDiscovery algorithms.
/// </summary>
public class MetaAndCausalBuildCancellationTests
{
    private static Matrix<double> CreateCausalData(int rows = 40, int cols = 4)
    {
        var rng = new Random(42);
        var data = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            data[i, 0] = rng.NextDouble() * 2.0 - 1.0;
            for (int j = 1; j < cols; j++)
            {
                data[i, j] = 0.8 * data[i, j - 1] + (rng.NextDouble() * 0.4 - 0.2);
            }
        }
        return data;
    }

    private static MetaLearningTask<double, Matrix<double>, Vector<double>> CreateMetaTask(int seed)
    {
        var rng = new Random(seed);
        var sx = new Matrix<double>(4, 3);
        var sy = new Vector<double>(4);
        var qx = new Matrix<double>(4, 3);
        var qy = new Vector<double>(4);
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                sx[i, j] = rng.NextDouble();
                qx[i, j] = rng.NextDouble();
            }
            sy[i] = i % 2;
            qy[i] = i % 2;
        }
        return new MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = sx,
            SupportSetY = sy,
            QuerySetX = qx,
            QuerySetY = qy,
            NumWays = 2,
            NumShots = 2,
            NumQueryPerClass = 2,
            Name = $"task-{seed}"
        };
    }

    [Fact]
    public void MetaLearner_Train_CancelsPromptlyMidRun()
    {
        var task1 = CreateMetaTask(1);
        var baseModel = new MultipleRegression<double>();
        baseModel.Train(task1.SupportInput, task1.SupportOutput);
        var dataLoader = new TestEpisodicDataLoader<double, Matrix<double>, Vector<double>>(
            new[] { task1, CreateMetaTask(2) }, 2, 2, 2, 2);
        var options = new MAMLOptions<double, Matrix<double>, Vector<double>>(baseModel)
        {
            DataLoader = dataLoader,
            NumMetaIterations = 100_000,
            MetaBatchSize = 2,
            AdaptationSteps = 5,
            InnerLearningRate = 0.01,
            OuterLearningRate = 0.01
        };
        var learner = new MAMLAlgorithm<double, Matrix<double>, Vector<double>>(options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => learner.Train());
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }

    [Fact]
    public void MetaLearner_Evaluate_CancelsWhenPreCancelled()
    {
        var baseModel = new MultipleRegression<double>();
        var dataLoader = new TestEpisodicDataLoader<double, Matrix<double>, Vector<double>>(
            new[] { CreateMetaTask(1), CreateMetaTask(2) }, 2, 2, 2, 2);
        var options = new MAMLOptions<double, Matrix<double>, Vector<double>>(baseModel)
        {
            DataLoader = dataLoader,
            NumMetaIterations = 10,
            MetaBatchSize = 2,
            AdaptationSteps = 2
        };
        var learner = new MAMLAlgorithm<double, Matrix<double>, Vector<double>>(options);
        var batch = new TaskBatch<double, Matrix<double>, Vector<double>>(
            new IMetaLearningTask<double, Matrix<double>, Vector<double>>[] { CreateMetaTask(1), CreateMetaTask(2) });

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => learner.Evaluate(batch));
            Assert.Throws<OperationCanceledException>(() => learner.Evaluate(10));
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }

    [Fact]
    public void CausalDiscovery_NOTEARSLinear_CancelsPromptlyMidRun()
    {
        var data = CreateCausalData(rows: 40, cols: 4);
        var algo = new NOTEARSLinear<double>(new CausalDiscoveryOptions { MaxIterations = 50_000 });

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => algo.DiscoverStructure(data));
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }

    [Fact]
    public void CausalDiscovery_GOLEM_CancelsPromptlyMidRun()
    {
        var data = CreateCausalData(rows: 40, cols: 4);
        var algo = new GOLEMAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = 50_000 });

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => algo.DiscoverStructure(data));
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }

    [Fact]
    public void CausalDiscovery_OrderMCMC_CancelsPromptlyMidRun()
    {
        var data = CreateCausalData(rows: 40, cols: 4);
        var algo = new OrderMCMCAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = 500_000 });

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => algo.DiscoverStructure(data));
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }

    [Fact]
    public void CausalDiscovery_AVICI_CancelsPromptlyMidRun()
    {
        var data = CreateCausalData(rows: 40, cols: 4);
        var algo = new AVICIAlgorithm<double>(new CausalDiscoveryOptions { MaxEpochs = 50_000 });

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => algo.DiscoverStructure(data));
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }

    [Fact]
    public void CausalDiscovery_DYNOTEARS_CancelsPromptlyMidRun()
    {
        var data = CreateCausalData(rows: 200, cols: 12);
        var algo = new DYNOTEARSAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = 50_000 });

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => algo.DiscoverStructure(data));
        }
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed.TotalMilliseconds:F0}ms.");
    }
}
