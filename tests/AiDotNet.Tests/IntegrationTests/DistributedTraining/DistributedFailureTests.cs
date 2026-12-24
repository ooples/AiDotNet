using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// When one process of a build fails, the others stop with an error that names it and its cause. A process that
/// was left waiting would report a timeout.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class DistributedFailureTests : IDisposable
{
    private const string Cause = "deliberate failure";

    private readonly IEngine _savedEngine = AiDotNetEngine.Current;

    public DistributedFailureTests() => AiDotNetEngine.Current = new CpuEngine();

    public void Dispose() => AiDotNetEngine.Current = _savedEngine;

    /// <summary>Where a process fails, and how often. The copies a search makes of a model share it.</summary>
    private sealed class Plan
    {
        private int _remaining;

        public Plan(string? phase, int times = int.MaxValue)
        {
            Phase = phase;
            _remaining = times;
        }

        public string? Phase { get; }

        public void Reach(string phase)
        {
            if (phase == Phase && Interlocked.Decrement(ref _remaining) >= 0) throw new ArithmeticException(Cause);
        }
    }

    private static async Task<Recording> BuildAsync(int rank, string group, Plan plan, bool searches, bool streams = false)
    {
        var x = new Matrix<double>(48, 2);
        var y = new Vector<double>(48);
        for (int i = 0; i < y.Length; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        var backend = new InMemoryCommunicationBackend<double>(rank, 2, group);
        backend.Initialize();
        try
        {
            var model = new FailingModel(plan);
            var search = new Recording(plan);
            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(new AdamOptimizer<double, Matrix<double>, Vector<double>>(
                    model, new AdamOptimizerOptions<double, Matrix<double>, Vector<double>>
                    {
                        InitialLearningRate = 0.01, MaxIterations = 3, BatchSize = 8, UseEarlyStopping = false, Seed = 5,
                    }))
                .ConfigurePreprocessing(new FailingTransformer(plan))
                .ConfigureDistributedTraining(backend, DistributedStrategy.DDP);
            builder = streams
                ? builder.ConfigureDataLoader(
                    new StreamingDataLoader<double, Matrix<double>, Vector<double>>(
                        sampleCount: y.Length,
                        sampleReader: (row, _) =>
                        {
                            plan.Reach("reading");
                            return Task.FromResult((
                                new Matrix<double>(new[,] { { x[row, 0], x[row, 1] } }), new Vector<double>(new[] { y[row] })));
                        },
                        batchSize: 8, prefetchCount: 1, numWorkers: 1),
                    new StreamingTrainingOptions<double, Matrix<double>, Vector<double>> { Seed = 5, MaxSteps = 4 })
                : builder.ConfigureDataLoader(new FailingLoader(x, y, plan));
            if (searches)
            {
                var space = new HyperparameterSearchSpace();
                space.AddCategorical("learning_rate", new object[] { 0.01, 0.02 });
                builder = builder.ConfigureHyperparameterOptimizer(search, space, 2);
            }

            await builder.BuildAsync();
            return search;
        }
        finally
        {
            backend.Shutdown();
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("loading", 0, false)]
    [InlineData("loading", 1, false)]
    [InlineData("preparation", 0, false)]
    [InlineData("preparation", 1, false)]
    [InlineData("training", 0, false)]
    [InlineData("training", 1, false)]
    [InlineData("evaluation", 0, false)]
    [InlineData("evaluation", 1, false)]
    [InlineData("search", 0, true)]
    [InlineData("training", 0, true)]
    [InlineData("training", 1, true)]
    public async Task EveryProcess_LearnsWhichOneFailedAndWhy(string phase, int failing, bool searches)
    {
        string group = Guid.NewGuid().ToString("N");
        var errors = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(
            () => Assert.ThrowsAnyAsync<Exception>(
                () => BuildAsync(rank, group, new Plan(rank == failing ? phase : null), searches)))));
        Assert.All(errors, error => Assert.Contains(Cause, error.Message));
        Assert.Contains($"Process {failing} failed", errors[1 - failing].Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData("reading", 0)]
    [InlineData("reading", 1)]
    [InlineData("preparation", 0)]
    [InlineData("preparation", 1)]
    [InlineData("training", 0)]
    [InlineData("training", 1)]
    public async Task EveryStreamingProcess_LearnsWhichOneFailedAndWhy(string phase, int failing)
    {
        string group = Guid.NewGuid().ToString("N");
        var errors = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(
            () => Assert.ThrowsAnyAsync<Exception>(() => BuildAsync(
                rank, group, new Plan(rank == failing ? phase : null), searches: false, streams: true)))));
        Assert.All(errors, error => Assert.Contains(Cause, error.Message));
        Assert.Contains($"Process {failing} failed", errors[1 - failing].Message);
    }

    [Fact(Timeout = 120000)]
    public async Task StreamingProcessesWithoutAFailure_Finish()
    {
        string group = Guid.NewGuid().ToString("N");
        await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(
            () => BuildAsync(rank, group, new Plan(null), searches: false, streams: true))));
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task ATrialThatFailsOnOneProcess_FailsOnAll_AndTheSearchGoesOn(int failing)
    {
        string group = Guid.NewGuid().ToString("N");
        var searches = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(
            () => BuildAsync(rank, group, new Plan(rank == failing ? "training" : null, times: 1), searches: true))));
        Assert.Equal(new[] { TrialStatus.Failed, TrialStatus.Complete }, searches[0].Ran.Select(trial => trial.Status));
    }

    private sealed class FailingModel : LinearVectorModel, IGradientComputable<double, Matrix<double>, Vector<double>>
    {
        private readonly Plan _plan;
        private bool _computesGradients;

        public FailingModel(Plan plan)
            : base(2) => _plan = plan;

        Vector<double> IGradientComputable<double, Matrix<double>, Vector<double>>.ComputeGradients(
            Matrix<double> input, Vector<double> target, ILossFunction<double>? lossFunction)
        {
            _plan.Reach("training");
            _computesGradients = true;
            try
            {
                return ComputeGradients(input, target, lossFunction);
            }
            finally
            {
                _computesGradients = false;
            }
        }

        void IGradientComputable<double, Matrix<double>, Vector<double>>.ApplyGradients(
            Vector<double> gradients, double learningRate) => ApplyGradients(gradients, learningRate);

        public override Vector<double> Predict(Matrix<double> input)
        {
            if (!_computesGradients) _plan.Reach("evaluation");
            return base.Predict(input);
        }

        public override IFullModel<double, Matrix<double>, Vector<double>> DeepCopy() => WithParameters(GetParameters());

        public override IFullModel<double, Matrix<double>, Vector<double>> WithParameters(Vector<double> parameters)
        {
            var copy = new FailingModel(_plan);
            copy.SetParameters(parameters);
            return copy;
        }
    }

    private sealed class FailingLoader : InMemoryDataLoader<double, Matrix<double>, Vector<double>>
    {
        private readonly Plan _plan;

        public FailingLoader(Matrix<double> x, Vector<double> y, Plan plan)
            : base(x, y) => _plan = plan;

        protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
        {
            _plan.Reach("loading");
            return base.LoadDataCoreAsync(cancellationToken);
        }
    }

    private sealed class FailingTransformer : TransformerBase<double, Matrix<double>, Matrix<double>>
    {
        private readonly Plan _plan;

        public FailingTransformer(Plan plan) => _plan = plan;

        public override bool SupportsInverseTransform => false;

        protected override void FitCore(Matrix<double> data) => _plan.Reach("preparation");

        protected override Matrix<double> TransformCore(Matrix<double> data) => data;
    }

    private sealed class Recording : GridSearchOptimizer<double, Matrix<double>, Vector<double>>
    {
        private readonly Plan _plan;

        public Recording(Plan plan)
            : base(maximize: false) => _plan = plan;

        public List<HyperparameterTrial<double>> Ran { get; private set; } = new();

        public override HyperparameterOptimizationResult<double> Optimize(
            Func<Dictionary<string, object>, double> objectiveFunction, HyperparameterSearchSpace searchSpace, int nTrials)
        {
            _plan.Reach("search");
            var result = base.Optimize(objectiveFunction, searchSpace, nTrials);
            Ran = result.AllTrials;
            return result;
        }
    }
}

/// <summary>Barriers that follow each other without a pause hold every process back until all have arrived.</summary>
public class InMemoryBarrierTests
{
    [Theory(Timeout = 120000)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task ConsecutiveBarriers_KeepTheProcessesTogether(int processes)
    {
        const int Rounds = 2000;
        string group = Guid.NewGuid().ToString("N");
        var arrived = new int[Rounds];
        await Task.WhenAll(Enumerable.Range(0, processes).Select(rank => Task.Factory.StartNew(() =>
        {
            var backend = new InMemoryCommunicationBackend<double>(rank, processes, group);
            backend.Initialize();
            try
            {
                for (int round = 0; round < Rounds; round++)
                {
                    Interlocked.Increment(ref arrived[round]);
                    backend.Barrier();
                    Assert.Equal(processes, Volatile.Read(ref arrived[round]));
                }
            }
            finally
            {
                backend.Shutdown();
            }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)));
    }
}
