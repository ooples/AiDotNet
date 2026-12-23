using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActiveLearning.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Models;

/// <summary>
/// Each of the builder's ways to stop training works when it is the only one configured.
/// </summary>
public class BuilderStopsTrainingTests
{
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var random = new Random(3);
        var x = new Matrix<double>(80, 4);
        var y = new Vector<double>(80);
        for (int i = 0; i < x.Rows; i++)
        {
            y[i] = i % 2;
            for (int j = 0; j < x.Columns; j++) x[i, j] = 0.3 * (j + 1) * y[i] + random.NextDouble();
        }

        return (x, y);
    }

    private static LogisticRegression<double> SlowModel(IFunctionOptimizer<double>? solver = null) => new(new LogisticRegressionOptions<double>
    {
        SolverType = solver is null ? LogisticSolverType.Lbfgs : LogisticSolverType.Custom,
        Solver = solver, Tolerance = 1e-10, MaxIterations = 200, Alpha = 0.01,
    });

    private static void StoppedAfter(int iterations, AiModelResult<double, Matrix<double>, Vector<double>> result, string reason)
    {
        Assert.True(result.EarlyStopTriggered);
        Assert.Contains(reason, result.StopReason ?? string.Empty, StringComparison.Ordinal);
        Assert.Equal(iterations, result.FitReport?.IterationCount);
        Assert.Equal(SolverStopReason.StoppedByCallback, result.FitReport?.StopReason);
    }

    [Fact]
    public void AStoppingCriterionAlone_StopsTraining()
    {
        var (x, y) = Data();
        var criterion = new StopAfter(3);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(SlowModel()).ConfigureStoppingCriterion(criterion).Build(x, y);
        StoppedAfter(3, result, "stopping criterion");
    }

    [Fact]
    public async Task ACancellationTokenAlone_StopsTraining()
    {
        var (x, y) = Data();
        using var source = new CancellationTokenSource();
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(SlowModel(new CancellingSolver(source, 4))).BuildAsync(x, y, source.Token);
        StoppedAfter(4, result, "cancellation requested");
    }

    [Fact]
    public void ACallbackAlone_StopsTraining_AndSeesTheObjective()
    {
        var (x, y) = Data();
        int seen = 0;
        double last = double.PositiveInfinity;
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(SlowModel())
            .ConfigureTrainingCallback(progress =>
            {
                Assert.Equal(seen++, progress.Epoch);
                Assert.Equal(200, progress.TotalEpochs);
                Assert.True(progress.Loss <= last);
                last = progress.Loss;
                return seen < 2;
            })
            .Build(x, y);
        StoppedAfter(2, result, "training callback");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AModelVeto_IsReportedAndTheCallbackIsRestored(bool watch)
    {
        var (x, y) = Data();
        var model = SlowModel();
        int own = 0, builder = 0;
        model.TrainingEpochCallback = _ => ++own < 2;
        var original = model.TrainingEpochCallback;
        var build = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(model);
        if (watch) build.ConfigureTrainingCallback(_ => { builder++; return true; });

        var result = build.Build(x, y);

        StoppedAfter(2, result, "model training callback");
        Assert.Equal(2, own);
        Assert.Equal(watch ? 2 : 0, builder);
        Assert.Same(original, model.TrainingEpochCallback);
    }

    [Fact]
    public async Task ATokenThatIsNotCancelled_ChangesNothing()
    {
        var (x, y) = Data();
        using var source = new CancellationTokenSource();
        int own = 0;
        var watched = SlowModel();
        watched.TrainingEpochCallback = _ => ++own > 0;
        var plain = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(SlowModel()).Build(x, y);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(watched).BuildAsync(x, y, source.Token);

        Assert.False(result.EarlyStopTriggered);
        Assert.Equal(plain.Predict(x).ToArray(), result.Predict(x).ToArray());
        Assert.Equal(plain.FitReport?.IterationCount, result.FitReport?.IterationCount);

        // The callback the caller put on the model still runs next to the builder's.
        Assert.Equal(result.FitReport?.IterationCount, own);
    }

    private sealed class StopAfter : IStoppingCriterion<double>
    {
        private readonly int _iterations;

        public StopAfter(int iterations) => _iterations = iterations;

        public string Name => "Stop after";

        public string Description => "Stops after a number of iterations.";

        public bool ShouldStop(ActiveLearningContext<double> context) => context.CurrentIteration + 1 >= _iterations;

        public double GetProgress(ActiveLearningContext<double> context) => 0.0;

        public void Reset()
        {
        }
    }

    // Gradient descent that cancels the token itself, so the moment does not depend on timing.
    private sealed class CancellingSolver : IFunctionOptimizer<double>, IConstrainedFunctionOptimizer<double>
    {
        private readonly CancellationTokenSource _source;
        private readonly int _cancelAt;

        public CancellingSolver(CancellationTokenSource source, int cancelAt)
        {
            _source = source;
            _cancelAt = cancelAt;
        }

        public bool SupportsL1Penalty => false;

        public bool SupportsBounds => false;

        public Vector<double> Minimize(
            Vector<double> initialParameters, Func<Vector<double>, (double objective, Vector<double> gradient)> objectiveAndGradient,
            int maxIterations, double tolerance)
            => throw new InvalidOperationException("The model must use the constrained interface.");

        public FunctionMinimizationResult<double> Minimize(
            Vector<double> initialParameters, Func<Vector<double>, (double objective, Vector<double> gradient)> smoothObjectiveAndGradient,
            Vector<double> l1Penalties, Vector<double>? lowerBounds, Vector<double>? upperBounds, int maxIterations, double tolerance,
            Func<int, double, bool>? onIteration = null)
        {
            var point = initialParameters.Clone();
            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                var gradient = smoothObjectiveAndGradient(point).gradient;
                for (int u = 0; u < point.Length; u++) point[u] -= 0.5 * gradient[u];
                if (iteration + 1 == _cancelAt) _source.Cancel();
                if (onIteration is not null && !onIteration(iteration, smoothObjectiveAndGradient(point).objective))
                {
                    return new(point, iteration + 1, stopReason: SolverStopReason.StoppedByCallback);
                }
            }

            return new(point, maxIterations, stopReason: SolverStopReason.IterationLimit);
        }
    }
}
