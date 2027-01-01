using System.Diagnostics;
using AiDotNet.CrossValidators;
using AiDotNet.Helpers;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies cooperative <see cref="BuildCancellation.ThrowIfRequested"/> in cross-validators and
/// hyperparameter optimizers stops promptly (&lt;2s) when cancelled.
/// </summary>
public class CrossValidationAndHpoCancellationTests
{
    private static (Matrix<double> X, Vector<double> Y) CreateLinearData(int rows = 40, int cols = 1)
    {
        var random = new Random(42);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
                x[r, c] = random.NextDouble() * 10.0;
            y[r] = 2.0 * x[r, 0] + 1.0;
        }
        return (x, y);
    }

    private static HyperparameterSearchSpace CreateSearchSpace()
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("lr", 0.001, 0.1);
        space.AddInteger("depth", 1, 20);
        return space;
    }

    [Fact]
    public void KFoldCrossValidator_CancelsPromptlyBetweenFolds()
    {
        var (x, y) = CreateLinearData(40, 1);
        using var cts = new CancellationTokenSource();
        int trainCalls = 0;
        var model = new CancellingRegressionModel(cts, () => trainCalls++);
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(model);
        var validator = new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
            new CrossValidationOptions { NumberOfFolds = 10, Seed = 42 });

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => validator.Validate(model, x, y, optimizer));
        }
        sw.Stop();

        Assert.Equal(1, trainCalls);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}");
    }

    [Fact]
    public void NestedCrossValidator_CancelsPromptly()
    {
        var (x, y) = CreateLinearData(40, 1);
        using var cts = new CancellationTokenSource();
        int innerCalls = 0;
        int selectorCalls = 0;
        var model = new SimpleRegression<double>();
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(model);
        var outer = new CancellingOuterValidator(cts);
        var inner = new CountingInnerValidator(() => innerCalls++);
        var nested = new NestedCrossValidator<double, Matrix<double>, Vector<double>>(
            outer,
            inner,
            res =>
            {
                selectorCalls++;
                return res.FoldResults[0].Model ?? model;
            });

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => nested.Validate(model, x, y, optimizer));
        }
        sw.Stop();

        Assert.Equal(0, innerCalls);
        Assert.Equal(0, selectorCalls);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}");
    }

    [Theory]
    [InlineData("RandomSearch")]
    [InlineData("GridSearch")]
    [InlineData("Bayesian")]
    [InlineData("ASHA")]
    [InlineData("Hyperband")]
    [InlineData("PBT")]
    public void HyperparameterOptimizer_CancelsPromptlyBetweenTrials(string optimizerKind)
    {
        HyperparameterOptimizerBase<double, Matrix<double>, Vector<double>> optimizer = optimizerKind switch
        {
            "RandomSearch" => new RandomSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, seed: 42),
            "GridSearch" => new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: true),
            "Bayesian" => new AiDotNet.HyperparameterOptimization.BayesianOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, nInitialPoints: 2, seed: 42),
            "ASHA" => new ASHAOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, minResource: 1, maxResource: 9, reductionFactor: 3, seed: 42),
            "Hyperband" => new HyperbandOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, minResource: 1, maxResource: 9, reductionFactor: 3, seed: 42),
            "PBT" => new PopulationBasedTrainingOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, populationSize: 4, readyInterval: 2, seed: 42),
            _ => throw new ArgumentOutOfRangeException(nameof(optimizerKind))
        };

        var space = CreateSearchSpace();
        using var cts = new CancellationTokenSource();
        int evaluations = 0;

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => optimizer.Optimize(
                _ =>
                {
                    evaluations++;
                    cts.Cancel();
                    return 1.0;
                },
                space,
                nTrials: 10000));
        }
        sw.Stop();

        Assert.Equal(1, evaluations);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"{optimizerKind} took {sw.Elapsed} to cancel");
    }

    [Fact]
    public void HyperparameterOptimizer_TrialCancellationDoesNotCancelTheSearch()
    {
        var optimizer = new RandomSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, seed: 42);
        int evaluations = 0;
        var result = optimizer.Optimize(_ =>
        {
            if (++evaluations == 1) throw new OperationCanceledException();
            return 1.0;
        }, CreateSearchSpace(), nTrials: 2);

        Assert.Equal(1, result.FailedTrials);
        Assert.Equal(1, result.CompletedTrials);
    }

    [Fact]
    public void Hyperband_PreservesCompletedTrialsWhenCancelledWithinBracket()
    {
        var optimizer = new HyperbandOptimizer<double, Matrix<double>, Vector<double>>(
            maximize: true, minResource: 1, maxResource: 9, reductionFactor: 3, seed: 42);
        using var cts = new CancellationTokenSource();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => optimizer.Optimize(_ =>
            {
                cts.Cancel();
                return 1.0;
            }, CreateSearchSpace(), nTrials: 10));
        }

        Assert.Single(optimizer.GetAllTrials());
    }

    [Fact]
    public void HyperparameterOptimizer_PropagatesOperationCanceledFromObjective()
    {
        var optimizer = new RandomSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: true, seed: 42);
        var space = CreateSearchSpace();
        using var cts = new CancellationTokenSource();
        int evaluations = 0;

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            var expected = new OperationCanceledException(cts.Token);
            var actual = Assert.Throws<OperationCanceledException>(() => optimizer.Optimize(
                _ =>
                {
                    evaluations++;
                    cts.Cancel();
                    throw expected;
                },
                space,
                nTrials: 100));
            Assert.Same(expected, actual);
        }
        sw.Stop();

        Assert.Equal(1, evaluations);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}");
    }

    private sealed class CancellingRegressionModel : SimpleRegression<double>
    {
        private readonly CancellationTokenSource _cts;
        private readonly Action _onTrain;

        public CancellingRegressionModel(CancellationTokenSource cts, Action onTrain)
        {
            _cts = cts;
            _onTrain = onTrain;
        }

        public override void Train(Matrix<double> x, Vector<double> y)
        {
            _onTrain();
            _cts.Cancel();
            base.Train(x, y);
        }

        public override IFullModel<double, Matrix<double>, Vector<double>> DeepCopy()
            => new CancellingRegressionModel(_cts, _onTrain);
    }

    private sealed class CancellingOuterValidator : ICrossValidator<double, Matrix<double>, Vector<double>>
    {
        private readonly CancellationTokenSource _cts;

        public CancellingOuterValidator(CancellationTokenSource cts)
        {
            _cts = cts;
        }

        public CrossValidationResult<double, Matrix<double>, Vector<double>> Validate(
            IFullModel<double, Matrix<double>, Vector<double>> model,
            Matrix<double> X,
            Vector<double> y,
            IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
            TrainingRowData<double, Matrix<double>, Vector<double>>? rowData = null)
        {
            int split = Math.Max(1, X.Rows / 2);
            var trainIndices = Enumerable.Range(0, split).ToArray();
            var valIndices = Enumerable.Range(split, X.Rows - split).ToArray();
            var trainY = new Vector<double>(split);
            var valY = new Vector<double>(X.Rows - split);
            for (int i = 0; i < split; i++) trainY[i] = y[i];
            for (int i = 0; i < X.Rows - split; i++) valY[i] = y[split + i];

            var fold = new FoldResult<double, Matrix<double>, Vector<double>>(
                foldIndex: 0,
                trainingActual: trainY,
                trainingPredicted: trainY,
                validationActual: valY,
                validationPredicted: valY,
                featureCount: X.Columns,
                model: model,
                trainingIndices: trainIndices,
                validationIndices: valIndices);

            _cts.Cancel();
            return new CrossValidationResult<double, Matrix<double>, Vector<double>>(
                new List<FoldResult<double, Matrix<double>, Vector<double>>> { fold },
                TimeSpan.Zero);
        }
    }

    private sealed class CountingInnerValidator : ICrossValidator<double, Matrix<double>, Vector<double>>
    {
        private readonly Action _onValidate;

        public CountingInnerValidator(Action onValidate)
        {
            _onValidate = onValidate;
        }

        public CrossValidationResult<double, Matrix<double>, Vector<double>> Validate(
            IFullModel<double, Matrix<double>, Vector<double>> model,
            Matrix<double> X,
            Vector<double> y,
            IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
            TrainingRowData<double, Matrix<double>, Vector<double>>? rowData = null)
        {
            _onValidate();
            return new CrossValidationResult<double, Matrix<double>, Vector<double>>(
                new List<FoldResult<double, Matrix<double>, Vector<double>>>(),
                TimeSpan.Zero);
        }
    }
}
