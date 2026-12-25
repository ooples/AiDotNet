using System.Runtime.CompilerServices;
using AiDotNet.AutoML.Registry;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Trees;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>A cancelled build ends inside the training of a model whose Train method takes no token.</summary>
public class BuildCancellationTests
{
    private static Matrix<double> Rows(int rows, int columns)
    {
        var random = new Random(5);
        var x = new Matrix<double>(rows, columns);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++) x[r, c] = random.NextDouble() + (r % 3 * 4);
        return x;
    }

    private static Vector<double> Targets(Matrix<double> x)
    {
        var y = new Vector<double>(x.Rows);
        for (int r = 0; r < x.Rows; r++) y[r] = x[r, 0] - (2 * x[r, 1]);
        return y;
    }

    [Fact]
    public void TrainingStopsWhenTheBuildIsCancelled()
    {
        var x = Rows(60, 3);
        new MultilayerPerceptronRegression<double>().Train(x, Targets(x)); // outside a build nothing stops it

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        AssertCancelled(() => new MultilayerPerceptronRegression<double>().Train(x, Targets(x)), source.Token);
    }

    [Theory]
    [InlineData(typeof(SupportVectorRegression<>), false)]
    [InlineData(typeof(KernelRidgeRegression<>), false)]
    [InlineData(typeof(GaussianProcessRegression<>), false)]
    [InlineData(typeof(RandomForestRegression<>), false)]
    [InlineData(typeof(ExtremelyRandomizedTreesRegression<>), false)]
    [InlineData(typeof(DecisionTreeRegression<>), false)]
    [InlineData(typeof(ConditionalInferenceTreeRegression<>), false)]
    [InlineData(typeof(M5ModelTree<>), false)]
    [InlineData(typeof(AdaBoostR2Regression<>), false)]
    [InlineData(typeof(QuantileRegressionForests<>), false)]
    [InlineData(typeof(GradientBoostingRegression<>), false)]
    [InlineData(typeof(RadialBasisFunctionRegression<>), false)]
    [InlineData(typeof(GeneralizedAdditiveModel<>), false)]
    [InlineData(typeof(QuantileRegression<>), false)]
    [InlineData(typeof(RobustRegression<>), false)]
    [InlineData(typeof(NeuralNetworkRegression<>), false)]
    [InlineData(typeof(LogisticRegression<>), true)]
    [InlineData(typeof(RandomForestClassifier<>), true)]
    [InlineData(typeof(GradientBoostingClassifier<>), true)]
    [InlineData(typeof(DecisionTreeClassifier<>), true)]
    [InlineData(typeof(ExtraTreesClassifier<>), true)]
    public void EveryIterativeAutoMLCandidate_StopsInTraining(Type modelType, bool classifies)
    {
        var x = Rows(60, 3);
        var y = Targets(x);
        if (classifies)
            for (int r = 0; r < y.Length; r++) y[r] = y[r] > 0 ? 1.0 : 0.0;
        var parameters = new Dictionary<string, object>();

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        AssertCancelled(() => AutoMLTabularModelFactory<double>.Create(modelType, parameters).Train(x, y), source.Token);
    }

    [Fact]
    public void LocallyWeightedPredictionsStopWhenTheBuildIsCancelled()
    {
        var x = Rows(60, 3);
        var model = new LocallyWeightedRegression<double>();
        model.Train(x, Targets(x));

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        AssertCancelled(() => model.Predict(x), source.Token);
    }

    [Fact]
    public void TheTokenOfAnOuterScopeComesBack()
    {
        using var outer = new CancellationTokenSource();
        using var inner = new CancellationTokenSource();
        using (BuildCancellation.Enter(outer.Token))
        {
            using (BuildCancellation.Enter(inner.Token)) Assert.Equal(inner.Token, BuildCancellation.Token);
            Assert.Equal(outer.Token, BuildCancellation.Token);
        }

        Assert.False(BuildCancellation.Token.CanBeCanceled);
    }

    [Fact(Timeout = 120000)]
    public async Task ACancelledBuildEndsInTheMiddleOfTraining()
    {
        var x = Rows(200, 3);
        var options = new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = [3, 8, 1],
            MaxEpochs = int.MaxValue // without the cancellation this never ends
        };
        using var source = new CancellationTokenSource();
        var started = new StrongBox<bool>();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Task.Run(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new CancelsItsOwnTraining(options, source, started))
                .BuildAsync(x, Targets(x), source.Token)));

        Assert.True(started.Value);
        Assert.False(BuildCancellation.Token.CanBeCanceled);
    }

    [Fact]
    public void AnotherFailureBesideTheCancellationIsKept()
    {
        using var source = new CancellationTokenSource();
        source.Cancel();
        var cancelled = new OperationCanceledException(source.Token);
        Assert.True(BuildCancellation.Caused(new AggregateException(cancelled, cancelled), source.Token));
        Assert.False(BuildCancellation.Caused(new AggregateException(cancelled, new InvalidOperationException()), source.Token));
        Assert.False(BuildCancellation.Caused(new AggregateException(), source.Token));
    }

    private sealed class CancelsItsOwnTraining(
        MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>> options, CancellationTokenSource source, StrongBox<bool> started)
        : MultilayerPerceptronRegression<double>(options)
    {
        public override void Train(Matrix<double> x, Vector<double> y)
        {
            started.Value = true;
            source.Cancel();
            base.Train(x, y);
        }
    }

    private static void AssertCancelled(Action action, CancellationToken token)
    {
        var error = Record.Exception(action);
        Assert.True(error is OperationCanceledException || (error is AggregateException many && BuildCancellation.Caused(many, token)),
            $"expected a cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
    }
}
