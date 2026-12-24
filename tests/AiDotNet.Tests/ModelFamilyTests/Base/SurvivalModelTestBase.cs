using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for survival analysis models.
/// Tests mathematical invariants: survival function properties, hazard non-negativity,
/// determinism, and risk ordering consistency.
/// </summary>
public abstract class SurvivalModelTestBase<T>
{
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    protected static T ToT(double value) => NumOps.FromDouble(value);
    protected static double ToD(T value) => Convert.ToDouble(value);

    protected abstract IFullModel<T, Matrix<T>, Vector<T>> CreateModel();

    protected virtual int TrainSamples => 80;
    protected virtual int Features => 3;

    /// <summary>
    /// Builds a survival design matrix: column 0 is the event indicator — 1 if the event was observed,
    /// 0 if the subject was censored — and columns 1.. are the covariates. Y is the observed time.
    /// </summary>
    /// <remarks>
    /// Roughly a quarter of the subjects are censored, because a survival fixture where everyone has
    /// the event exercises none of the handling that makes these models survival models.
    /// </remarks>
    private (Matrix<T> X, Vector<T> Y) GenerateSurvivalData(Random rng)
    {
        var x = new Matrix<T>(TrainSamples, Features + 1);
        var y = new Vector<T>(TrainSamples);
        for (int i = 0; i < TrainSamples; i++)
        {
            for (int j = 0; j < Features; j++)
                x[i, j + 1] = ToT(rng.NextDouble() * 5.0);

            x[i, 0] = ToT(rng.NextDouble() < 0.25 ? 0.0 : 1.0);

            // Survival time: higher feature values → shorter survival
            y[i] = ToT(Math.Max(0.1, 10.0 - ToD(x[i, 1]) + ModelTestHelpers.NextGaussian(rng) * 0.5));
        }
        return (x, y);
    }

    [ScaledFact(60000)]
    public async Task Predictions_ShouldBeFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateSurvivalData(rng);
        model.Train(trainX, trainY);
        var predictions = model.Predict(trainX);

        // A Cox curve is flat after the final event. Its quantile is infinite precisely
        // when that plateau is still above the requested survival probability.
        if (model is AiDotNet.SurvivalAnalysis.CoxProportionalHazards<T> cox
            && cox.GetOptions() is AiDotNet.Models.Options.SurvivalModelOptions options
            && options.PredictionType == AiDotNet.Enums.SurvivalPredictionType.SurvivalTime
            && cox.EventTimes is { Length: > 0 } times)
        {
            var last = new Vector<T>(1) { [0] = times[times.Length - 1] };
            var plateau = cox.PredictSurvivalProbability(trainX, last);
            for (int i = 0; i < predictions.Length; i++)
            {
                double probability = ToD(plateau[i, 0]);
                Assert.InRange(probability, 0.0, 1.0);
                if (probability > options.PredictionSurvivalShare)
                    Assert.Equal(double.PositiveInfinity, ToD(predictions[i]));
                else
                    Assert.InRange(ToD(predictions[i]), 0.0, ToD(last[0]));
            }
            return;
        }

        for (int i = 0; i < predictions.Length; i++)
        {
            double prediction = ToD(predictions[i]);
            Assert.False(double.IsNaN(prediction), $"Survival prediction[{i}] is NaN.");
            Assert.False(double.IsInfinity(prediction), $"Survival prediction[{i}] is Infinity.");
        }
    }

    [ScaledFact(60000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateSurvivalData(rng);
        model.Train(trainX, trainY);
        var pred1 = model.Predict(trainX);
        var pred2 = model.Predict(trainX);
        for (int i = 0; i < pred1.Length; i++)
            Assert.Equal(pred1[i], pred2[i]);
    }

    [ScaledFact(60000)]
    public async Task Clone_ShouldProduceSamePredictions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateSurvivalData(rng);
        model.Train(trainX, trainY);
        var cloned = model.Clone();
        var pred1 = model.Predict(trainX);
        var pred2 = cloned.Predict(trainX);
        for (int i = 0; i < pred1.Length; i++)
            Assert.Equal(pred1[i], pred2[i]);
    }

    [ScaledFact(60000)]
    public async Task OutputDimension_ShouldMatchInputRows()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateSurvivalData(rng);
        model.Train(trainX, trainY);
        Assert.Equal(TrainSamples, model.Predict(trainX).Length);
    }

    [ScaledFact(60000)]
    public async Task Metadata_ShouldExistAfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateSurvivalData(rng);
        model.Train(trainX, trainY);
        Assert.NotNull(model.GetModelMetadata());
    }

    [ScaledFact(60000)]
    public async Task Parameters_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateSurvivalData(rng);
        model.Train(trainX, trainY);
        Assert.True(((IParameterizable<T, Matrix<T>, Vector<T>>)model).GetParameters().Length > 0, "Trained survival model should have parameters.");
    }
}

/// <summary>Default-precision alias for existing hand-written fixtures.</summary>
public abstract class SurvivalModelTestBase : SurvivalModelTestBase<double> { }
