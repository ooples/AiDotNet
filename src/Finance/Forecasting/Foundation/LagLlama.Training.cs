using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.Finance.Forecasting.Foundation;

public partial class LagLlama<T>
{
    // lag-llama df7531a83a19, lag_llama/gluon/lightning_module.py uses
    // NegativeLogLikelihood on the scaled StudentTOutput. Only the location is
    // returned to callers requesting a point forecast.
    private bool FitsDistribution => _useNativeMode && !_trainPointForecast;

    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction)
    {
        base.OnLossFunctionConfigured(lossFunction);
        _trainPointForecast = true;
    }

    private protected override bool AccumulatesDeclaredObjective => FitsDistribution;
    private protected override bool DifferentiatesDeclaredObjective => FitsDistribution;

    /// <inheritdoc/>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!FitsDistribution) return null;

        return new[]
        {
            new TrainingObjective<T>(new[] { input, target }, data => DistributionLoss(data[0], data[1]))
            {
                Parameters = () => TapeTrainingStep<T>.CollectParameters(Layers)
            }
        };
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget)
        => proposedTarget;

    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var scope = new NoGradScope<T>();
        return InInferenceMode(() => FitsDistribution
            ? DistributionLoss(input, target).GetFlat(0)
            : LossFunction.ComputeLoss(ForwardNativeForTraining(input), target));
    }

    private Tensor<T> DistributionLoss(Tensor<T> input, Tensor<T> target)
    {
        var parameters = DenormalizeDistribution(Forward(input));
        var location = Engine.TensorSliceAxis(parameters, 2, 0);
        if (target.Length != location.Length || target.Length == 0)
            throw new ArgumentException(
                $"LagLlama expected {location.Length} forecast values but received {target.Length}.", nameof(target));

        var values = Engine.Reshape(target, location.Shape.ToArray());
        var scale = Engine.TensorSliceAxis(parameters, 2, 1);
        var degrees = Engine.TensorSliceAxis(parameters, 2, 2);
        var residual = Engine.TensorDivide(Engine.TensorSubtract(values, location), scale);
        var tail = Engine.TensorLog1p(Engine.TensorDivide(Engine.TensorSquare(residual), degrees));
        var penalty = Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(Engine.TensorAddScalar(degrees, NumOps.One), tail), NumOps.FromDouble(0.5));
        var loss = Engine.TensorAdd(Engine.TensorAdd(Engine.TensorLog(scale), StudentTLogNormalizer(degrees)), penalty);
        return Engine.ReduceMean(loss, new[] { 0, 1 }, keepDims: false);
    }

    // log(sqrt(pi * nu) * Gamma(nu/2) / Gamma((nu+1)/2)).
    // TensorLgamma on CPU can form Gamma before taking its logarithm, overflowing
    // for even moderate nu in float. For large nu use the Stirling expansion of
    // the log ratio through nu^-9. At nu=32 the first omitted term is below 3e-16.
    private Tensor<T> StudentTLogNormalizer(Tensor<T> degrees)
    {
        T cutoff = NumOps.FromDouble(32.0);
        var finite = Engine.TensorClampMax(degrees, cutoff);
        var half = Engine.TensorMultiplyScalar(finite, NumOps.FromDouble(0.5));
        var ratio = Engine.TensorSubtract(
            Engine.TensorLgamma(half), Engine.TensorLgamma(Engine.TensorAddScalar(half, NumOps.FromDouble(0.5))));
        var normalizer = Engine.TensorAdd(ratio, Engine.TensorMultiplyScalar(
            Engine.TensorAddScalar(Engine.TensorLog(finite), NumOps.FromDouble(Math.Log(Math.PI))), NumOps.FromDouble(0.5)));

        var inverse = Engine.TensorReciprocal(degrees);
        var square = Engine.TensorSquare(inverse);
        var polynomial = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(square, NumOps.FromDouble(31.0 / 36.0)),
            NumOps.FromDouble(-17.0 / 112.0));
        polynomial = Engine.TensorAddScalar(Engine.TensorMultiply(polynomial, square), NumOps.FromDouble(1.0 / 20.0));
        polynomial = Engine.TensorAddScalar(Engine.TensorMultiply(polynomial, square), NumOps.FromDouble(-1.0 / 24.0));
        polynomial = Engine.TensorAddScalar(Engine.TensorMultiply(polynomial, square), NumOps.FromDouble(0.25));
        var limit = Engine.TensorAddScalar(Engine.TensorMultiply(polynomial, inverse),
            NumOps.FromDouble(0.5 * Math.Log(2 * Math.PI)));
        return Engine.TensorWhere(Engine.TensorGreaterThan(degrees, cutoff), limit, normalizer);
    }
}
