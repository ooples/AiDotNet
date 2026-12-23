using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Hinton's RMSprop on one vector of weights, with Keras' defaults (decay 0.9, epsilon 1e-7 outside the root).
/// </summary>
internal sealed class RootMeanSquareSteps<T>
{
    private const double Decay = 0.9;
    private const double Epsilon = 1e-7;

    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly double _learningRate;
    private Tensor<T>? _squares;

    internal RootMeanSquareSteps(double learningRate)
    {
        _learningRate = learningRate;
    }

    /// <summary>The weights after one step against the gradient.</summary>
    internal Vector<T> Step(Vector<T> weights, Tensor<T> gradient)
    {
        var engine = AiDotNetEngine.Current;
        var recent = engine.TensorMultiplyScalar(engine.TensorSquare(gradient), Ops.FromDouble(1.0 - Decay));
        _squares = _squares is null ? recent : engine.TensorAdd(engine.TensorMultiplyScalar(_squares, Ops.FromDouble(Decay)), recent);
        var size = engine.TensorAddScalar(engine.TensorSqrt(_squares), Ops.FromDouble(Epsilon));
        var change = engine.TensorMultiplyScalar(engine.TensorDivide(gradient, size), Ops.FromDouble(_learningRate));
        return engine.TensorSubtract(weights.AsTensor(), change).ToVector();
    }
}
