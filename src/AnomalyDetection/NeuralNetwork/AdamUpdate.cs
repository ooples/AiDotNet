using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Adam (Kingma &amp; Ba 2015, Algorithm 1, with their beta1 0.9, beta2 0.999 and epsilon 1e-8) for a fixed list of weights.
/// Weight decay is added to the gradient, as torch.optim.Adam does.
/// </summary>
internal sealed class AdamUpdate<T>(int weightCount, double weightDecay = 0)
{
    private const double Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8;

    private readonly Tensor<T>?[] _first = new Tensor<T>?[weightCount];
    private readonly Tensor<T>?[] _second = new Tensor<T>?[weightCount];
    private int _steps;

    /// <summary>Starts a step; <see cref="Apply"/> is then called once for every weight.</summary>
    public void NextStep() => _steps++;

    public Tensor<T> Apply(int index, Tensor<T> weights, Tensor<T> gradient, double learningRate)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        Tensor<T> Scale(Tensor<T> values, double factor) => engine.TensorMultiplyScalar(values, ops.FromDouble(factor));

        if (weightDecay != 0) gradient = engine.TensorAdd(gradient, Scale(weights, weightDecay));
        var first = Scale(gradient, 1 - Beta1);
        var second = Scale(engine.TensorSquare(gradient), 1 - Beta2);
        if (_first[index] is { } earlierFirst) first = engine.TensorAdd(Scale(earlierFirst, Beta1), first);
        if (_second[index] is { } earlierSecond) second = engine.TensorAdd(Scale(earlierSecond, Beta2), second);
        _first[index] = first;
        _second[index] = second;

        double correction = Math.Sqrt(1 - Math.Pow(Beta2, _steps));
        var divisor = engine.TensorAddScalar(Scale(engine.TensorSqrt(second), 1 / correction), ops.FromDouble(Epsilon));
        return engine.TensorSubtract(weights,
            engine.TensorDivide(Scale(first, learningRate / (1 - Math.Pow(Beta1, _steps))), divisor));
    }
}
