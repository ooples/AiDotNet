using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>The two objectives of Deep SVDD (Ruff et al., 2018): one-class (equation 4) and soft boundary (equation 3).</summary>
internal static class SphereObjective
{
    /// <summary>The squared distance of every output row to the center.</summary>
    internal static Tensor<T> SquaredDistances<T>(Tensor<T> outputs, Vector<T> center)
    {
        var engine = AiDotNetEngine.Current;
        return engine.ReduceSum(engine.TensorSquare(AnomalyTensorOps.SubtractRow(outputs, center.AsTensor())), new[] { 1 }, false);
    }

    /// <summary>
    /// The loss of a batch and its gradient for the outputs: the mean squared distance to the center, or, with a radius, the
    /// squared radius plus the mean excess over it divided by nu. Given targets, the mean squared error over all entries is added.
    /// </summary>
    internal static (double Loss, Tensor<T> Gradient) Evaluate<T>(Tensor<T> outputs, Vector<T> center, double? radius, double nu,
        Tensor<T>? targets)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int rows = outputs.Shape[0];
        var squared = SquaredDistances(outputs, center);
        var gradient = engine.TensorMultiplyScalar(AnomalyTensorOps.SubtractRow(outputs, center.AsTensor()),
            ops.FromDouble(2.0 / rows / (radius is null ? 1.0 : nu)));
        double loss;
        if (radius is double r)
        {
            // Only rows outside the sphere count
            var outside = engine.TensorGreaterThan(squared, ops.FromDouble(r * r));
            var excess = engine.TensorMultiply(outside, engine.TensorAddScalar(squared, ops.FromDouble(-r * r)));
            loss = r * r + ops.ToDouble(engine.TensorSum(excess)) / (nu * rows);
            gradient = engine.TensorMultiply(gradient, engine.TensorTile(engine.Reshape(outside, new[] { rows, 1 }), new[] { 1, outputs.Shape[1] }));
        }
        else
        {
            loss = ops.ToDouble(engine.TensorSum(squared)) / rows;
        }

        if (targets is not null)
        {
            var (error, errorGradient) = Reconstruction(outputs, targets);
            loss += error;
            gradient = engine.TensorAdd(gradient, errorGradient);
        }

        return (loss, gradient);
    }

    /// <summary>The mean squared error over all entries, with its gradient for the outputs.</summary>
    internal static (double Loss, Tensor<T> Gradient) Reconstruction<T>(Tensor<T> outputs, Tensor<T> targets)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var difference = engine.TensorSubtract(outputs, targets);
        return (ops.ToDouble(engine.TensorSum(engine.TensorSquare(difference))) / outputs.Length,
            engine.TensorMultiplyScalar(difference, ops.FromDouble(2.0 / outputs.Length)));
    }
}
