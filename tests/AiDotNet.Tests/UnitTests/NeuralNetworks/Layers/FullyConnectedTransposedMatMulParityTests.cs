using System;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

// The dense layer multiplies a rank-2 input by its stored [output, input] weights through the transposed-B matmul. Its
// output and its input, weight and bias gradients must match a double-precision reference of y = x·Wᵀ + b with
// loss sum(y²) (dy = 2y, dx = dy·W, dW = dyᵀ·x, db = sum over rows of dy) within matmul rounding.
public sealed class FullyConnectedTransposedMatMulParityTests
{
    [Theory]
    [InlineData(1, 7, 5)]
    [InlineData(32, 96, 48)]
    [InlineData(64, 256, 128)]
    public void ForwardAndGradients_MatchReference(int rows, int inputSize, int outputSize)
    {
        var layer = new FullyConnectedLayer<float>(inputSize, outputSize, (AiDotNet.Interfaces.IActivationFunction<float>?)null);
        var rng = new Random(rows * 31 + inputSize);
        var x = new Tensor<float>(new[] { rows, inputSize });
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        layer.Forward(x);
        var parameters = layer.GetTrainableParameters();
        var w = parameters[0];
        var b = parameters[1];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() * 2 - 1);
        Assert.Equal(new[] { outputSize, inputSize }, w.Shape.ToArray());

        Tensor<float> y;
        System.Collections.Generic.Dictionary<Tensor<float>, Tensor<float>> grads;
        using (var tape = new GradientTape<float>())
        {
            y = layer.Forward(x);
            var e = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            var loss = e.ReduceSum(e.TensorMultiply(y, y), null);
            grads = tape.ComputeGradients(loss, new[] { x, w, b });
        }

        var yRef = new double[rows * outputSize];
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outputSize; o++)
            {
                double acc = b[o];
                for (int k = 0; k < inputSize; k++) acc += (double)x[r * inputSize + k] * w[o * inputSize + k];
                yRef[r * outputSize + o] = acc;
            }
        var dxRef = new double[rows * inputSize];
        var dwRef = new double[outputSize * inputSize];
        var dbRef = new double[outputSize];
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outputSize; o++)
            {
                double dy = 2 * yRef[r * outputSize + o];
                dbRef[o] += dy;
                for (int k = 0; k < inputSize; k++)
                {
                    dxRef[r * inputSize + k] += dy * w[o * inputSize + k];
                    dwRef[o * inputSize + k] += dy * x[r * inputSize + k];
                }
            }

        AssertClose(yRef, y, inputSize);
        AssertClose(dxRef, grads[x], outputSize);
        AssertClose(dwRef, grads[w], rows);
        AssertClose(dbRef, grads[b], rows);
    }

    // Float GEMM rounding grows with the contraction length; this bound is sqrt(k)-scaled float epsilon with headroom.
    private static void AssertClose(double[] expected, Tensor<float> actual, int contraction)
    {
        Assert.Equal(expected.Length, actual.Length);
        double tol = 1e-5 * Math.Sqrt(contraction) * 16;
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * (1 + Math.Abs(expected[i])),
                $"element {i}: expected {expected[i]}, got {actual[i]}");
    }
}
