using System;
using AiDotNet.Initialization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Initialization;

/// <summary>
/// The initializers now draw into a double buffer and convert it once. These check the structural guarantees that the
/// conversion must keep: normalized-column norms, orthogonal columns and the uniform bound, for float and double.
/// </summary>
public class InitializationBulkConversionTests
{
    [Fact]
    public void Initializers_Double_KeepStructure() => AssertStructure<double>(1e-9);

    [Fact]
    public void Initializers_Float_KeepStructure() => AssertStructure<float>(1e-4);

    private static void AssertStructure<T>(double tolerance)
    {
        const int inputSize = 6, outputSize = 4;

        var normalized = new Tensor<T>(new[] { inputSize, outputSize });
        new NormalizedColumnsInitializationStrategy<T>(std: 2.0, random: new Random(3)).InitializeWeights(normalized, inputSize, outputSize);
        var values = normalized.ToArray();
        for (int column = 0; column < outputSize; column++)
        {
            double squares = 0;
            for (int row = 0; row < inputSize; row++)
            {
                double v = Convert.ToDouble(values[row * outputSize + column]);
                squares += v * v;
            }

            Assert.Equal(2.0, Math.Sqrt(squares), tolerance * 10);
        }

        // Orthogonal: a [rows, cols] = [max, min] block with orthogonal columns of norm = gain.
        var orthogonal = new Tensor<T>(new[] { inputSize, outputSize });
        new OrthogonalInitializationStrategy<T>(gain: 1.5).InitializeWeights(orthogonal, inputSize, outputSize);
        var q = orthogonal.ToArray();
        for (int a = 0; a < outputSize; a++)
        {
            for (int b = 0; b <= a; b++)
            {
                double dot = 0;
                for (int r = 0; r < inputSize; r++)
                {
                    dot += Convert.ToDouble(q[r * outputSize + a]) * Convert.ToDouble(q[r * outputSize + b]);
                }

                Assert.Equal(a == b ? 2.25 : 0.0, dot, tolerance * 10);
            }
        }

        var uniform = new Tensor<T>(new[] { 50 });
        new UniformInitializationStrategy<T>(bound: 0.1).InitializeWeights(uniform, 50, 1);
        foreach (var value in uniform.ToArray())
        {
            Assert.InRange(Convert.ToDouble(value), -0.1, 0.1);
        }
    }
}
