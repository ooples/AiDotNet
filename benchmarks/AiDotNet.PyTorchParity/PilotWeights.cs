using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

/// <summary>Deterministic numeric fixtures. See pytorch/pilot_weights.py for the matching Torch arithmetic.</summary>
internal static class PilotWeights
{
    // Generate synthetic uniform values by name and offset, independent of iteration order,
    // accelerator RNG or tensor layout. Callers handle bias and normalization values explicitly.
    internal static double[] Values(int seed, string name, int[] shape, double scale = 1.0 / 1048576)
    {
        var values = new double[shape.Aggregate(1, (n, d) => checked(n * d))];
        uint key = unchecked((uint)seed);
        foreach (char c in name) key = unchecked(key * 31 + c);
        for (int i = 0; i < values.Length; i++)
        {
            uint word = unchecked((key + (uint)i) * 0x9e3779b9u);
            word = unchecked((word ^ (word >> 16)) * 0x85ebca6bu);
            values[i] = ((int)(word >> 16) - 32768) * scale;
        }
        return values;
    }

    internal static GradientDescentOptimizer<float, Tensor<float>, Tensor<float>> Sgd(double rate)
        => new(null, new GradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = rate,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });
}
