using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// Seeded random weights for noise predictors. Diffusion transformers and U-Nets start with a zero output layer, so an
/// untrained one predicts zero whatever happens before it, and comparing two such predictions proves nothing.
/// </summary>
internal static class SeededPredictorWeights
{
    /// <summary>Gives every parameter a uniform value in [-0.2, 0.2).</summary>
    internal static void Fill<T>(NoisePredictorBase<T> predictor, int seed)
    {
        var numeric = MathHelper.GetNumericOperations<T>();
        var random = RandomHelper.CreateSeededRandom(seed);
        var parameters = predictor.GetParameters();
        for (int i = 0; i < parameters.Length; i++) parameters[i] = numeric.FromDouble(random.NextDouble() * 0.4 - 0.2);
        predictor.SetParameters(parameters);
    }

    /// <summary>Gives the layers that start at zero uniform values in [-0.05, 0.05) and leaves every other layer as it is.</summary>
    internal static void FillZeroLayers<T>(NoisePredictorBase<T> predictor, int seed)
    {
        var numeric = MathHelper.GetNumericOperations<T>();
        var random = RandomHelper.CreateSeededRandom(seed);
        foreach (var layer in predictor.ParameterLayers())
        {
            if (layer.ParameterCount == 0) continue;
            var parameters = layer.GetParameters();
            bool zero = parameters.Length > 0;
            for (int i = 0; i < parameters.Length && zero; i++) zero = numeric.ToDouble(parameters[i]) == 0;
            if (!zero) continue;
            for (int i = 0; i < parameters.Length; i++) parameters[i] = numeric.FromDouble(random.NextDouble() * 0.1 - 0.05);
            layer.SetParameters(parameters);
        }
    }
}
