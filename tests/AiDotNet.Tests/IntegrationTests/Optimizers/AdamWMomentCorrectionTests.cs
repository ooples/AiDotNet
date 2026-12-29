using System;
using System.Collections.Generic;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>Checks every unmasked host update against the AdamW recurrence in double precision.</summary>
public class AdamWMomentCorrectionTests
{
    [Theory]
    [InlineData(0.9, 0.999)]
    [InlineData(0.9, 0.9999999)]
    [InlineData(0.9, 0.99999999)]
    [InlineData(0.99999999, 0.999)]
    public void FloatMoments_UseTheirOwnBiasCorrection(double beta1, double beta2)
    {
        const double rate = 0.01, epsilon = 1e-8;
        var optimizer = new AdamWOptimizer<float, Matrix<float>, Vector<float>>(null,
            new AdamWOptimizerOptions<float, Matrix<float>, Vector<float>>
            {
                InitialLearningRate = rate, Beta1 = beta1, Beta2 = beta2, Epsilon = epsilon,
                WeightDecay = 0, EnableGradientClipping = false, UseAdaptiveLearningRate = false,
            });
        // Include a full SIMD vector and its scalar tail. Each row sees the same oscillating gradient.
        var parameter = new Tensor<float>(new[] { 17 });
        var gradient = new Tensor<float>(new[] { 17 });
        var context = new TapeStepContext<float>(new[] { parameter },
            new Dictionary<Tensor<float>, Tensor<float>> { [parameter] = gradient }, loss: 0f);
        double first = 0, second = 0;
        for (int step = 1; step <= 128; ++step)
        {
            float g = (float)(0.7 * Math.Sin(step * 0.17) + 0.5 * Math.Cos(step * 0.32));
            for (int i = 0; i < gradient.Length; i++) gradient[i] = g;
            first = beta1 * first + (1 - beta1) * g;
            second = beta2 * second + (1 - beta2) * g * g;
            double update = rate * (first / (1 - Math.Pow(beta1, step)))
                / (Math.Sqrt(second / (1 - Math.Pow(beta2, step))) + epsilon);

            var before = parameter.ToArray();
            optimizer.Step(context);
            for (int i = 0; i < before.Length; ++i)
            {
                double error = Math.Abs((double)parameter[i] - (before[i] - update));
                Assert.InRange(error, 0, 3e-8);
            }
        }
    }
}
