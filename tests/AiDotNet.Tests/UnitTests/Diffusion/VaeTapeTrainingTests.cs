using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// VAEs train on the gradient tape (#2155).
/// </summary>
/// <remarks>
/// VAEModelBase.ComputeGradients took its exact path only when SupportsExactGradients was set, and no VAE set it,
/// so all eleven VAEs trained on a three-sample SPSA estimate over every weight at once. The tape-based
/// ComputeGradientsWithTape existed and nothing called it.
/// </remarks>
[Collection("FusedOptimizerGlobalState")]
public class VaeTapeTrainingTests
{
    private static StandardVAE<double> SmallVae(int seed) => new StandardVAE<double>(
        inputChannels: 3,
        latentChannels: 4,
        baseChannels: 8,
        channelMultipliers: new[] { 1, 2 },
        numResBlocksPerLevel: 1,
        seed: seed);

    private static Tensor<double> Image(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var image = new Tensor<double>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < image.Length; i++) image[i] = rng.NextDouble() * 2.0 - 1.0;
        return image;
    }

    private static double ReconstructionError(StandardVAE<double> vae, Tensor<double> image)
    {
        var reconstruction = vae.Predict(image);
        double sum = 0.0;
        for (int i = 0; i < image.Length; i++)
        {
            double difference = reconstruction[i] - image[i];
            sum += difference * difference;
        }

        return sum / image.Length;
    }

    [Fact(Timeout = 120000)]
    public async Task Train_ReducesTheReconstructionError()
    {
        await Task.Yield();
        var vae = SmallVae(seed: 7);
        vae.TrainingLearningRate = 1e-3;
        var image = Image(1);

        double before = ReconstructionError(vae, image);
        for (int step = 0; step < 40; step++) vae.Train(image, image);
        double after = ReconstructionError(vae, image);

        Assert.True(after < 0.9 * before,
            $"40 Adam steps on one image should cut its reconstruction error by 10%: before {before:E4}, after {after:E4}.");
    }

    [Fact(Timeout = 120000)]
    public async Task ComputeGradients_MatchesCentralDifferencesInParameterOrder()
    {
        await Task.Yield();
        var vae = SmallVae(seed: 3);
        var image = Image(2);
        _ = vae.Predict(image);

        var analytic = vae.ComputeGradients(image, image);
        var parameters = vae.GetParameters();
        Assert.Equal(parameters.Length, analytic.Length);

        // Coordinates spread over the whole vector, so a gradient written in a different order than
        // GetParameters reads cannot match.
        var rng = RandomHelper.CreateSeededRandom(11);
        const double h = 1e-5;
        int checkedCoordinates = 0;
        for (int sample = 0; sample < 24; sample++)
        {
            int index = rng.Next(parameters.Length);
            var plus = parameters.Clone();
            plus[index] += h;
            vae.SetParameters(plus);
            double lossPlus = vae.DefaultLossFunction.CalculateLoss(vae.Predict(image).ToVector(), image.ToVector());

            var minus = parameters.Clone();
            minus[index] -= h;
            vae.SetParameters(minus);
            double lossMinus = vae.DefaultLossFunction.CalculateLoss(vae.Predict(image).ToVector(), image.ToVector());

            vae.SetParameters(parameters);
            double numeric = (lossPlus - lossMinus) / (2.0 * h);
            if (Math.Abs(numeric) < 1e-9 && Math.Abs(analytic[index]) < 1e-9) continue;

            checkedCoordinates++;
            Assert.True(Math.Abs(numeric - analytic[index]) <= 1e-6 + 1e-3 * Math.Abs(numeric),
                $"parameter {index}: tape gradient {analytic[index]:E6} against central difference {numeric:E6}.");
        }

        Assert.True(checkedCoordinates >= 12, $"Only {checkedCoordinates} of 24 sampled coordinates had a gradient.");
    }

    [Fact(Timeout = 120000)]
    public async Task TrainingObjectiveGradients_ReachTheLogVarianceWeights_WhichThePredictionGradientCannot()
    {
        // Streaming training steps a VAE on ComputeTrainingObjectiveGradients: Train's objective, the sampled posterior
        // decoded plus the KL term. The log-variance conv only enters through those, so its gradient is zero under the
        // prediction loss (the posterior mean decoded) and non-zero under the training objective.
        await Task.Yield();
        var vae = SmallVae(seed: 5);
        var image = Image(4);
        _ = vae.Predict(image);

        // The default StandardVAE is diffusers' AutoencoderKL: quant_conv maps the encoder's 2L channels to 2L moments,
        // and DiagonalGaussianDistribution reads channels L..2L-1 as the log-variance. Those output rows of quant_conv's
        // weight [2L, 2L, 1, 1] and bias [2L] are located in the flat vector by tensor identity.
        const int latent = 4;
        const System.Reflection.BindingFlags Private =
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
        var quantConv = typeof(StandardVAE<double>).GetField("_klQuantConv", Private)?.GetValue(vae)
            ?? throw new InvalidOperationException("StandardVAE has no _klQuantConv.");
        var named = (System.Collections.Generic.IEnumerable<(string Name, Tensor<double> Tensor)>?)quantConv.GetType()
            .GetMethod("NamedTensors")?.Invoke(quantConv, new object[] { "" })
            ?? throw new InvalidOperationException("quant_conv exposes no named tensors.");
        var quantTensors = named.ToDictionary(t => t.Name.TrimStart('.'), t => t.Tensor);
        var weight = quantTensors["weight"];
        var bias = quantTensors["bias"];
        Assert.Equal(2 * latent * 2 * latent, weight.Length);
        Assert.Equal(2 * latent, bias.Length);

        var ranges = new System.Collections.Generic.List<(int Start, int Length)>();
        int offset = 0;
        foreach (var chunk in vae.GetParameterStateChunks())
        {
            if (ReferenceEquals(chunk.Tensor, weight)) ranges.Add((offset + latent * 2 * latent, latent * 2 * latent));
            if (ReferenceEquals(chunk.Tensor, bias)) ranges.Add((offset + latent, latent));
            offset += chunk.Tensor.Length;
        }

        Assert.Equal(2, ranges.Count);

        var prediction = vae.ComputeGradients(image, image);
        var again = vae.ComputeGradients(image, image);
        var objective = ((AiDotNet.Interfaces.ITrainingObjectiveGradientComputable<double>)vae)
            .ComputeTrainingObjectiveGradients(image, image, vae.DefaultLossFunction);
        Assert.Equal(offset, objective.Length);
        Assert.Equal(prediction.Length, objective.Length);

        double predictionNorm = 0.0, objectiveNorm = 0.0;
        int length = 0;
        foreach (var (start, count) in ranges)
        {
            length += count;
            for (int i = start; i < start + count; i++)
            {
                predictionNorm += prediction[i] * prediction[i];
                objectiveNorm += objective[i] * objective[i];
            }
        }

        for (int i = 0; i < prediction.Length; i++) Assert.Equal(prediction[i], again[i]);
        Assert.Equal(0.0, predictionNorm);
        Assert.True(objectiveNorm > 0.0,
            $"The training-objective gradient of the {length} log-variance weights is zero; the KL term did not reach them.");
    }

    [Fact(Timeout = 120000)]
    public async Task Train_UsesTheConfiguredLearningRate()
    {
        await Task.Yield();
        var image = Image(4);

        double StepSize(double learningRate)
        {
            var vae = SmallVae(seed: 5);
            vae.TrainingLearningRate = learningRate;
            _ = vae.Predict(image);
            var before = vae.GetParameters();
            vae.Train(image, image);
            var after = vae.GetParameters();
            double largest = 0.0;
            for (int i = 0; i < before.Length; i++) largest = Math.Max(largest, Math.Abs(after[i] - before[i]));
            return largest;
        }

        // Adam's first step moves each weight by about the learning rate, whatever its gradient's size.
        double small = StepSize(1e-4);
        double large = StepSize(1e-2);
        Assert.InRange(large / small, 50.0, 200.0);
    }

    [Fact(Timeout = 120000)]
    public async Task Train_RunsFused_AndTakesTheEagerStep()
    {
        // VAEModelBase.Train runs on the shared fused session (#1804): with compilation on, every step runs fused,
        // over steps on different images, and lands on the eager run's weights.
        await Task.Yield();
        (double[] Weights, int Fused, int Eager) Run(bool compile)
        {
            var original = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
            try
            {
                AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(
                    new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableCompilation = compile });
                AiDotNet.Training.CompiledTapeTrainingStep<double>.Invalidate();
                var vae = SmallVae(seed: 7);
                vae.TrainingLearningRate = 1e-3;
                for (int step = 0; step < 3; step++)
                {
                    var image = Image(10 + step);
                    vae.Train(image, image);
                }
                return (vae.GetParameters().ToArray(), vae.FusedTrainingStepCount, vae.EagerTrainingStepCount);
            }
            finally
            {
                AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(original);
                AiDotNet.Training.CompiledTapeTrainingStep<double>.Invalidate();
            }
        }

        var eager = Run(compile: false);
        var eagerAgain = Run(compile: false);
        var fused = Run(compile: true);

        // A seeded VAE must fit deterministically, or the comparison below means nothing.
        Assert.Equal(eager.Weights, eagerAgain.Weights);
        Assert.Equal(3, eager.Eager);
        Assert.Equal(3, fused.Fused);
        Assert.Equal(0, fused.Eager);
        for (int i = 0; i < eager.Weights.Length; i++)
            Assert.True(Math.Abs(eager.Weights[i] - fused.Weights[i]) <= 1e-6,
                $"weight {i}: eager {eager.Weights[i]}, fused {fused.Weights[i]}");
    }
}
