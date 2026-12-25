using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.Diffusion;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>
/// A lazily shaped layer allocates its weights in its first forward. Compiled training of a model that nobody had used
/// yet listed the weights before that forward, so it never trained the rest. In a DiT those were all the weights that
/// get a gradient at first: no weight changed in any number of steps.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class UnusedModelTrainingTests
{
    private const int Steps = 6;

    public static TheoryData<string> Predictors => BatchedTimeEmbeddingTests.Predictors;

    [Theory]
    [MemberData(nameof(Predictors))]
    public void AnUnusedModel_TrainsToTheSameWeightsAsAUsedOne(string predictor)
    {
        double[][] start = Weights(predictor, used: true, steps: 0);
        double[][] used = Weights(predictor, used: true, Steps);
        double[][] unused = Weights(predictor, used: false, Steps);

        Assert.Contains(used.Zip(start, (after, before) => !after.SequenceEqual(before)), changed => changed);
        Assert.Equal(used, unused);
    }

    // The conditioning projections are trained too, and a later batch at its own timesteps: a host copy between two layers
    // cuts the gradient of everything before it and freezes the first batch's values into the plan.
    [Theory]
    [MemberData(nameof(Predictors))]
    public void CompiledTraining_TakesTheEagerSteps(string predictor)
    {
        double[] eager = Weights(predictor, used: true, Steps, compile: false).SelectMany(w => w).ToArray();
        double[] compiled = Weights(predictor, used: true, Steps).SelectMany(w => w).ToArray();

        Assert.Equal(eager.Length, compiled.Length);
        double worst = eager.Zip(compiled, (e, c) => Math.Abs(e - c)).Max();
        Assert.True(worst <= 1e-6, $"{predictor}: compiled training ends {worst:G3} away from eager training.");
    }

    private static double[][] Weights(string name, bool used, int steps, bool compile = true)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            var (predictor, sampleShape) = BatchedTimeEmbeddingTests.Create(name);
            using var model = new DenoiserModel(predictor, sampleShape[0]);
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(9);
            int[] shape = new[] { 2 }.Concat(sampleShape).ToArray();
            var latents = new Tensor<double>(shape, new Vector<double>(
                Enumerable.Range(0, 2 * sampleShape.Aggregate(1, (a, b) => a * b)).Select(_ => rng.NextDouble() * 2 - 1).ToArray()));

            if (used) model.PredictNoise(latents, 500);
            for (int step = 0; step < steps; step++) model.Train(latents, latents);
            Assert.Equal(compile ? steps : 0, model.FusedTrainingStepCount);
            return predictor.GetParameterChunks().Select(chunk => chunk.ToArray()).ToArray();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    /// <summary>A latent diffusion model around any noise predictor.</summary>
    private sealed class DenoiserModel : LatentDiffusionModelBase<double>
    {
        private readonly StandardVAE<double> _vae;

        public DenoiserModel(NoisePredictorBase<double> predictor, int channels)
            : base(new DiffusionModelOptions<double> { LearningRate = 1e-3, Seed = 5 })
        {
            NoisePredictor = predictor;
            LatentChannels = channels;
            _vae = new StandardVAE<double>(inputChannels: 3, latentChannels: channels, baseChannels: 8,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 1);
            TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent;
        }

        // Any rank: a video latent has a frame axis.
        protected override Tensor<double> PrepareTrainingSample(Tensor<double> input, Tensor<double> expectedOutput) => input;

        public override INoisePredictor<double> NoisePredictor { get; }
        public override IVAEModel<double> VAE => _vae;
        public override IConditioningModule<double>? Conditioner => null;
        public override int LatentChannels { get; }
    }
}
