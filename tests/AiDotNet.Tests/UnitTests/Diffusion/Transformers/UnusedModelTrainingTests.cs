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

    // One latent without a batch axis, as the builder trains it when its batches hold one row.
    [Fact]
    public void AnUnusedModel_TrainsOnASingleLatent()
    {
        double[] Train(bool compile) => InCompilationMode(compile, () =>
        {
            var predictor = BatchedTimeEmbeddingTests.Create("DiT").Predictor;
            using var model = new DenoiserModel<double>(predictor, 4);
            var latent = Latents<double>(new[] { 4, 8, 8 });
            for (int step = 0; step < Steps; step++) model.Train(latent, latent);
            Assert.Equal(compile ? Steps : 0, model.FusedTrainingStepCount);
            return model.PredictNoise(latent, 400).ToArray();
        });

        double[] eager = Train(compile: false);
        Assert.Contains(eager, value => value != 0.0); // Untrained, the output layer is zero.
        Assert.True(eager.Zip(Train(compile: true), (e, c) => Math.Abs(e - c)).Max() <= 1e-6);
    }

    // A model with a loss of its own, and a caller that asks for the gradients, list the weights as well.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUnusedModel_TrainsOnACustomLoss(bool compile)
    {
        double[] Train(bool used) => InCompilationMode(compile, () =>
        {
            using var model = new DenoiserModel<double>(BatchedTimeEmbeddingTests.Create("DiT").Predictor, 4);
            var latents = Latents<double>(new[] { 2, 4, 8, 8 });
            if (used) model.PredictNoise(latents, 500);
            for (int step = 0; step < Steps; step++) model.TrainOnSquaredDistance(latents);
            return model.PredictNoise(latents, 400).ToArray();
        });

        double[] trained = Train(used: false);
        Assert.Contains(trained, value => value != 0.0);
        Assert.Equal(Train(used: true), trained);
    }

    [Fact]
    public void TheGradientsOfAnUnusedModel_CoverEveryWeight()
    {
        double[] Gradients(bool used)
        {
            using var model = new DenoiserModel<double>(BatchedTimeEmbeddingTests.Create("DiT").Predictor, 4);
            var latents = Latents<double>(new[] { 2, 4, 8, 8 });
            model.ListWeights(); // Taken before the first forward, so it must not be kept.
            if (used) model.PredictNoise(latents, 500);
            return model.ComputeGradients(latents, latents).ToArray();
        }

        // A model listed only after its first forward, so a list kept too early cannot shorten this one as well. Only the
        // count is compared: listing the weights before the first forward gives some of them other random start values.
        using var reference = new DenoiserModel<double>(BatchedTimeEmbeddingTests.Create("DiT").Predictor, 4);
        reference.PredictNoise(Latents<double>(new[] { 2, 4, 8, 8 }), 500);
        int weights = reference.ListWeights().Sum(weight => weight.Length);

        double[] gradients = Gradients(used: false);
        Assert.Equal(weights, gradients.Length);
        Assert.Contains(gradients, value => value != 0.0);
        Assert.Equal(Gradients(used: true), gradients);
    }

    private static TResult InCompilationMode<TResult>(bool compile, Func<TResult> run)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            return run();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    // The forward that sizes the lazy layers runs before the first step only, and on one sample.
    [Fact]
    public void TheSizingForward_RunsOnceOnOneSample()
    {
        var predictor = new CountingDiT();
        using var model = new DenoiserModel<double>(predictor, 4);
        var latents = Latents<double>(new[] { 3, 4, 8, 8 });
        InCompilationMode(true, () =>
        {
            for (int step = 0; step < Steps; step++) model.Train(latents, latents);
            return 0;
        });

        Assert.Equal(Steps, model.FusedTrainingStepCount);
        Assert.Equal(new[] { 1 }, predictor.BatchSizes);
    }

    // Above its size threshold a DiT stores its weights in half precision for a forward that no tape records. The sizing
    // forward belongs to training, which needs them in full.
    [Fact]
    public void ALargeUnusedModel_KeepsFullPrecisionWeights()
    {
        float[] Train(long? threshold) => InCompilationMode(true, () =>
        {
            var predictor = new DiTNoisePredictor<float>(inputChannels: 4, hiddenSize: 16, numLayers: 1, numHeads: 2,
                patchSize: 2, contextDim: 16, latentSpatialSize: 8, seed: 42) { ResidentThresholdOverrideForTests = threshold };
            using var model = new DenoiserModel<float>(predictor, 4);
            var latents = Latents<float>(new[] { 2, 4, 8, 8 });
            for (int step = 0; step < Steps; step++) model.Train(latents, latents);
            Assert.Equal(Steps, model.FusedTrainingStepCount);
            return predictor.GetParameterChunks().SelectMany(chunk => chunk.ToArray()).ToArray();
        });

        Assert.Equal(Train(threshold: null), Train(threshold: 1));
    }

    private static Tensor<T> Latents<T>(int[] shape)
    {
        var numOps = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        return new Tensor<T>(shape, new Vector<T>(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b))
            .Select(i => numOps.FromDouble(Math.Sin(0.37 * i))).ToArray()));
    }

    private sealed class CountingDiT : DiTNoisePredictor<double>
    {
        public CountingDiT() : base(inputChannels: 4, hiddenSize: 16, numLayers: 1, numHeads: 2, patchSize: 2,
            contextDim: 16, latentSpatialSize: 8, seed: 42)
        {
        }

        public System.Collections.Generic.List<int> BatchSizes { get; } = new();

        // Compiled steps call PredictNoiseWithEmbedding instead.
        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
        {
            BatchSizes.Add(noisySample.Shape[0]);
            return base.PredictNoise(noisySample, timestep, conditioning);
        }
    }

    private static double[][] Weights(string name, bool used, int steps, bool compile = true) => InCompilationMode(compile, () =>
    {
        var (predictor, sampleShape) = BatchedTimeEmbeddingTests.Create(name);
        using var model = new DenoiserModel<double>(predictor, sampleShape[0]);
        var latents = Latents<double>(new[] { 2 }.Concat(sampleShape).ToArray());

        if (used) model.PredictNoise(latents, 500);
        for (int step = 0; step < steps; step++) model.Train(latents, latents);
        Assert.Equal(compile ? steps : 0, model.FusedTrainingStepCount);
        return predictor.GetParameterChunks().Select(chunk => chunk.ToArray()).ToArray();
    });

    /// <summary>A latent diffusion model around any noise predictor.</summary>
    private sealed class DenoiserModel<T> : LatentDiffusionModelBase<T>
    {
        private readonly StandardVAE<T> _vae;

        public DenoiserModel(NoisePredictorBase<T> predictor, int channels)
            : base(new DiffusionModelOptions<T> { LearningRate = 1e-3, Seed = 5 })
        {
            NoisePredictor = predictor;
            LatentChannels = channels;
            _vae = new StandardVAE<T>(inputChannels: 3, latentChannels: channels, baseChannels: 8,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 1);
            TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent;
        }

        // Any rank: a video latent has a frame axis.
        protected override Tensor<T> PrepareTrainingSample(Tensor<T> input, Tensor<T> expectedOutput) => input;

        public Tensor<T>[] ListWeights() => CollectTrainableParameters();

        public void TrainOnSquaredDistance(Tensor<T> latents) => StepWithCustomLoss(() =>
        {
            var difference = Engine.TensorSubtract(PredictNoise(latents, 300), latents);
            return Engine.ReduceSum(Engine.TensorMultiply(difference, difference), null);
        });

        public override INoisePredictor<T> NoisePredictor { get; }
        public override IVAEModel<T> VAE => _vae;
        public override IConditioningModule<T>? Conditioner => null;
        public override int LatentChannels { get; }
    }
}
