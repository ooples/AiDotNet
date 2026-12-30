using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// The SAM 2.1 and MedSAM2 public surfaces on the shared SAM 2 network (itself checked against the official code in
/// <c>Sam2VideoReferenceTests</c>): the image predictor, the automatic mask generator, tracking, and MedSAM2's
/// box-on-a-key-slice volumes with the backward pass started afresh.
/// </summary>
public class Sam21AndMedSam2Tests
{
    private static NeuralNetworkArchitecture<double> Architecture(int height, int width, int channels) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.BinaryClassification,
        inputHeight: height, inputWidth: width, inputDepth: channels, outputSize: 1);

    private static SAM21Options SmallSam21() => new()
    {
        ModelSize = SAM21ModelSize.Tiny, ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 },
        HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 },
        ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1,
        MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5,
    };

    private static MedSAM2Options SmallMedSam2() => new()
    {
        ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1,
        HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 32, MemoryDimension = 16,
        DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32,
        MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5,
    };

    private static Tensor<double> Image(int channels, int height, int width, int seed)
    {
        var image = new Tensor<double>(new[] { channels, height, width });
        for (int i = 0; i < image.Length; i++) image[i] = 0.5 + 0.5 * Math.Sin(0.31 * i + seed);
        return image;
    }

    private static Task<(Tensor<double>, Tensor<double>)> TrainingExample(int i)
    {
        var mask = new Tensor<double>(new[] { 1, 32, 32 });
        for (int y = 8; y < 24; y++)
            for (int x = i + 4; x < i + 16; x++) mask[0, y, x] = 1;
        return Task.FromResult((Image(3, 32, 32, i), mask));
    }

    [Fact]
    public Task Sam21_CompilationProbesDoNotConsumeTheNextCorrectiveClicks()
        => AssertPromptReplay(batchSize: 1, customOptimizer: false);

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public Task Sam21_CustomAdamWRepeatsPromptDrawsOnAnEagerRetry(int batchSize)
        => AssertPromptReplay(batchSize, customOptimizer: true);

    private static async Task AssertPromptReplay(int batchSize, bool customOptimizer)
    {
        async Task<double[]> Fit(CompilationOptions options)
        {
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            builder.ConfigureCompilation(options);
            builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
            builder.ConfigureModel(new SAM21<double>(Architecture(32, 32, 3), options: SmallSam21()));
            if (customOptimizer)
                builder.ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    {
                        InitialLearningRate = 0.0002, WeightDecay = 0.02, MaxIterations = 2, BatchSize = batchSize
                    }));
            var data = new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(2 * batchSize,
                (i, _) => TrainingExample(i), batchSize: batchSize, numWorkers: 1);
            builder.ConfigureDataLoader(data, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                Seed = 1, MaxSteps = 2
            });
            using var result = await builder.BuildAsync();
            return result.GetParameters().ToArray();
        }

        var reference = await Fit(CompilationOptions.Eager);
        Assert.NotEmpty(reference);
        var actual = await Fit(CompilationOptions.Default);
        Assert.Equal(reference.Length, actual.Length);
        for (int i = 0; i < reference.Length; i++)
            Assert.True(Math.Abs(reference[i] - actual[i]) <= 1e-12,
                $"Parameter {i} differed by {Math.Abs(reference[i] - actual[i]):E3} (expected {reference[i]:R}, actual {actual[i]:R}).");
    }

    [Fact]
    public void Sam2_ClipUsesThePaperDefaultUnlessTheCallerChoosesAnotherLimit()
    {
        var image = SmallSam21();
        var volume = SmallMedSam2();
        var video = new AiDotNet.Video.Options.SAM2Options();
        Assert.Equal(0.1, image.MaxGradientNorm);
        Assert.Equal(0.1, volume.MaxGradientNorm);
        Assert.Equal(0.1, video.MaxGradientNorm);
        image.MaxGradNorm = volume.MaxGradNorm = video.MaxGradNorm = 1.0;
        Assert.Equal(1.0, image.MaxGradientNorm);
        Assert.Equal(1.0, volume.MaxGradientNorm);
        Assert.Equal(1.0, video.MaxGradientNorm);
        Assert.Equal(0.01, new SAM21Options(image) { MaxGradNorm = 0.01 }.MaxGradientNorm);
        Assert.Equal(0.01, new MedSAM2Options(volume) { MaxGradNorm = 0.01 }.MaxGradientNorm);
        image.MaxGradientNorm = volume.MaxGradientNorm = video.MaxGradientNorm = 0.1;
        image.MaxGradNorm = volume.MaxGradNorm = video.MaxGradNorm = 0.0;
        Assert.Equal(0.1, new SAM21Options(image).MaxGradientNorm);
        Assert.Equal(0.1, new MedSAM2Options(volume).MaxGradientNorm);
        Assert.Equal(0.1, video.MaxGradientNorm);
        Assert.Equal(0.0, new SAM21Options { MaxGradNorm = -1.0 }.MaxGradientNorm);
        Assert.Throws<ArgumentOutOfRangeException>(() => new SAM21Options { MaxGradNorm = double.NaN }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new SAM21Options { MaxGradientNorm = double.PositiveInfinity }.Validate());
    }

    [Fact]
    public async Task Sam21_ExplicitClipMatchesTheRecipeAndHonoursItsPrecedence()
    {
        async Task<(double[] Weights, double[] Prediction)> Fit(Action<SAM21Options> configure)
        {
            var settings = SmallSam21();
            settings.AutomaticMaskTraining = true;
            settings.WarmupSteps = 0;
            configure(settings);
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
            builder.ConfigureModel(new SAM21<double>(Architecture(32, 32, 3), options: new SAM21Options(settings)));
            var data = new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(4, (i, _) => TrainingExample(i),
                batchSize: 2, numWorkers: 1);
            builder.ConfigureDataLoader(data, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                Seed = 1, MaxSteps = 2
            });
            using var result = await builder.BuildAsync();
            var image = new Tensor<double>(Image(3, 32, 32, 9).ToArray(), new[] { 1, 3, 32, 32 });
            var prediction = result.Predict(image).ToArray();
            using (var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone()))
                Assert.Equal(prediction, copy.Predict(image).ToArray());
            Assert.Equal(prediction, result.Predict(image).ToArray());
            return (result.GetParameters().ToArray(), prediction);
        }

        var paper = await Fit(_ => { });
        var inherited = await Fit(o => o.MaxGradNorm = 1e-6);
        var recipe = await Fit(o => o.MaxGradientNorm = 1e-6);
        var both = await Fit(o => { o.MaxGradientNorm = 0.1; o.MaxGradNorm = 1e-6; });
        Assert.Equal(paper.Weights, both.Weights);
        Assert.Equal(paper.Prediction, both.Prediction);
        Assert.Equal(recipe.Weights, inherited.Weights);
        Assert.Equal(recipe.Prediction, inherited.Prediction);
        Assert.False(inherited.Weights.SequenceEqual(paper.Weights));
        Assert.False(inherited.Prediction.SequenceEqual(paper.Prediction));
    }

    [Fact]
    public async Task MedSam2_InheritedClipChangesTheFittedResultAndMatchesTheRecipe()
    {
        const int side = 64;
        async Task<(double[] Weights, double[] Prediction)> Fit(Action<MedSAM2Options> configure)
        {
            var settings = new MedSAM2Options
            {
                ImageSize = side, HieraEmbeddingDimension = 16, HieraStageDepths = new[] { 1, 1, 1, 1 },
                HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 8, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 },
                ModelDimension = 16, MemoryDimension = 8, DecoderHeadCount = 4, MemoryAttentionLayerCount = 4,
                MemoryAttentionFeedForwardDimension = 64, MemoryFuserDimension = 32, MaskDecoderMlpDimension = 64,
                Seed = 5, WarmupSteps = 0, LearningRate = 1e-3, ImageEncoderLearningRate = 1e-3, CorrectionPoints = 1, MemoryBankSize = 2
            };
            configure(settings);
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
            builder.ConfigureModel(new MedSAM2<double>(Architecture(side, side, 3), options: new MedSAM2Options(settings)));
            var data = new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(4, (i, _) =>
            {
                var mask = new Tensor<double>(new[] { 1, side, side });
                for (int y = 16; y < 48; y++)
                    for (int x = 8 + (int)i; x < 32 + (int)i; x++) mask[0, y, x] = 1;
                return Task.FromResult((Image(3, side, side, (int)i), mask));
            }, batchSize: 2, numWorkers: 1);
            builder.ConfigureDataLoader(data, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                Seed = 1, MaxSteps = 2
            });
            using var result = await builder.BuildAsync();
            var heldOut = new Tensor<double>(Image(3, side, side, 9).ToArray(), new[] { 1, 3, side, side });
            var prediction = result.Predict(heldOut).ToArray();
            var weights = result.GetParameters().ToArray();
            Assert.Equal(side * side, prediction.Length);
            Assert.True(prediction.All(v => !double.IsNaN(v) && !double.IsInfinity(v)));
            using (var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone()))
            {
                Assert.Equal(weights, copy.GetParameters().ToArray());
                Assert.Equal(prediction, copy.Predict(heldOut).ToArray());
            }
            Assert.Equal(prediction, result.Predict(heldOut).ToArray());
            return (weights, prediction);
        }

        var paper = await Fit(_ => { });
        var inherited = await Fit(o => o.MaxGradNorm = 1e-6);
        var recipe = await Fit(o => o.MaxGradientNorm = 1e-6);
        var both = await Fit(o => { o.MaxGradNorm = 1e-6; o.MaxGradientNorm = 0.1; });
        Assert.Equal(paper.Weights, both.Weights);
        Assert.Equal(paper.Prediction, both.Prediction);
        Assert.Equal(recipe.Weights, inherited.Weights);
        Assert.Equal(recipe.Prediction, inherited.Prediction);
        Assert.False(inherited.Weights.SequenceEqual(paper.Weights));
        Assert.False(inherited.Prediction.SequenceEqual(paper.Prediction));
    }

    [Fact]
    public void Sam21_BuilderRejectsInvalidMaskWeightsAndNonFiniteTrainingSettings()
    {
        static void Reject(Action<SAM21Options> change, string parameter)
        {
            var settings = SmallSam21();
            change(settings);
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            var error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            {
                builder.ConfigureModel(new SAM21<double>(Architecture(32, 32, 3), options: settings));
            });
            Assert.Equal(parameter, error.ParamName);
        }

        Reject(o => o.FocalGamma = double.NaN, nameof(SAM21Options.FocalGamma));
        Reject(o => o.FocalGamma = -0.1, nameof(SAM21Options.FocalGamma));
        Reject(o => o.FocalAlpha = 1.1, nameof(SAM21Options.FocalAlpha));
        Reject(o => o.FocalAlpha = double.NegativeInfinity, nameof(SAM21Options.FocalAlpha));
        Reject(o => o.LearningRate = double.PositiveInfinity, nameof(SAM21Options.LearningRate));
        Reject(o => o.ImageEncoderLearningRate = double.NaN, nameof(SAM21Options.ImageEncoderLearningRate));
        Reject(o => o.LayerDecay = double.NaN, nameof(SAM21Options.LayerDecay));
        Reject(o => o.DropPath = double.NaN, nameof(SAM21Options.DropPath));
        Reject(o => o.WeightDecay = double.PositiveInfinity, nameof(SAM21Options.WeightDecay));
        Reject(o => o.MaskFocalWeight = double.PositiveInfinity, nameof(SAM21Options.MaskFocalWeight));
        Reject(o => o.MaskDiceWeight = double.NaN, nameof(SAM21Options.MaskDiceWeight));
        Reject(o => o.OcclusionLossWeight = double.NaN, nameof(SAM21Options.OcclusionLossWeight));
        Reject(o => o.IouLossWeight = double.NaN, nameof(SAM21Options.IouLossWeight));
    }

    [Fact]
    public async Task Sam21_FractionalFocalLossTrainsAndClonesWithoutClassWeighting()
    {
        var settings = SmallSam21();
        settings.AutomaticMaskTraining = true;
        settings.FocalAlpha = -1;
        settings.FocalGamma = 0.5;
        settings.MaskDiceWeight = settings.OcclusionLossWeight = settings.IouLossWeight = 0;
        settings.TrainingSteps = 4;
        settings.WarmupSteps = 1;
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
        builder.ConfigureModel(new SAM21<double>(Architecture(32, 32, 3), options: settings));
        builder.ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(4,
            (i, _) => TrainingExample(i), batchSize: 2, numWorkers: 1),
            new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { Seed = 1, MaxSteps = 2 });
        using var fitted = await builder.BuildAsync();
        var probe = Image(3, 32, 32, 9).Reshape(new[] { 1, 3, 32, 32 });
        var scores = fitted.Predict(probe).ToArray();
        Assert.Equal(1024, scores.Length);
        Assert.All(scores, x => Assert.True(!double.IsNaN(x) && !double.IsInfinity(x)));
        using (var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(fitted.Clone()))
            Assert.Equal(scores, copy.Predict(probe).ToArray());
        Assert.Equal(scores, fitted.Predict(probe).ToArray());
    }

    [Fact]
    public void Sam21_AutomaticMasksRequirePixelSupervisionAndNoCorrections()
    {
        var interactive = SmallSam21();
        Assert.False(interactive.AutomaticMaskTraining);
        Assert.Equal(7, interactive.CorrectionPoints);
        var automatic = new SAM21Options(interactive) { AutomaticMaskTraining = true };
        Assert.Equal(0, automatic.CorrectionPoints);
        automatic.Validate();
        Assert.Equal(7, new SAM21Options(automatic) { AutomaticMaskTraining = false }.CorrectionPoints);
        automatic.CorrectionPoints = 1;
        Assert.Throws<ArgumentException>(() => automatic.Validate());
        automatic.CorrectionPoints = 0;
        automatic.MaskFocalWeight = automatic.MaskDiceWeight = 0;
        Assert.Throws<ArgumentException>(() => automatic.Validate());
    }

    [Fact]
    public async Task Sam21_AutomaticMasksLearnFromBothForegroundAndBackgroundAndCloneExactly()
    {
        async Task<(double[] Weights, double[] Prediction)> Fit(bool automatic, bool foreground)
        {
            var settings = SmallSam21();
            settings.AutomaticMaskTraining = automatic;
            settings.CorrectionPoints = 0;
            settings.TrainingSteps = 4;
            settings.WarmupSteps = 1;
            settings.OcclusionLossWeight = settings.IouLossWeight = 0;
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
            builder.ConfigureModel(new SAM21<double>(Architecture(32, 32, 3), options: settings));
            var data = new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(4,
                (i, _) => foreground ? TrainingExample(i) :
                    Task.FromResult((Image(3, 32, 32, i), new Tensor<double>(new[] { 1, 32, 32 }))),
                batchSize: 2, numWorkers: 1);
            builder.ConfigureDataLoader(data, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                Seed = 1, MaxSteps = 2
            });
            using var result = await builder.BuildAsync();
            var image = new Tensor<double>(Image(3, 32, 32, 9).ToArray(), new[] { 1, 3, 32, 32 });
            var logits = result.Predict(image).ToArray();
            Assert.Equal(32 * 32, logits.Length);
            Assert.All(logits, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
            using (var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone()))
                Assert.Equal(logits, copy.Predict(image).ToArray());
            Assert.Equal(logits, result.Predict(image).ToArray());
            return (result.GetParameters().ToArray(), logits);
        }

        var objects = await Fit(automatic: true, foreground: true);
        var background = await Fit(automatic: true, foreground: false);
        var interactive = await Fit(automatic: false, foreground: true);
        Assert.False(objects.Weights.SequenceEqual(background.Weights));
        Assert.False(objects.Prediction.SequenceEqual(background.Prediction));
        Assert.False(objects.Weights.SequenceEqual(interactive.Weights));
        Assert.False(objects.Prediction.SequenceEqual(interactive.Prediction));
    }

    [Fact]
    public async Task Sam21_BuilderTrainsBatchesAndKeepsTheResultIndependentOfItsClone()
    {
        var seen = new bool[4];
        var data = new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(seen.Length, (i, _) =>
        {
            seen[i] = true;
            return TrainingExample(i);
        }, batchSize: 2, numWorkers: 1);

        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(new SAM21<double>(Architecture(32, 32, 3), options: SmallSam21()));
        builder.ConfigureDataLoader(data, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
        {
            Seed = 1, MaxSteps = 2
        });
        using var result = await builder.BuildAsync();
        Assert.All(seen, value => Assert.True(value));
        var held = new Tensor<double>(Image(3, 32, 32, 9).ToArray(), new[] { 1, 3, 32, 32 });
        var predicted = result.Predict(held).ToArray();
        Assert.Equal(32 * 32, predicted.Length);
        Assert.All(predicted, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        using (var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone()))
            Assert.Equal(predicted, clone.Predict(held).ToArray());
        Assert.Equal(predicted, result.Predict(held).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Sam21_ImagePredictor_GivesMasksAtTheImageSize()
    {
        await Task.Yield();
        using var model = new SAM21<double>(Architecture(40, 48, 3), options: SmallSam21());
        model.SetImage(Image(3, 40, 48, 1));
        var points = model.SegmentFromPoints(new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 20.0, 15.0 })),
            new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { 1.0 })));
        Assert.Equal(new[] { 3, 40, 48 }, points.Masks.Shape.ToArray());
        Assert.Equal(3, points.Scores.Length);
        Assert.All(points.Masks.ToArray(), v => Assert.True(v == 0.0 || v == 1.0));
        var box = model.SegmentFromBox(new Tensor<double>(new[] { 4 }, new Vector<double>(new[] { 8.0, 6.0, 30.0, 28.0 })));
        Assert.Equal(new[] { 1, 40, 48 }, box.Masks.Shape.ToArray());
        // A previous result's low-resolution logits are the next mask prompt.
        var low = box.LowResLogits!;
        var refined = model.SegmentFromMask(AiDotNetEngine.Current.Reshape(low, new[] { low.Shape[2], low.Shape[3] }));
        Assert.Equal(new[] { 1, 40, 48 }, refined.Masks.Shape.ToArray());
        Assert.NotNull(model.SegmentEverything());
        var video = Enumerable.Range(0, 3).Select(t => Image(3, 40, 48, t)).ToList();
        var tracked = model.TrackObject(video, new float[,] { { 20, 15 } }, new[] { 1 });
        Assert.Equal(3, tracked.Count);
        Assert.All(tracked, m => Assert.Equal(new[] { 40, 48 }, m.Shape.ToArray()));
    }

    [Fact(Timeout = 600000)]
    public async Task MedSam2_Volume_PropagatesTheKeySliceBoxBothWays_EachFromAFreshState()
    {
        await Task.Yield();
        using var model = new MedSAM2<double>(Architecture(32, 32, 1), options: SmallMedSam2());
        var volume = new Tensor<double>(new[] { 1, 5, 32, 32 });
        for (int i = 0; i < volume.Length; i++) volume[i] = 0.5 + 0.5 * Math.Sin(0.13 * i);
        var box = new float[] { 6, 8, 24, 26 };
        var result = model.SegmentVolume(volume, keySlice: 2, box: box);
        Assert.Equal(new[] { 5, 32, 32 }, result.Labels.Shape.ToArray());
        Assert.Equal(new[] { 1, 5, 32, 32 }, result.Probabilities.Shape.ToArray());

        // The backward pass starts again from the key slice: slice 1's mask is what tracking slices 2 then 1 gives, with
        // none of the forward pass's memories.
        var backward = new Tensor<double>(new[] { 1, 2, 32, 32 });
        for (int s = 0; s < 2; s++)
            for (int j = 0; j < 32 * 32; j++) backward[s * 1024 + j] = volume[(2 - s) * 1024 + j];
        var fromKey = model.SegmentVolume(backward, keySlice: 0, box: box);
        for (int j = 0; j < 32 * 32; j++)
            Assert.Equal(fromKey.Probabilities[1024 + j], result.Probabilities[1024 + j], 9);
    }
}

