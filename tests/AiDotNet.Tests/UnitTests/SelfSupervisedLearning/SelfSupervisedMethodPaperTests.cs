using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SelfSupervisedLearning;

/// <summary>Checks that apply to several methods.</summary>
internal static class SelfSupervisedChecks
{
    /// <summary>Without settings, a method plans the published training.</summary>
    internal static void Plans(SelfSupervisedLearningMethodBase<double> method, int epochs, int batchSize, double peak, double decay, double? temperature)
    {
        Assert.Equal(epochs, method.PlannedEpochs);
        Assert.Equal(batchSize, method.BatchSize);
        Assert.Equal(decay, method.GetEffectiveWeightDecay(), 12);
        double highest = 0;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            method.OnEpochStart(epoch);
            highest = Math.Max(highest, method.GetEffectiveLearningRate());
        }

        Assert.Equal(peak, highest, 10);
        if (temperature is { } expected) Assert.Equal(expected, method.CurrentTemperature, 12);
    }

    /// <summary>Every setting that is not at its default leads to other weights after two steps.</summary>
    internal static void EverySettingCounts(
        Func<SelfSupervisedLearningConfig<double>, SelfSupervisedLearningMethodBase<double>> create, Func<SelfSupervisedLearningConfig<double>> start,
        Dictionary<string, Action<SelfSupervisedLearningConfig<double>>> changes, Tensor<double> batch, int firstEpoch = 0)
    {
        double[] After(Action<SelfSupervisedLearningConfig<double>> change)
        {
            var config = start();
            change(config);
            var method = create(config);
            method.PlanTraining(4, batch.Shape[0], 2);
            method.OnEpochStart(firstEpoch);
            for (int step = 0; step < 3; step++) method.TrainStep(batch);
            return method.GetParameters().ToArray();
        }

        double[] plain = After(_ => { });
        Assert.Equal(plain, After(_ => { }));
        foreach (var change in changes)
        {
            double[] changed = After(change.Value);
            Assert.True(changed.Length != plain.Length || changed.Zip(plain, (a, b) => Math.Abs(a - b)).Max() > 1e-13, $"{change.Key} changes nothing.");
        }
    }

    internal static Tensor<double> Images(int count = 4)
    {
        var random = RandomHelper.CreateSeededRandom(6);
        return new Tensor<double>(Enumerable.Range(0, count * 2 * 64).Select(_ => random.NextDouble()).ToArray(), new[] { count, 2, 8, 8 });
    }

    internal static Tensor<double> Rows(int count = 6)
    {
        var random = RandomHelper.CreateSeededRandom(6);
        return new Tensor<double>(Enumerable.Range(0, count * 5).Select(_ => 2 * random.NextDouble() - 1).ToArray(), new[] { count, 5 });
    }

    internal static SelfSupervisedLearningConfig<double> Small() => new()
    {
        Seed = 3, LearningRate = 5, WarmupEpochs = 0, ProjectorOutputDimension = 8, ProjectorHiddenDimension = 8,
    };
}

/// <summary>SimCLR against the published method.</summary>
public class SimCLRPaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("SimCLR");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new SimCLR<double>(SelfSupervisedReference.Encoder(), 8),
        epochs: 100, batchSize: 512, peak: 0.6, decay: 1e-4, temperature: 0.1);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new SimCLR<double>(SelfSupervisedReference.Encoder(), 8, config), SelfSupervisedChecks.Small,
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["ProjectorLayers"] = config => config.ProjectorLayers = 2,
            ["ProjectorHiddenDimension"] = config => config.ProjectorHiddenDimension = 9,
            ["ProjectorOutputDimension"] = config => config.ProjectorOutputDimension = 7,
        }, SelfSupervisedChecks.Rows());
}

/// <summary>BarlowTwins against the published method.</summary>
public class BarlowTwinsPaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("BarlowTwins");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new BarlowTwins<double>(SelfSupervisedReference.Encoder(), 8, new SelfSupervisedLearningConfig<double> { ProjectorHiddenDimension = 8, ProjectorOutputDimension = 8 }),
        epochs: 1000, batchSize: 2048, peak: 1.6, decay: 1e-06, temperature: null);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new BarlowTwins<double>(SelfSupervisedReference.Encoder(), 8, config), SelfSupervisedChecks.Small,
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["Lambda"] = config => config.BarlowTwins = new BarlowTwinsConfig { Lambda = 0.5 },
            ["ProjectorLayers"] = config => config.ProjectorLayers = 2,
        }, SelfSupervisedChecks.Rows());
}

/// <summary>SimSiam against the published method.</summary>
public class SimSiamPaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("SimSiam");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new SimSiam<double>(SelfSupervisedReference.Encoder(), 8, new SelfSupervisedLearningConfig<double> { ProjectorOutputDimension = 8 }),
        epochs: 100, batchSize: 512, peak: 0.1, decay: 1e-4, temperature: null);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new SimSiam<double>(SelfSupervisedReference.Encoder(), 8, config), () =>
        {
            var config = SelfSupervisedChecks.Small();
            config.SimSiam = new SimSiamConfig { PredictorHiddenDimension = 4 };
            return config;
        },
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["PredictorHiddenDimension"] = config => config.SimSiam = new SimSiamConfig { PredictorHiddenDimension = 3 },
            ["ConstantPredictorLearningRate"] = config => config.SimSiam = new SimSiamConfig { PredictorHiddenDimension = 4, ConstantPredictorLearningRate = true },
            ["Momentum"] = config => config.Momentum = 0.5,
        }, SelfSupervisedChecks.Rows(), firstEpoch: 1);
}

/// <summary>BYOL against the published method.</summary>
public class BYOLPaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("BYOL");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new BYOL<double>(SelfSupervisedReference.Encoder(), 8, new SelfSupervisedLearningConfig<double> { ProjectorHiddenDimension = 8, BYOL = new BYOLConfig { PredictorHiddenDimension = 8 } }),
        epochs: 1000, batchSize: 4096, peak: 3.2, decay: 1.5e-06, temperature: null);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new BYOL<double>(SelfSupervisedReference.Encoder(), 8, config), () =>
        {
            var config = SelfSupervisedChecks.Small();
            config.BYOL = new BYOLConfig { PredictorHiddenDimension = 4 };
            return config;
        },
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["BaseMomentum"] = config => config.BYOL = new BYOLConfig { PredictorHiddenDimension = 4, BaseMomentum = 0.5 },
            ["FinalMomentum"] = config => config.BYOL = new BYOLConfig { PredictorHiddenDimension = 4, FinalMomentum = 0.5 },
            ["PredictorHiddenDimension"] = config => config.BYOL = new BYOLConfig { PredictorHiddenDimension = 5 },
        }, SelfSupervisedChecks.Rows());
}

/// <summary>MoCo against the published method.</summary>
public class MoCoPaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("MoCo");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new MoCo<double>(SelfSupervisedReference.Encoder(), 8, new SelfSupervisedLearningConfig<double> { MoCo = new MoCoConfig { QueueSize = 16 } }),
        epochs: 200, batchSize: 256, peak: 0.03, decay: 1e-4, temperature: 0.07);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new MoCo<double>(SelfSupervisedReference.Encoder(), 8, config), () =>
        {
            var config = SelfSupervisedChecks.Small();
            config.MoCo = new MoCoConfig { QueueSize = 12 };
            return config;
        },
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["QueueSize"] = config => config.MoCo = new MoCoConfig { QueueSize = 24 },
            ["Momentum"] = config => config.MoCo = new MoCoConfig { QueueSize = 12, Momentum = 0.5 },
            ["UseMLPProjector"] = config => config.MoCo = new MoCoConfig { QueueSize = 12, UseMLPProjector = true },
        }, SelfSupervisedChecks.Rows());
}

/// <summary>MoCoV2 against the published method.</summary>
public class MoCoV2PaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("MoCoV2");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new MoCoV2<double>(SelfSupervisedReference.Encoder(), 8, new SelfSupervisedLearningConfig<double> { MoCo = new MoCoConfig { QueueSize = 16 } }),
        epochs: 200, batchSize: 256, peak: 0.03, decay: 1e-4, temperature: 0.2);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new MoCoV2<double>(SelfSupervisedReference.Encoder(), 8, config), () =>
        {
            var config = SelfSupervisedChecks.Small();
            config.MoCo = new MoCoConfig { QueueSize = 12 };
            return config;
        },
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["QueueSize"] = config => config.MoCo = new MoCoConfig { QueueSize = 24 },
            ["UseMLPProjector"] = config => config.MoCo = new MoCoConfig { QueueSize = 12, UseMLPProjector = false },
            ["Temperature"] = config => config.Temperature = 0.5,
        }, SelfSupervisedChecks.Rows());
}

/// <summary>MoCoV3 against the published method.</summary>
public class MoCoV3PaperTests
{
    [Fact]
    public void Trains_like_the_published_method() => SelfSupervisedReference.TrainOnFeatureVectors("MoCoV3");

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new MoCoV3<double>(SelfSupervisedReference.Encoder(), 8, new SelfSupervisedLearningConfig<double> { ProjectorHiddenDimension = 8 }),
        epochs: 300, batchSize: 4096, peak: 0.0024, decay: 0.1, temperature: 0.2);

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new MoCoV3<double>(SelfSupervisedReference.Encoder(), 8, config), SelfSupervisedChecks.Small,
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["Momentum"] = config => config.MoCo = new MoCoConfig { Momentum = 0.5 },
            ["Temperature"] = config => config.Temperature = 0.5,
            ["ProjectorLayers"] = config => config.ProjectorLayers = 2,
        }, SelfSupervisedChecks.Rows());
}

/// <summary>DINO against the official code.</summary>
public class SelfSupervisedLearningDINOPaperTests
{
    internal static SelfSupervisedLearningConfig<double> Start(DINOConfig dino) => new()
    {
        Seed = 3, LearningRate = 5, WarmupEpochs = 0, ProjectorOutputDimension = 10, ProjectorHiddenDimension = 8, DINO = dino,
        IBOT = new IBOTConfig { MaskShape = PatchMaskShape.Random },
    };

    internal static DINOConfig Dino(Action<DINOConfig>? change = null)
    {
        var settings = new DINOConfig { BottleneckDimension = 4, NumLocalCrops = 1, LocalCropSize = 4 };
        change?.Invoke(settings);
        return settings;
    }

    private static Action<SelfSupervisedLearningConfig<double>> With(Action<DINOConfig> change) => config => config.DINO = Dino(change);

    [Fact]
    public void Trains_like_the_official_code() => SelfSupervisedReference.TrainDistillation("DINO");

    [Fact]
    public void Plans_the_published_training()
    {
        var method = new DINO<double>(SelfSupervisedReference.Transformer(PatchPositionEncoding.Learned), 8,
            new SelfSupervisedLearningConfig<double> { ProjectorOutputDimension = 10, ProjectorHiddenDimension = 8 });
        SelfSupervisedChecks.Plans(method, epochs: 100, batchSize: 64, peak: 1.25e-4, decay: 0.04, temperature: 0.1);
        Assert.Equal(0.04, method.TeacherTemperature, 12);
    }

    [Fact]
    public void Every_setting_counts() => SelfSupervisedChecks.EverySettingCounts(
        config => new DINO<double>(SelfSupervisedReference.Transformer(PatchPositionEncoding.Learned), 8, config), () => Start(Dino()),
        new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["StudentTemperature"] = With(dino => dino.StudentTemperature = 0.3),
            ["TeacherTemperatureStart"] = With(dino => dino.TeacherTemperatureStart = 0.09),
            ["TeacherTemperatureEnd"] = With(dino => dino.TeacherTemperatureEnd = 0.2),
            ["TeacherTemperatureWarmupEpochs"] = With(dino => { dino.TeacherTemperatureEnd = 0.2; dino.TeacherTemperatureWarmupEpochs = 3; }),
            ["CenterMomentum"] = With(dino => dino.CenterMomentum = 0.1),
            ["BaseMomentum"] = With(dino => dino.BaseMomentum = 0.5),
            ["FinalMomentum"] = With(dino => dino.FinalMomentum = 0.5),
            ["NumLocalCrops"] = With(dino => dino.NumLocalCrops = 2),
            ["LocalCropSize"] = With(dino => dino.LocalCropSize = 6),
            ["BottleneckDimension"] = With(dino => dino.BottleneckDimension = 5),
            ["UseBatchNormInHead"] = With(dino => dino.UseBatchNormInHead = true),
            ["LearnPrototypeLength"] = With(dino => dino.LearnPrototypeLength = true),
            ["FreezeLastLayerEpochs"] = With(dino => dino.FreezeLastLayerEpochs = 3),
            ["LocalViewAugmentation"] = config => config.LocalViewAugmentation = new ViewAugmentation { OutputSize = 4, BlurProbability = 0 },
            ["ClipPerParameter"] = config => config.ClipPerParameter = false,
        }, SelfSupervisedChecks.Images(), firstEpoch: 2);
}

/// <summary>iBOT against the official code.</summary>
public class iBOTPaperTests
{
    [Fact]
    public void Trains_like_the_official_code() => SelfSupervisedReference.TrainDistillation("iBOT");

    [Fact]
    public void Plans_the_published_training()
    {
        var method = new iBOT<double>(SelfSupervisedReference.Transformer(PatchPositionEncoding.Learned),
            new SelfSupervisedLearningConfig<double> { ProjectorOutputDimension = 10, ProjectorHiddenDimension = 8 });
        SelfSupervisedChecks.Plans(method, epochs: 100, batchSize: 128, peak: 2.5e-4, decay: 0.04, temperature: 0.1);
        method.OnEpochStart(0);
        Assert.Equal(0.04, method.TeacherPatchTemperature, 12);
        method.OnEpochStart(30);
        Assert.Equal(0.07, method.TeacherPatchTemperature, 12);
    }

    [Fact]
    public void Every_setting_counts()
    {
        Action<SelfSupervisedLearningConfig<double>> With(Action<IBOTConfig> change) => config =>
        {
            config.IBOT = new IBOTConfig { MaskShape = PatchMaskShape.Random };
            change(config.IBOT);
        };
        SelfSupervisedChecks.EverySettingCounts(
            config => new iBOT<double>(SelfSupervisedReference.Transformer(PatchPositionEncoding.Learned), config),
            () => SelfSupervisedLearningDINOPaperTests.Start(SelfSupervisedLearningDINOPaperTests.Dino()),
            new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
            {
                ["MaskRatio"] = With(ibot => ibot.MaskRatio = 0.6),
                ["MaskRatioSpread"] = With(ibot => ibot.MaskRatioSpread = 0.25),
                ["MaskProbability"] = With(ibot => ibot.MaskProbability = 0.3),
                ["MaskShape"] = With(ibot => ibot.MaskShape = PatchMaskShape.Block),
                ["MaskStartEpoch"] = With(ibot => ibot.MaskStartEpoch = 3),
                ["TeacherPatchTemperatureStart"] = With(ibot => ibot.TeacherPatchTemperatureStart = 0.09),
                ["TeacherPatchTemperatureEnd"] = With(ibot => ibot.TeacherPatchTemperatureEnd = 0.2),
                ["PatchCenterMomentum"] = With(ibot => ibot.PatchCenterMomentum = 0.1),
                ["ClassLossWeight"] = With(ibot => ibot.ClassLossWeight = 0.2),
                ["PatchLossWeight"] = With(ibot => ibot.PatchLossWeight = 0.2),
                ["PatchOutputDimension"] = With(ibot => { ibot.PatchOutputDimension = 7; ibot.ShareTeacherHead = false; }),
                ["ShareStudentHead"] = With(ibot => ibot.ShareStudentHead = true),
                ["ShareTeacherHead"] = With(ibot => ibot.ShareTeacherHead = false),
            }, SelfSupervisedChecks.Images(), firstEpoch: 2);
    }
}

/// <summary>MAE against the official code.</summary>
public class MAEPaperTests
{
    [Theory]
    [InlineData("MAE", true)]
    [InlineData("MAEPixels", false)]
    public void Trains_like_the_official_code(string reference, bool normalizedTarget)
        => SelfSupervisedReference.TrainMaskedAutoencoder(reference, normalizedTarget);

    [Fact]
    public void Plans_the_published_training() => SelfSupervisedChecks.Plans(
        new MAE<double>(SelfSupervisedReference.Transformer(PatchPositionEncoding.SineCosine),
            new SelfSupervisedLearningConfig<double> { MAE = new MAEConfig { DecoderEmbedDimension = 8, DecoderDepth = 1, DecoderNumHeads = 2 } }),
        epochs: 800, batchSize: 4096, peak: 2.4e-3, decay: 0.05, temperature: null);

    [Fact]
    public void Every_setting_counts()
    {
        Action<SelfSupervisedLearningConfig<double>> With(Action<MAEConfig> change) => config =>
        {
            config.MAE = new MAEConfig { DecoderEmbedDimension = 8, DecoderDepth = 1, DecoderNumHeads = 2 };
            change(config.MAE);
        };
        SelfSupervisedChecks.EverySettingCounts(
            config => new MAE<double>(SelfSupervisedReference.Transformer(PatchPositionEncoding.SineCosine), config),
            () =>
            {
                var config = SelfSupervisedChecks.Small();
                With(_ => { })(config);
                return config;
            },
            new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
            {
                ["MaskRatio"] = With(mae => mae.MaskRatio = 0.5),
                ["DecoderEmbedDimension"] = With(mae => mae.DecoderEmbedDimension = 12),
                ["DecoderDepth"] = With(mae => mae.DecoderDepth = 2),
                ["DecoderNumHeads"] = With(mae => mae.DecoderNumHeads = 4),
                ["DecoderFeedForwardRatio"] = With(mae => mae.DecoderFeedForwardRatio = 2),
                ["NormalizeTarget"] = With(mae => mae.NormalizeTarget = false),
            }, SelfSupervisedChecks.Images());
    }
}

/// <summary>The encoder against DINO's vision transformer, and the augmentations against torchvision.</summary>
public class SelfSupervisedVisionTransformerPaperTests
{
    [Fact]
    public void Encodes_like_the_official_code() => SelfSupervisedReference.EncodeImages();

    [Fact]
    public void Augmentations_match_torchvision() => SelfSupervisedReference.CompareAugmentations();

    [Fact]
    public void A_copy_and_a_saved_encoder_give_the_same_output()
    {
        var images = SelfSupervisedChecks.Images();
        foreach (var positions in new[] { PatchPositionEncoding.Learned, PatchPositionEncoding.SineCosine })
        {
            var encoder = SelfSupervisedReference.Transformer(positions);
            double[] expected = encoder.Predict(images).ToArray();
            Assert.Equal(expected, encoder.Predict(images).ToArray());
            Assert.Equal(expected, encoder.DeepCopy().Predict(images).ToArray());
            var restored = SelfSupervisedReference.Transformer(positions);
            restored.Deserialize(encoder.Serialize());
            Assert.Equal(expected, restored.Predict(images).ToArray());
        }
    }
}

/// <summary>The head of DINO against the official code.</summary>
public class PrototypeHeadPaperTests
{
    [Fact]
    public void Projects_like_the_official_code() => SelfSupervisedReference.ProjectOnPrototypes();
}
