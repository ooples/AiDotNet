using System;
using System.IO;
using System.Threading.Tasks;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

public class SeedAndAlphaLifecycleRegressionTests
{
    [Fact]
    public async Task CalibratedClassifier_SeedSurvivesDeepCopyAndSaveLoad()
    {
        var x = new Matrix<double>(new double[,]
        {
            { -2.0, -1.5 }, { -1.8, -1.2 }, { -1.5, -1.0 }, { -1.2, -0.8 },
            { -1.0, -0.5 }, { -0.8, -0.4 }, { -0.6, -0.2 }, { -0.4, -0.1 },
            {  0.4,  0.1 }, {  0.6,  0.2 }, {  0.8,  0.4 }, {  1.0,  0.5 },
            {  1.2,  0.8 }, {  1.5,  1.0 }, {  1.8,  1.2 }, {  2.0,  1.5 },
        });
        var y = new Vector<double>(new double[]
        {
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
        });

        using var trained = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CalibratedClassifier<double>())
            .BuildAsync(x, y);

        var configurable = Assert.IsAssignableFrom<IConfigurableModel<double>>(trained.Model);
        var options = configurable.GetOptions();
        options.Seed = 20;

        string path = Path.Combine(Path.GetTempPath(), $"aidotnet-cal-seed-{Guid.NewGuid():N}.bin");
        try
        {
            trained.SaveModel(path);
            using var copy = trained.Model.DeepCopy();
            int? copiedSeed = (copy as IConfigurableModel<double>)?.GetOptions().Seed;

            using var reloaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(
                path, _ => new CalibratedClassifier<double>());
            int? loadedSeed = (reloaded.Model as IConfigurableModel<double>)?.GetOptions().Seed;

            Assert.Equal(20, copiedSeed);
            Assert.Equal(20, loadedSeed);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public async Task BinaryRelevance_SeedSurvivesDeepCopyAndSaveLoad()
    {
        var x = new Matrix<float>(new float[,]
        {
            { -2.0f, -1.0f }, { -1.5f, -0.8f }, { -1.0f, -0.5f }, { -0.5f, -0.2f },
            {  0.5f,  0.2f }, {  1.0f,  0.5f }, {  1.5f,  0.8f }, {  2.0f,  1.0f },
        });
        var y = new Matrix<float>(new float[,]
        {
            { 0f, 1f }, { 0f, 1f }, { 0f, 0f }, { 0f, 0f },
            { 1f, 0f }, { 1f, 0f }, { 1f, 1f }, { 1f, 1f },
        });

        using var trained = await new AiModelBuilder<float, Matrix<float>, Matrix<float>>()
            .ConfigureModel(new BinaryRelevance<float>())
            .BuildAsync(x, y);

        var configurable = Assert.IsAssignableFrom<IConfigurableModel<float>>(trained.Model);
        var options = configurable.GetOptions();
        options.Seed = 20;

        string path = Path.Combine(Path.GetTempPath(), $"aidotnet-br-seed-{Guid.NewGuid():N}.bin");
        try
        {
            trained.SaveModel(path);
            using var copy = trained.Model.DeepCopy();
            int? copiedSeed = (copy as IConfigurableModel<float>)?.GetOptions().Seed;

            using var reloaded = AiModelResult<float, Matrix<float>, Matrix<float>>.LoadModel(
                path, _ => new BinaryRelevance<float>());
            int? loadedSeed = (reloaded.Model as IConfigurableModel<float>)?.GetOptions().Seed;

            Assert.Equal(20, copiedSeed);
            Assert.Equal(20, loadedSeed);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void ProgressiveGAN_AlphaChangeReachesCompiledStep()
    {
        static ProgressiveGAN<float> Create() => new(new ProgressiveGANOptions
        {
            LatentSize = 16,
            ImageChannels = 1,
            MaxResolutionLevel = 1,
            StartResolutionLevel = 1,
            GeneratorChannels = 8,
            DiscriminatorChannels = 8,
            AutomaticGrowth = false,
            Seed = 42,
        });

        var noise = new Tensor<float>([2, 16]);
        var images = new Tensor<float>([2, 1, 8, 8]);
        for (int i = 0; i < noise.Length; i++) noise[i] = ((i % 7) - 3) * 0.1f;
        for (int i = 0; i < images.Length; i++) images[i] = ((i % 5) - 2) * 0.1f;

        Vector<float> Run(bool compile, bool halveAlpha)
        {
            using var gan = Create();
            gan.SetTrainingMode(true);
            var saved = TensorCodecOptions.Current;
            try
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<float>.Invalidate(gan);
                for (int i = 0; i < 4; i++) gan.Train(noise, images);
                if (halveAlpha) gan.Alpha *= 0.5;
                for (int i = 0; i < 4; i++) gan.Train(noise, images);
                return gan.GetParameters();
            }
            finally
            {
                TensorCodecOptions.SetCurrent(saved);
                CompiledTapeTrainingStep<float>.Invalidate(gan);
            }
        }

        var unchangedEager = Run(compile: false, halveAlpha: false);
        var changedEager = Run(compile: false, halveAlpha: true);
        var unchangedCompiled = Run(compile: true, halveAlpha: false);
        var changedCompiled = Run(compile: true, halveAlpha: true);

        double MaxDiff(Vector<float> a, Vector<float> b)
        {
            double max = 0.0;
            for (int i = 0; i < a.Length; i++)
                max = Math.Max(max, Math.Abs(a[i] - b[i]));
            return max;
        }

        Assert.True(MaxDiff(unchangedEager, changedEager) > 0.0, "Changing Alpha must change eager training.");
        Assert.True(MaxDiff(unchangedCompiled, changedCompiled) > 0.0, "Changing Alpha must reach the compiled training step.");
        Assert.True(MaxDiff(changedEager, changedCompiled) < 1e-2, "Compiled and eager steps must agree after changing Alpha.");
    }
}
