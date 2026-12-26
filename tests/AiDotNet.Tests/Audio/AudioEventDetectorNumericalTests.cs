#if NET5_0_OR_GREATER
using System.Reflection;
using System.Runtime.Serialization;
using AiDotNet.Audio.Classification;
using Xunit;

namespace AiDotNet.Tests.Audio;

public class AudioEventDetectorNumericalTests
{
    private static double Statistic<T>(string name, Tensor<T> values, params object[] extra)
    {
        var model = (AudioEventDetector<T>)FormatterServices.GetUninitializedObject(typeof(AudioEventDetector<T>));
        var arguments = new object[extra.Length + 1];
        arguments[0] = values;
        extra.CopyTo(arguments, 1);
        return Assert.IsType<double>((typeof(AudioEventDetector<T>).GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException(name)).Invoke(model, arguments));
    }

    [Fact]
    public void HalfEnergyAndSpectralReductions_RetainFiniteReferenceValues()
    {
        var spectrum = new Tensor<Half>(Enumerable.Repeat((Half)60000, 12).ToArray(), new[] { 3, 4 });
        Assert.Equal(3600000000.0, Statistic("ComputeEnergy", spectrum));
        Assert.Equal(1.5, Statistic("ComputeSpectralCentroid", spectrum), 12);
        Assert.Equal(1.0, Statistic("ComputeSpectralFlatness", spectrum), 12);
        Assert.Equal(60000.0, Statistic("ComputeBandEnergy", spectrum, 1, 3));
    }

    [Fact]
    public void HalfSilentSpectrum_FlatnessKeepsPositiveLogFloor()
    {
        Assert.Equal(1.0, Statistic("ComputeSpectralFlatness", new Tensor<Half>(new[] { 2, 4 })), 12);
    }

    [Fact]
    public void EmptyStatistics_PreserveExistingBoundarySemantics()
    {
        var empty = new Tensor<double>(new[] { 0, 4 });
        Assert.True(double.IsNaN(Statistic("ComputeEnergy", empty)));
        Assert.Equal(0.0, Statistic("ComputeSpectralCentroid", empty));
        Assert.Equal(0.0, Statistic("ComputeSpectralFlatness", empty));
        Assert.Equal(0.0, Statistic("ComputeBandEnergy", empty, 0, 4));
    }

    [Fact]
    public async Task AiModelResult_Predict_MatchesDirectModelPredict_AfterBuildAndReload()
    {
        var options = new AudioEventDetectorOptions
        {
            SampleRate = 16000,
            NumMels = 16,
            PatchFrames = 16,
            BaseChannels = 4,
            StageDepths = [1, 1, 1, 1],
            CustomLabels = ["class_a", "class_b", "class_c"],
            Seed = 42,
        };
        var arch = new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<float>(
            inputType: AiDotNet.Enums.InputType.TwoDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.MultiLabelClassification,
            inputHeight: 16,
            inputWidth: 16,
            outputSize: 3);
        var model = new AudioEventDetector<float>(arch, options);

        // Create 6 distinct class-separable log-mel patches [16, 16] with 3 classes.
        var inputs = new Tensor<float>[6];
        var targets = new Tensor<float>[6];
        for (int i = 0; i < 6; i++)
        {
            int cls = i % 3;
            var x = new Tensor<float>([16, 16]);
            var span = x.Data.Span;
            for (int r = 0; r < 16; r++)
            {
                for (int c = 0; c < 16; c++)
                {
                    bool active = (cls == 0 && r < 5) || (cls == 1 && r >= 5 && r < 11) || (cls == 2 && r >= 11);
                    span[r * 16 + c] = active ? 2.5f : -1.0f;
                }
            }
            inputs[i] = x;

            var y = new Tensor<float>([3]);
            y.Data.Span[cls] = 1.0f;
            targets[i] = y;
        }

        // Stack into batch [6, 16, 16] and [6, 3]
        var batchIn = new Tensor<float>([6, 16, 16]);
        var batchOut = new Tensor<float>([6, 3]);
        for (int i = 0; i < 6; i++)
        {
            inputs[i].Data.Span.CopyTo(batchIn.Data.Span.Slice(i * 256, 256));
            targets[i].Data.Span.CopyTo(batchOut.Data.Span.Slice(i * 3, 3));
        }

        // Build through AiModelBuilder
        var builder = new AiDotNet.AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(batchIn, batchOut));

        var builtResult = await builder.BuildAsync();
        var directPred = model.Predict(batchIn);
        var builtPred = builtResult.Predict(batchIn);

        Assert.Equal(directPred.Shape.ToArray(), builtPred.Shape.ToArray());
        for (int i = 0; i < directPred.Length; i++)
        {
            Assert.Equal(directPred[i], builtPred[i], 3);
        }

        // Predictions across distinct inputs must not collapse to a constant vector.
        bool anySampleDiffers = false;
        for (int c = 0; c < 3; c++)
        {
            if (Math.Abs(builtPred[0, c] - builtPred[1, c]) > 1e-4f)
                anySampleDiffers = true;
        }
        Assert.True(anySampleDiffers, "AiModelResult.Predict collapsed distinct samples to identical probabilities.");

        // Also verify BuildForInference on the exact same model (exercises InferenceOptimizer Conv+BN folding).
        var inferResult = new AiDotNet.AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .BuildForInference();
        var inferPred = inferResult.Predict(batchIn);
        Assert.Equal(directPred.Shape.ToArray(), inferPred.Shape.ToArray());
        for (int i = 0; i < directPred.Length; i++)
        {
            Assert.Equal(directPred[i], inferPred[i], 3);
        }

        // Also verify SaveModel + LoadModel round-trip through AiModelBuilder.
        string tempPath = Path.Combine(Path.GetTempPath(), $"aed_roundtrip_{Guid.NewGuid():N}.aimf");
        try
        {
            builder.SaveModel(builtResult, tempPath);
            var reloaded = new AiDotNet.AiModelBuilder<float, Tensor<float>, Tensor<float>>().LoadModel(tempPath);
            var reloadedPred = reloaded.Predict(batchIn);
            Assert.Equal(directPred.Shape.ToArray(), reloadedPred.Shape.ToArray());
            for (int i = 0; i < directPred.Length; i++)
            {
                Assert.Equal(directPred[i], reloadedPred[i], 3);
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }
}
#endif
