using System.Threading.Tasks;
namespace AiDotNet.Tests.UnitTests.Serialization;

using System;
using System.IO;
using System.Text;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

public class ModelLoaderTests
{
    [Fact]
    public void TypedNetworkRequiresAnAimfEnvelopeBeforeChangingLiveState()
    {
        string path = Path.GetTempFileName();
        try
        {
            var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
            using var model = new FeedForwardNeuralNetwork<double>(architecture);
            var input = new Tensor<double>(new[] { 1 });
            input[0] = 2;
            var prediction = model.Predict(input).ToArray();
            var parameters = model.GetParameters().ToArray();
            model.SaveModel(path);
            byte[] file = File.ReadAllBytes(path);

            // Change the live state after saving so a loader that validates the file but never restores the model
            // fails the equality checks below.
            var perturbed = new double[parameters.Length];
            for (int i = 0; i < perturbed.Length; i++) perturbed[i] = parameters[i] + 0.5;
            model.SetParameters(new Vector<double>(perturbed));
            Assert.NotEqual(parameters, model.GetParameters().ToArray());
            Assert.NotEqual(prediction, model.Predict(input).ToArray());

            model.LoadModel(path);
            Assert.Equal(parameters, model.GetParameters().ToArray());
            Assert.Equal(prediction, model.Predict(input).ToArray());

            model.SetTrainingMode(true);
            var layers = model.Layers.ToArray();
            File.WriteAllBytes(path, ModelFileHeader.ExtractPayload(file));
            var error = Assert.Throws<InvalidOperationException>(() => model.LoadModel(path));
            Assert.Contains("AIMF", error.Message);
            Assert.True(model.IsTrainingMode);
            Assert.Equal(layers.Length, model.LayerCount);
            for (int i = 0; i < layers.Length; ++i) Assert.Same(layers[i], model.Layers[i]);
            Assert.Equal(parameters, model.GetParameters().ToArray());
            Assert.Equal(prediction, model.Predict(input).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void UnsupportedNetworkVersionsFailBeforeRestoringState()
    {
        string path = Path.GetTempFileName();
        try
        {
            var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
            using var model = new FeedForwardNeuralNetwork<double>(architecture);
            var input = new Tensor<double>(new[] { 1 });
            input[0] = 2;
            var prediction = model.Predict(input).ToArray();
            var parameters = model.GetParameters().ToArray();
            model.SaveModel(path);
            var file = File.ReadAllBytes(path);
            var header = ModelFileHeader.ReadHeader(file);
            using var stream = new MemoryStream(file);
            using var reader = new BinaryReader(stream);
            using var writer = new BinaryWriter(stream);
            stream.Position = header.HeaderLength;
            Assert.Equal(0x4E444941, reader.ReadInt32());
            Assert.Equal(10, reader.ReadInt32());
            model.SetTrainingMode(true);
            var layers = model.Layers.ToArray();
            for (int version = 0; version <= 11; ++version)
            {
                if (version == 10) continue;
                stream.Position = header.HeaderLength + sizeof(int);
                writer.Write(version);
                File.WriteAllBytes(path, file);
                Assert.Throws<InvalidDataException>(() => model.LoadModel(path));
                // The raw payload bytes, not ExtractPayload: its digest check would reject the edit before the
                // network's own version check runs.
                Assert.Throws<InvalidDataException>(() => model.Deserialize(file.Skip(header.HeaderLength).ToArray()));
            }
            Assert.Throws<InvalidDataException>(() => model.Deserialize(new byte[8]));
            Assert.Throws<InvalidDataException>(() => model.Deserialize(new byte[] { 65, 73, 68, 78 }));
            Assert.True(model.IsTrainingMode);
            Assert.Equal(layers.Length, model.LayerCount);
            for (int i = 0; i < layers.Length; ++i) Assert.Same(layers[i], model.Layers[i]);
            Assert.Equal(parameters, model.GetParameters().ToArray());
            Assert.Equal(prediction, model.Predict(input).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task IsSelfDescribing_ReturnsFalseForMissingFile()
    {
        Assert.False(ModelLoader.IsSelfDescribing("nonexistent_file_99999.bin"));
    }

    [Fact(Timeout = 60000)]
    public async Task IsSelfDescribing_ReturnsTrueForAimfFile()
    {
        var tempFile = Path.Combine(Path.GetTempPath(), $"aimf_isd_{Guid.NewGuid():N}.bin");
        try
        {
            var model = new StubModelSerializer { Payload = new byte[] { 1, 2, 3 } };
            byte[] wrapped = ModelFileHeader.WrapWithHeader(
                model.Payload, model, Array.Empty<int>(), Array.Empty<int>(), SerializationFormat.Binary);
            File.WriteAllBytes(tempFile, wrapped);

            Assert.True(ModelLoader.IsSelfDescribing(tempFile));
        }
        finally
        {
            if (File.Exists(tempFile))
            {
                File.Delete(tempFile);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task IsSelfDescribing_ReturnsFalseForLegacyFile()
    {
        var tempFile = Path.Combine(Path.GetTempPath(), $"legacy_isd_{Guid.NewGuid():N}.bin");
        try
        {
            File.WriteAllBytes(tempFile, new byte[] { 0xFF, 0xFE, 0xFD, 0xFC, 0x00 });

            Assert.False(ModelLoader.IsSelfDescribing(tempFile));
        }
        finally
        {
            if (File.Exists(tempFile))
            {
                File.Delete(tempFile);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Inspect_ThrowsOnNullPath()
    {
        Assert.Throws<ArgumentException>(() => ModelLoader.Inspect(global::AiDotNet.Tests.TestNull.Of<string>()));
    }

    [Fact(Timeout = 60000)]
    public async Task Inspect_ThrowsOnEmptyPath()
    {
        Assert.Throws<ArgumentException>(() => ModelLoader.Inspect(""));
    }

    [Fact(Timeout = 60000)]
    public async Task Inspect_ThrowsOnMissingFile()
    {
        Assert.Throws<FileNotFoundException>(() =>
            ModelLoader.Inspect("definitely_not_a_real_file_abc123.bin"));
    }

    [Fact(Timeout = 60000)]
    public async Task Inspect_ReturnsHeaderInfo()
    {
        var tempFile = Path.Combine(Path.GetTempPath(), $"aimf_inspect_{Guid.NewGuid():N}.bin");
        try
        {
            var model = new StubModelSerializer
            {
                Payload = new byte[] { 10, 20, 30 },
                InputShapeValue = new[] { 28, 28 },
                OutputShapeValue = new[] { 10 }
            };
            byte[] wrapped = ModelFileHeader.WrapWithHeader(
                model.Payload, model, model.GetInputShape(), model.GetOutputShape(), SerializationFormat.Binary);
            File.WriteAllBytes(tempFile, wrapped);

            ModelFileInfo info = ModelLoader.Inspect(tempFile);

            Assert.Equal(typeof(StubModelSerializer).Name, info.TypeName);
            Assert.Equal(new[] { 28, 28 }, info.InputShape);
            Assert.Equal(new[] { 10 }, info.OutputShape);
            Assert.Equal(SerializationFormat.Binary, info.Format);
            Assert.Equal(3, info.PayloadLength);
        }
        finally
        {
            if (File.Exists(tempFile))
            {
                File.Delete(tempFile);
            }
        }
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Inspect_AllocationIsIndependentOfPayloadSize()
    {
        var path = Path.GetTempFileName();
        try
        {
            var model = new StubModelSerializer();
            byte[] envelope = ModelFileHeader.WrapWithHeader(Array.Empty<byte>(), model,
                new[] { 2 }, new[] { 1 }, SerializationFormat.Binary);
            const int payloadSize = 4 * 1024 * 1024;
            using (var file = File.Create(path))
            using (var writer = new BinaryWriter(file))
            {
                file.Write(envelope, 0, envelope.Length - sizeof(long));
                writer.Write((long)payloadSize);
                file.SetLength(envelope.Length + payloadSize);
            }

            ModelLoader.Inspect(path);
            long before = GC.GetAllocatedBytesForCurrentThread();
            var info = ModelLoader.Inspect(path);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

            Assert.Equal(payloadSize, info.PayloadLength);
            Assert.Equal(envelope.Length, info.HeaderLength);
            Assert.InRange(allocated, 0L, 128 * 1024L);
        }
        finally
        {
            File.Delete(path);
        }
    }
#endif

    [Fact(Timeout = 60000)]
    public async Task Load_ThrowsOnNullPath()
    {
        Assert.Throws<ArgumentException>(() => ModelLoader.Load<double>(global::AiDotNet.Tests.TestNull.Of<string>()));
    }

    [Fact(Timeout = 60000)]
    public async Task Load_ThrowsOnEmptyPath()
    {
        Assert.Throws<ArgumentException>(() => ModelLoader.Load<double>(""));
    }

    [Fact(Timeout = 60000)]
    public async Task Load_ThrowsOnMissingFile()
    {
        Assert.Throws<FileNotFoundException>(() =>
            ModelLoader.Load<double>("no_such_model_xyz.aimf"));
    }

    [Fact(Timeout = 60000)]
    public async Task Load_ThrowsOnLegacyFile()
    {
        var tempFile = Path.Combine(Path.GetTempPath(), $"legacy_load_{Guid.NewGuid():N}.bin");
        try
        {
            File.WriteAllBytes(tempFile, Encoding.UTF8.GetBytes("not-aimf-data"));

            var ex = Assert.Throws<InvalidOperationException>(() => ModelLoader.Load<double>(tempFile));
            Assert.Contains("AIMF", ex.Message);
        }
        finally
        {
            if (File.Exists(tempFile))
            {
                File.Delete(tempFile);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromBytes_ThrowsOnNull()
    {
        Assert.Throws<ArgumentNullException>(() => ModelLoader.LoadFromBytes<double>(global::AiDotNet.Tests.TestNull.Of<byte[]>()));
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromBytes_ThrowsOnNonAimfData()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            ModelLoader.LoadFromBytes<double>(new byte[] { 0x00, 0x01, 0x02, 0x03, 0x04 }));
        Assert.Contains("AIMF", ex.Message);
    }

    [Theory]
    [InlineData("ClaudeVision`1", "AnthropicChatClient")]
    [InlineData("AiDotNet.VisionLanguage.Proprietary.GeminiVision`1[[System.Double]]", "GeminiChatClient")]
    [InlineData("GrokVision", "OpenAIChatClient")]
    [InlineData("FTTransformerClassifier`1", "FTTransformerNetwork")]
    [InlineData("AutoIntRegression`1", "AutoIntNetwork")]
    [InlineData("GANDALFClassifier`1", "GANDALFNetwork")]
    [InlineData("SAINTClassifier`1", "SAINTNetwork")]
    [InlineData("TabTransformerBase`1", "TabTransformerNetwork")]
    [InlineData("TabTransformerClassifier`1", "TabTransformerNetwork")]
    [InlineData("TabTransformerRegression`1", "TabTransformerNetwork")]
    public void ARemovedModel_IsNamedWithItsReplacement(string savedName, string replacement)
    {
        string? advice = RemovedModels.Advice(savedName);

        Assert.Contains(replacement, advice);
        Assert.Contains("trained again", advice);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromBytes_FileOfARemovedModel_NamesTheReplacement()
    {
        await Task.Yield();
        // The class is gone, so the file is written under a name of the same length and renamed afterwards.
        byte[] file = ModelFileHeader.WrapWithHeader(
            new byte[] { 1, 2 }, new XANDALFClassifier(), new[] { 4 }, new[] { 1 }, SerializationFormat.Binary);
        byte[] written = System.Text.Encoding.UTF8.GetBytes(nameof(XANDALFClassifier));
        int renamed = 0;
        for (int i = 0; i + written.Length <= file.Length; i++)
        {
            if (!file.AsSpan(i, written.Length).SequenceEqual(written)) continue;
            file[i] = (byte)'G';
            renamed++;
        }
        Assert.True(renamed > 0);

        var error = Assert.Throws<InvalidOperationException>(() => ModelLoader.LoadFromBytes<double>(file));

        Assert.Contains("GANDALFNetwork<T>", error.Message);
        Assert.Contains("trained again", error.Message);
    }

    private sealed class XANDALFClassifier : StubModelSerializer
    {
    }

    [Theory]
    [InlineData("StubModelSerializer")]
    [InlineData("MyClaudeVision`1")]
    public void AnotherUnknownModel_KeepsTheRegistrationAdvice(string savedName) => Assert.Null(RemovedModels.Advice(savedName));

    [Fact(Timeout = 60000)]
    public async Task LoadFromBytes_StubModel_RoundTrip()
    {
        // Register the stub so the registry can resolve it
        ModelTypeRegistry.Register(typeof(StubModelSerializer).Name, typeof(StubModelSerializer));

        var payload = new byte[] { 0xCA, 0xFE, 0xBA, 0xBE };
        var model = new StubModelSerializer { Payload = payload };

        byte[] wrapped = ModelFileHeader.WrapWithHeader(
            payload, model, new[] { 4 }, new[] { 1 }, SerializationFormat.Binary);

        var loaded = ModelLoader.LoadFromBytes<double>(wrapped);

        Assert.NotNull(loaded);
        Assert.IsType<StubModelSerializer>(loaded);

        var loadedStub = (StubModelSerializer)loaded;
        Assert.Equal(payload, loadedStub.GetDeserializedData());
    }

    [Fact(Timeout = 60000)]
    public async Task Load_FileRoundTrip()
    {
        // Register the stub so the registry can resolve it
        ModelTypeRegistry.Register(typeof(StubModelSerializer).Name, typeof(StubModelSerializer));

        var tempFile = Path.Combine(Path.GetTempPath(), $"aimf_load_rt_{Guid.NewGuid():N}.bin");
        try
        {
            var payload = new byte[] { 0x11, 0x22, 0x33, 0x44, 0x55 };
            var model = new StubModelSerializer
            {
                Payload = payload,
                InputShapeValue = new[] { 5 },
                OutputShapeValue = new[] { 1 }
            };

            byte[] wrapped = ModelFileHeader.WrapWithHeader(
                payload, model, model.GetInputShape(), model.GetOutputShape(), SerializationFormat.Binary);
            File.WriteAllBytes(tempFile, wrapped);

            var loaded = ModelLoader.Load<double>(tempFile);

            Assert.NotNull(loaded);
            Assert.IsType<StubModelSerializer>(loaded);

            var loadedStub = (StubModelSerializer)loaded;
            Assert.Equal(payload, loadedStub.GetDeserializedData());
        }
        finally
        {
            if (File.Exists(tempFile))
            {
                File.Delete(tempFile);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromBytes_UnknownType_Throws()
    {
        // Create AIMF data with a type name that won't be in the registry
        // We'll manually craft the header with a fake type name
        var payload = new byte[] { 0x01 };
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);

        writer.Write(ModelFileHeader.AimfMagic);
        writer.Write(1); // envelope version 1: no metadata section or payload digest
        writer.Write((int)SerializationFormat.Binary);
        writer.Write("CompletelyFakeModel_NoSuchType_99999");
        writer.Write("Fake.Assembly.QualifiedName");
        writer.Write(0); // input shape rank
        writer.Write(0); // output shape rank
        writer.Write(0); // dynamic input dimension count
        writer.Write(0); // dynamic output dimension count
        writer.Write(0); // encryption scheme: None
        writer.Write((long)payload.Length);
        writer.Write(payload);
        writer.Flush();

        var data = ms.ToArray();

        var ex = Assert.Throws<InvalidOperationException>(() =>
            ModelLoader.LoadFromBytes<double>(data));
        Assert.Contains("Cannot resolve model type", ex.Message);
    }
}
