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
    public void TypedNetworkLoadsPreAimfWeightsAndResavesAsAimf()
    {
        // The pre-AIMF v4 file format stored layer shapes, metadata, parameters and extras.
        // Construct it independently of today's writer so this also tests the old decoder.
        string legacy = Path.GetTempFileName();
        string current = Path.GetTempFileName();
        try
        {
            using (var writer = new BinaryWriter(File.Create(legacy)))
            {
                writer.Write(0x4E444941); // AIDN
                writer.Write(4);
                writer.Write(1); // one dense layer with input/output shape [1]
                WriteLegacyDenseLayer(writer, 2.5);
            }

            Assert.False(ModelLoader.IsSelfDescribing(legacy));
            var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
            var restored = new FeedForwardNeuralNetwork<double>(architecture);
            restored.LoadModel(legacy);
            Assert.Equal(new[] { 2.5, 0.75 }, restored.GetParameters().ToArray());

            restored.SaveModel(current);
            Assert.True(ModelLoader.IsSelfDescribing(current));
            var loaded = Assert.IsType<FeedForwardNeuralNetwork<double>>(ModelLoader.Load<double>(current));
            Assert.Equal(restored.GetParameters().ToArray(), loaded.GetParameters().ToArray());
        }
        finally
        {
            File.Delete(legacy);
            File.Delete(current);
        }
    }

    private static void WriteLegacyDenseLayer(BinaryWriter writer, double weight)
    {
        writer.Write("DenseLayer`1");
        writer.Write(1); // input rank and size
        writer.Write(1);
        writer.Write(1); // output rank and size
        writer.Write(1);
        writer.Write(0); // metadata entries
        writer.Write(2);
        writer.Write(weight);
        writer.Write(0.75); // bias
        writer.Write(0); // extra parameters
    }

    [Theory]
    [InlineData("truncated-header")]
    [InlineData("future-version")]
    [InlineData("truncated-second-layer")]
    public void InvalidPreAimfFilePreservesLiveModel(string corruption)
    {
        string path = Path.GetTempFileName();
        try
        {
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write(0x4E444941);
                writer.Write(4);
                writer.Write(1);
                WriteLegacyDenseLayer(writer, 2.5);
            }
            var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
            using var model = new FeedForwardNeuralNetwork<double>(architecture);
            model.LoadModel(path);
            var layer = Assert.Single(model.Layers);
            var input = new Tensor<double>(new[] { 1 });
            input[0] = 2;
            var expected = model.Predict(input).ToArray();
            model.SetTrainingMode(true);
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write(0x4E444941);
                if (corruption == "future-version") writer.Write(int.MaxValue);
                if (corruption == "truncated-second-layer")
                {
                    writer.Write(4);
                    writer.Write(2);
                    WriteLegacyDenseLayer(writer, -5);
                }
            }
            if (corruption == "future-version")
                Assert.Throws<InvalidDataException>(() => model.LoadModel(path));
            else
                Assert.Throws<EndOfStreamException>(() => model.LoadModel(path));
            Assert.True(model.IsTrainingMode);
            Assert.Same(layer, Assert.Single(model.Layers));
            Assert.Equal(new[] { 2.5, 0.75 }, model.GetParameters().ToArray());
            Assert.Equal(expected, model.Predict(input).ToArray());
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
        writer.Write(ModelFileHeader.CurrentEnvelopeVersion);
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
