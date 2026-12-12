using System;
using System.IO;
using System.Linq;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.StyleTransfer;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>
/// Model payloads past the 2 GB a single byte array holds must still save and load: the file and stream
/// paths stream the payload, and only the byte[] API refuses, up front and by name.
/// </summary>
public class StreamingModelSerializationTests
{
    private static StyDiffModel<double> CreateDiffusion(int seed) => new(
        predictor: new UNetNoisePredictor<double>(
            inputChannels: 4, outputChannels: 4, baseChannels: 8,
            channelMultipliers: new[] { 1 }, numResBlocks: 1, attentionResolutions: Array.Empty<int>(),
            contextDim: 8, numHeads: 2, inputHeight: 4, seed: seed),
        vae: new StandardVAE<double>(
            inputChannels: 3, latentChannels: 4, baseChannels: 8,
            channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: seed),
        seed: seed);

    private static UNetNoisePredictor<double> CreatePredictor(int seed, int baseChannels = 8) => new(
        inputChannels: 4, outputChannels: 4, baseChannels: baseChannels,
        channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: Array.Empty<int>(),
        contextDim: 0, numHeads: 2, inputHeight: 8, seed: seed);

    private static StandardVAE<double> CreateVae(int seed) => new(
        inputChannels: 3, latentChannels: 4, baseChannels: 8,
        channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: seed);

    private static FeedForwardNeuralNetwork<double> CreateNetwork() => new(new NeuralNetworkArchitecture<double>(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 3));

    /// <summary>
    /// The reported failure: a default SDXL-Lightning stack (~445M parameters, ~3.5 GB as written) threw
    /// "Array dimensions exceeded supported range" from deep inside a MemoryStream. The array API now refuses it
    /// before writing a byte and names the streaming alternative.
    /// </summary>
    [Fact]
    public void Serialize_DefaultSdxlLightning_RefusesTheByteArrayUpFrontAndNamesTheStreamingApi()
    {
        var model = new SDXLLightningModel<double>();

        var ex = Assert.Throws<NotSupportedException>(() => model.Serialize());

        Assert.Contains(nameof(IModelSerializer.SaveModel), ex.Message);
        Assert.Contains("Serialize(Stream)", ex.Message);
    }

    /// <summary>
    /// The bound the byte[] route relies on: the buffer refuses the first write past its limit rather than
    /// buffering gigabytes and failing later.
    /// </summary>
    [Fact]
    public void ChunkedBuffer_RefusesTheFirstWritePastItsLimit()
    {
        using var buffer = new ChunkedMemoryStream(16, length => new NotSupportedException($"limit {length}"));
        buffer.Write(new byte[16], 0, 16);

        var ex = Assert.Throws<NotSupportedException>(() => buffer.WriteByte(1));

        Assert.Equal("limit 17", ex.Message);
        Assert.Equal(16, buffer.Length);
    }

#if NET
    // GC.GetAllocatedBytesForCurrentThread does not exist on .NET Framework.
    /// <summary>
    /// Streaming a save holds no copy of the weights: the bytes allocated while writing are a small fraction
    /// of the bytes written. The previous route allocated the whole payload (and, for predictors and VAEs, a
    /// flat copy of every weight) before writing anything.
    /// </summary>
    [Fact]
    public void SerializeToStream_AllocatesFarLessThanItWrites()
    {
        var predictor = CreatePredictor(seed: 3, baseChannels: 64);
        // Materialize lazily-created weights first so the measurement sees only the save itself.
        predictor.Serialize(Stream.Null);

        using var sink = new CountingStream();
        long before = GC.GetAllocatedBytesForCurrentThread();
        predictor.Serialize(sink);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.True(sink.BytesWritten > 8_000_000, $"Payload too small to measure: {sink.BytesWritten:N0} bytes.");
        Assert.True(allocated < sink.BytesWritten / 8,
            $"Streaming {sink.BytesWritten:N0} bytes allocated {allocated:N0} bytes.");
    }
#endif

    /// <summary>
    /// Pre-existing bug: the generated declared state of every noise predictor also declared its layer fields
    /// (UNet's input/output convolutions and time-embedding MLP) as parameter sources, although the predictor's
    /// own payload already carries every layer it reaches. Each save wrote those weights twice and built a flat
    /// copy of each to do it, which is what made a streamed save allocate most of what it wrote.
    /// </summary>
    [Fact]
    public void Predictor_DeclaredState_DoesNotRepeatLayerWeights()
    {
        var predictor = CreatePredictor(seed: 3, baseChannels: 64);
        using var state = new MemoryStream();
        predictor.SaveState(state);
        using var full = new MemoryStream();
        predictor.Serialize(full);

        long trailer = full.Length - state.Length;
        Assert.True(trailer < 16 * 1024, $"The declared-state trailer is {trailer:N0} bytes on a {state.Length:N0}-byte payload.");

        // And the layers still restore from the payload alone.
        var target = CreatePredictor(seed: 9, baseChannels: 64);
        full.Position = 0;
        target.Deserialize(full);
        Assert.Equal(predictor.GetParameters().ToArray(), target.GetParameters().ToArray());
    }

    [Fact]
    public void Diffusion_StreamAndArrayForms_AreIdenticalAndRoundTrip()
    {
        var source = CreateDiffusion(seed: 1);
        var expected = source.GetParameters().ToArray();

        byte[] array = source.Serialize();
        using var stream = new MemoryStream();
        source.Serialize(stream);
        Assert.Equal(array, stream.ToArray());

        var target = CreateDiffusion(seed: 2);
        Assert.NotEqual(expected, target.GetParameters().ToArray());
        stream.Position = 0;
        target.Deserialize(stream);
        Assert.Equal(expected, target.GetParameters().ToArray());

        var fromArray = CreateDiffusion(seed: 4);
        fromArray.Deserialize(array);
        Assert.Equal(expected, fromArray.GetParameters().ToArray());
    }

    /// <summary>
    /// Pre-existing bug: a diffusion payload written before the per-tensor block (a flat vector after the scheduler
    /// config) could never be read back. The reader consumed the vector length to check for the per-tensor marker,
    /// then handed the vector to a reader that reads the length again, so it took the first weight as the length.
    /// </summary>
    [Fact]
    public void Diffusion_LegacyFlatPayload_LoadsBack()
    {
        var source = CreateDiffusion(seed: 1);
        var expected = source.GetParameters();
        var config = source.Scheduler.Config;
        using var legacy = new MemoryStream();
        using (var writer = new BinaryWriter(legacy, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(1);
            writer.Write(config.TrainTimesteps);
            writer.Write(config.BetaStart);
            writer.Write(config.BetaEnd);
            writer.Write((int)config.BetaSchedule);
            writer.Write((int)config.PredictionType);
            writer.Write(config.ClipSample);
            SerializationHelper<double>.SerializeVector(writer, expected);
        }

        var target = CreateDiffusion(seed: 2);
        legacy.Position = 0;
        target.LoadState(legacy);

        Assert.Equal(expected.ToArray(), target.GetParameters().ToArray());
    }

    [Fact]
    public void Diffusion_SaveModelAndLoadModel_RoundTripThroughAFile()
        => AssertFileRoundTrip(CreateDiffusion(seed: 1), CreateDiffusion(seed: 2),
            m => m.GetParameters().ToArray());

    [Fact]
    public void Predictor_SaveModelAndLoadModel_RoundTripThroughAFile()
        => AssertFileRoundTrip(CreatePredictor(seed: 1), CreatePredictor(seed: 2),
            m => m.GetParameters().ToArray());

    [Fact]
    public void Vae_SaveModelAndLoadModel_RoundTripThroughAFile()
        => AssertFileRoundTrip(CreateVae(seed: 1), CreateVae(seed: 2),
            m => m.GetParameters().ToArray());

    [Fact]
    public void Network_SaveModelAndLoadModel_RoundTripThroughAFile()
    {
        var source = CreateNetwork();
        var target = CreateNetwork();
        var perturbed = target.GetParameters().ToArray();
        for (int i = 0; i < perturbed.Length; i++) perturbed[i] += 0.25;
        target.SetParameters(new Vector<double>(perturbed));

        AssertFileRoundTrip(source, target, m => m.GetParameters().ToArray());
    }

    [Fact]
    public void Network_StreamAndArrayForms_AreIdentical_AndLoadStateReadsANonSeekableStream()
    {
        var source = CreateNetwork();
        var expected = source.GetParameters().ToArray();
        byte[] array = source.Serialize();
        using var stream = new MemoryStream();
        source.Serialize(stream);
        Assert.Equal(array, stream.ToArray());

        var target = CreateNetwork();
        var perturbed = target.GetParameters().ToArray();
        for (int i = 0; i < perturbed.Length; i++) perturbed[i] += 0.25;
        target.SetParameters(new Vector<double>(perturbed));

        using var forwardOnly = new ForwardOnlyStream(array);
        target.LoadState(forwardOnly);
        Assert.Equal(expected, target.GetParameters().ToArray());
    }

    [Fact]
    public void ModelLoader_StreamsAnUnencryptedFileIntoAStreamingModel()
    {
        ModelTypeRegistry.Register(typeof(StreamingStub).Name, typeof(StreamingStub));
        var payload = new byte[] { 9, 8, 7, 6, 5, 4 };
        var source = new StreamingStub { Payload = payload };
        string path = Path.Combine(Path.GetTempPath(), $"aimf_stream_{Guid.NewGuid():N}.bin");
        try
        {
            source.SaveModel(path);

            var loaded = Assert.IsType<StreamingStub>(ModelLoader.Load<double>(path));

            Assert.True(loaded.LoadedFromStream);
            Assert.Equal(payload, loaded.Payload);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void PayloadWindow_RejectsARangeWhoseEndOverflows()
    {
        using var source = new MemoryStream(new byte[100]);
        Assert.Throws<InvalidDataException>(() => new PayloadWindowStream(source, 1, long.MaxValue));
        Assert.Throws<InvalidDataException>(() => new PayloadWindowStream(source, 101, 0));
        Assert.Equal(99, new PayloadWindowStream(source, 1, 99).Length);
    }

    [Fact]
    public void SaveToFile_AFailedSaveLeavesThePreviousCheckpointIntact()
    {
        var stub = new StreamingStub { Payload = new byte[] { 1, 2, 3 } };
        string directory = Path.Combine(Path.GetTempPath(), $"aimf_atomic_{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, "model.aimf");
        try
        {
            stub.SaveModel(path);
            var before = File.ReadAllBytes(path);

            Assert.Throws<IOException>(() => StreamingModelPersistence.SaveToFile(
                path, stub, new[] { 3 }, new[] { 1 }, null, destination =>
                {
                    destination.Write(new byte[] { 9, 9 }, 0, 2);
                    throw new IOException("Simulated disk-space failure part-way through the payload.");
                }));

            Assert.Equal(before, File.ReadAllBytes(path));
            Assert.Equal(new[] { path }, Directory.GetFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void SaveToFile_PayloadWriterThatSeeksToZeroCannotReachTheHeader()
    {
        // A SaveState written against an empty stream fills its own length prefix by seeking back to zero.
        var body = new byte[] { 5, 6, 7, 8, 9 };
        var stub = new StreamingStub();
        string path = Path.Combine(Path.GetTempPath(), $"aimf_window_{Guid.NewGuid():N}.bin");
        try
        {
            StreamingModelPersistence.SaveToFile(path, stub, new[] { 1 }, new[] { 1 }, null, destination =>
            {
                var writer = new BinaryWriter(destination);
                writer.Write(0);
                writer.Write(body);
                long end = destination.Position;
                destination.Position = 0;
                writer.Write(body.Length);
                destination.Position = end;
                writer.Flush();
            });

            var payload = ModelFileHeader.ExtractPayload(File.ReadAllBytes(path));
            Assert.Equal(4 + body.Length, payload.Length);
            Assert.Equal(body.Length, BitConverter.ToInt32(payload, 0));
            Assert.Equal(body, payload.AsSpan(4).ToArray());
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void ModelLoader_UsesTheByteArrayReaderOfAByteOnlyInstanceFromARegisteredFactory()
    {
        string name = typeof(StreamingStub).Name;
        ModelTypeRegistry.Register(name, typeof(StreamingStub));
        ModelTypeRegistry.RegisterFactory(name, _ => new ByteOnlyStub());
        var payload = new byte[] { 4, 3, 2, 1 };
        string path = Path.Combine(Path.GetTempPath(), $"aimf_factory_{Guid.NewGuid():N}.bin");
        try
        {
            new StreamingStub { Payload = payload }.SaveModel(path);

            var loaded = Assert.IsType<ByteOnlyStub>(ModelLoader.Load<double>(path));

            Assert.Equal(payload, loaded.Payload);
        }
        finally
        {
            ModelTypeRegistry.RegisterFactory(name, null);
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void NeuralNetwork_FileSaveAndLoadStillRunByteArrayOverrides()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 3);
        var source = new PrefixedNetwork(architecture) { Tag = 42.5 };
        var target = new PrefixedNetwork(architecture);
        string path = Path.Combine(Path.GetTempPath(), $"aimf_prefixed_{Guid.NewGuid():N}.bin");
        try
        {
            source.SaveModel(path);
            Assert.Equal(source.Serialize(), ModelFileHeader.ExtractPayload(File.ReadAllBytes(path)));

            target.LoadModel(path);

            Assert.Equal(42.5, target.Tag);
            Assert.Equal(source.GetParameters().ToArray(), target.GetParameters().ToArray());
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void NeuralNetwork_FirstSaveOfALazyNetworkRecordsTheResolvedInputShape()
    {
        var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 3,
            layers: new System.Collections.Generic.List<ILayer<double>> { new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(3) }));
        string first = Path.Combine(Path.GetTempPath(), $"aimf_lazy1_{Guid.NewGuid():N}.bin");
        string second = Path.Combine(Path.GetTempPath(), $"aimf_lazy2_{Guid.NewGuid():N}.bin");
        try
        {
            network.SaveModel(first);
            network.SaveModel(second);

            var firstShape = ModelLoader.Inspect(first).InputShape;
            Assert.DoesNotContain(-1, firstShape);
            Assert.Equal(ModelLoader.Inspect(second).InputShape, firstShape);
        }
        finally
        {
            if (File.Exists(first)) File.Delete(first);
            if (File.Exists(second)) File.Delete(second);
        }
    }

    [Fact]
    public void ChunkedPayload_FloatModelsWriteFourBytesPerValue()
    {
        var chunks = new[] { new Tensor<float>(new[] { 1.5f, -2.25f, 3f }, new[] { 3 }), new Tensor<float>(new[] { 7f }, new[] { 1 }) };
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            AiDotNet.Models.Parameters.ChunkedParameterPayload<float>.Write(writer, chunks);
        }

        // marker, width, count, then (length + values) per chunk.
        Assert.Equal(3 * sizeof(int) + 2 * sizeof(int) + 4 * sizeof(float), stream.Length);

        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        Assert.Equal(AiDotNet.Models.Parameters.ChunkedParameterPayload<float>.Marker, reader.ReadInt32());
        var restored = AiDotNet.Models.Parameters.ChunkedParameterPayload<double>.ReadAfterMarker(reader).ToArray();
        Assert.Equal(new[] { 1.5, -2.25, 3.0 }, restored[0].ToArray());
        Assert.Equal(new[] { 7.0 }, restored[1].ToArray());
        Assert.Equal(stream.Length, stream.Position);
    }

    [Theory]
    [InlineData(int.MaxValue, 0)]
    [InlineData(1, int.MaxValue)]
    public void ChunkedPayload_RejectsForgedSizesBeforeAllocating(int chunkCount, int firstLength)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(sizeof(double));
            writer.Write(chunkCount);
            writer.Write(firstLength);
        }

        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        Assert.Throws<InvalidDataException>(
            () => AiDotNet.Models.Parameters.ChunkedParameterPayload<double>.ReadAfterMarker(reader));
    }

    private static void AssertFileRoundTrip<TModel>(TModel source, TModel target, Func<TModel, double[]> values)
        where TModel : IModelSerializer
    {
        var expected = values(source);
        Assert.NotEqual(expected, values(target));
        string path = Path.Combine(Path.GetTempPath(), $"aimf_stream_{Guid.NewGuid():N}.bin");
        try
        {
            source.SaveModel(path);
            Assert.Equal(ModelFileHeader.ExtractPayload(File.ReadAllBytes(path)), source.Serialize());

            target.LoadModel(path);
            Assert.Equal(expected, values(target));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    /// <summary>A write-only sink that counts what it is given and keeps none of it.</summary>
    private sealed class CountingStream : Stream
    {
        public long BytesWritten { get; private set; }
        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => BytesWritten += count;
#if NET
        public override void Write(ReadOnlySpan<byte> buffer) => BytesWritten += buffer.Length;
#endif
    }

    /// <summary>A readable stream that cannot seek, like a network stream.</summary>
    private sealed class ForwardOnlyStream : Stream
    {
        private readonly MemoryStream _inner;
        public ForwardOnlyStream(byte[] data) => _inner = new MemoryStream(data, writable: false);
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => _inner.Read(buffer, offset, count);
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    /// <summary>A serializer with only the byte-array surface, as a registered factory may return.</summary>
    public sealed class ByteOnlyStub : IModelSerializer
    {
        public byte[] Payload { get; private set; } = Array.Empty<byte>();
        public byte[] Serialize() => (byte[])Payload.Clone();
        public void Deserialize(byte[] data) => Payload = (byte[])data.Clone();
        public void SaveModel(string filePath) => throw new NotSupportedException();
        public void LoadModel(string filePath) => throw new NotSupportedException();
    }

    /// <summary>A network written against the byte-array surface: it prefixes its payload with a value of its own.</summary>
    public sealed class PrefixedNetwork : FeedForwardNeuralNetwork<double>
    {
        public PrefixedNetwork(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        public double Tag { get; set; }

        public override byte[] Serialize()
        {
            var body = base.Serialize();
            var result = new byte[sizeof(double) + body.Length];
            BitConverter.GetBytes(Tag).CopyTo(result, 0);
            body.CopyTo(result, sizeof(double));
            return result;
        }

        public override void Deserialize(byte[] data)
        {
            Tag = BitConverter.ToDouble(data, 0);
            base.Deserialize(data.AsSpan(sizeof(double)).ToArray());
        }
    }

    /// <summary>A streaming model that records which load path it was restored through.</summary>
    public sealed class StreamingStub : IStreamingModelSerializer
    {
        public byte[] Payload { get; set; } = Array.Empty<byte>();

        public bool LoadedFromStream { get; private set; }

        public byte[] Serialize() => (byte[])Payload.Clone();

        public void Deserialize(byte[] data) => Payload = (byte[])data.Clone();

        public void Serialize(Stream destination) => destination.Write(Payload, 0, Payload.Length);

        public void Deserialize(Stream source)
        {
            using var copy = new MemoryStream();
            source.CopyTo(copy);
            Payload = copy.ToArray();
            LoadedFromStream = true;
        }

        public void SaveModel(string filePath)
            => StreamingModelPersistence.SaveToFile(filePath, this, new[] { Payload.Length }, new[] { 1 }, null, Serialize);

        public void LoadModel(string filePath)
            => StreamingModelPersistence.LoadFromFile(filePath, allowHeaderless: false, Deserialize);
    }
}
