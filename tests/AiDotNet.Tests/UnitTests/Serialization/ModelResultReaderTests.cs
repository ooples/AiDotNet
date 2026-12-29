using System;
using TextEncoding = System.Text.Encoding;
using AiDotNet.Models.Results;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

public sealed class ModelResultReaderTests
{
    [Theory]
    [InlineData(31)]
    [InlineData(1048577)]
    public void EnvelopePreservesSeparatePayloadsAndUnicode(int length)
    {
        var bytes = new byte[length];
        new Random(47).NextBytes(bytes);
        var metadata = (byte[])bytes.Clone();
        metadata[0] ^= 1;
        var payload = new Payload { ModelData = bytes, Metadata = metadata, Name = "mødel \"✓\"" };
        var json = JsonConvert.SerializeObject(payload);
        var encoded = ModelResultWriter.Write(payload, new JsonSerializerSettings(), bytes, value => ReferenceEquals(value, metadata));
        Assert.True(TextEncoding.UTF8.GetBytes(json).AsSpan().SequenceEqual(encoded));
        using var reader = ModelResultReader.Open(encoded);
        var serializer = JsonSerializer.CreateDefault();
        serializer.CheckAdditionalContent = true;
        var restored = Assert.IsType<Payload>(serializer.Deserialize<Payload>(reader));
        Assert.Equal(bytes, restored.ModelData);
        Assert.Equal(metadata, restored.Metadata);
        Assert.Equal("mødel \"✓\"", restored.Name);
    }

    [Fact]
    public void RejectsAdditionalDocumentsAfterLargePayload()
    {
        var json = JsonConvert.SerializeObject(new Payload { ModelData = new byte[1050000] });
        using var reader = ModelResultReader.Open(TextEncoding.UTF8.GetBytes(json + "{}"));
        var serializer = JsonSerializer.CreateDefault();
        serializer.CheckAdditionalContent = true;
        Assert.ThrowsAny<JsonException>(() => serializer.Deserialize<Payload>(reader));
    }

    private sealed class SavedResult
    {
        public Payload ModelMetaData { get; set; } = new();
        public byte[] SerializedModelData { get; set; } = Array.Empty<byte>();
    }

    [Theory]
    [InlineData(1048576)]
    [InlineData(1048577)]
    [InlineData(1048578)]
    public void ReadsBothSnapshotFieldsIncludingEveryPaddingLength(int length)
    {
        var weights = new byte[length];
        var metadata = new byte[length + 1];
        new Random(13).NextBytes(weights);
        new Random(14).NextBytes(metadata);
        var value = new SavedResult
        {
            ModelMetaData = new Payload { ModelData = metadata, Name = "α \"data\"" },
            SerializedModelData = weights
        };
        var data = TextEncoding.UTF8.GetBytes(JsonConvert.SerializeObject(value, Formatting.Indented));
        using var reader = ModelResultReader.Open(data);
        var restored = Assert.IsType<SavedResult>(JsonSerializer.CreateDefault().Deserialize<SavedResult>(reader));
        Assert.True(weights.AsSpan().SequenceEqual(restored.SerializedModelData));
        Assert.True(metadata.AsSpan().SequenceEqual(restored.ModelMetaData.ModelData));
        Assert.Equal(value.ModelMetaData.Name, restored.ModelMetaData.Name);
        Assert.False(reader.Read());
    }

    [Theory]
    [InlineData(12)]
    [InlineData(1048576)]
    public void MetadataScanSkipsLeadingWeightsAndNestedNames(int length)
    {
        var weights = Convert.ToBase64String(new byte[length]);
        var metadata = new byte[length];
        new Random(17).NextBytes(metadata);
        var bytes = TextEncoding.UTF8.GetBytes(JsonConvert.SerializeObject(new
        {
            Other = new { ModelMetaData = "ignore" },
            SerializedModelData = weights,
            ModelMetaData = new Payload { ModelData = metadata }
        }));
        using var reader = ModelResultReader.Open(bytes);
        Assert.True(ModelResultReader.MoveToMetadata(reader));
        var restored = Assert.IsType<Payload>(JsonSerializer.CreateDefault().Deserialize<Payload>(reader));
        Assert.True(metadata.AsSpan().SequenceEqual(restored.ModelData));
        Assert.False(ModelResultReader.MoveToMetadata(reader));
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void SharesOnlyByteIdenticalSnapshotsWhenRequested(bool share, bool equal)
    {
        var weights = new byte[1048577];
        new Random(7).NextBytes(weights);
        var metadata = (byte[])weights.Clone();
        if (!equal) metadata[metadata.Length - 1] ^= 1;
        var bytes = TextEncoding.UTF8.GetBytes(JsonConvert.SerializeObject(new
        {
            SerializedModelData = weights, ModelMetaData = new Payload { ModelData = metadata }
        }));
        using var reader = ModelResultReader.Open(bytes, shareIdenticalSnapshots: share);
        var restored = Assert.IsType<SavedResult>(JsonSerializer.CreateDefault().Deserialize<SavedResult>(reader));
        Assert.True(weights.AsSpan().SequenceEqual(restored.SerializedModelData));
        Assert.True(metadata.AsSpan().SequenceEqual(restored.ModelMetaData.ModelData));
        Assert.Equal(share && equal, ReferenceEquals(restored.SerializedModelData, restored.ModelMetaData.ModelData));
    }

    [Fact]
    public void FactoryCanReadOnlyMetadataWhileTheSerializedModelRemainsUnread()
    {
        var model = new byte[1048576];
        var text = Convert.ToBase64String(model);
        string json = "{\"ModelMetaData\":{\"ModelData\":\"" + text + "\"},\"SerializedModelData\":\"" + text + "\"}";
        using var reader = ModelResultReader.Open(TextEncoding.UTF8.GetBytes(json));
        Assert.True(reader.Read());
        Assert.True(reader.Read());
        Assert.True(reader.Read());
        var metadata = Assert.IsType<Payload>(JsonSerializer.CreateDefault().Deserialize<Payload>(reader));
        Assert.True(model.AsSpan().SequenceEqual(metadata.ModelData));
        Assert.True(reader.Read());
        Assert.Equal("SerializedModelData", reader.Value);
        Assert.True(reader.Read());
        Assert.Equal(text, reader.Value);
    }

    [Fact]
    public void InvalidSnapshotDataCannotBecomeAnEmptyArray()
    {
        var invalid = new string('A', 1048575) + "!";
        var bytes = TextEncoding.UTF8.GetBytes("{\"SerializedModelData\":\"" + invalid + "\"}");
        using var reader = ModelResultReader.Open(bytes);
        Assert.ThrowsAny<JsonException>(() => JsonSerializer.CreateDefault().Deserialize<SavedResult>(reader));
    }

    [Fact]
    public void DuplicateSnapshotFieldsRetainJsonNetSemantics()
    {
        var original = Convert.ToBase64String(new byte[1048576]);
        var json = "{\"SerializedModelData\":\"" + original + "\",\"SerializedModelData\":\"AQID\"}";
        using var reader = ModelResultReader.Open(TextEncoding.UTF8.GetBytes(json));
        var result = Assert.IsType<SavedResult>(JsonSerializer.CreateDefault().Deserialize<SavedResult>(reader));
        Assert.Equal(new byte[] { 1, 2, 3 }, result.SerializedModelData);
    }


    private sealed class Payload
    {
        public byte[] ModelData { get; set; } = Array.Empty<byte>();
        public byte[] Metadata { get; set; } = Array.Empty<byte>();
        public string Name { get; set; } = string.Empty;
    }
}
