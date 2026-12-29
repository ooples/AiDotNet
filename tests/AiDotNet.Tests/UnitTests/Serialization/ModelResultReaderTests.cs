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

    private sealed class Payload
    {
        public byte[] ModelData { get; set; } = Array.Empty<byte>();
        public byte[] Metadata { get; set; } = Array.Empty<byte>();
        public string Name { get; set; } = string.Empty;
    }
}
