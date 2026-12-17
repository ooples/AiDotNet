using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>
/// AIMF envelope version 2 (#425 Phase 1): the metadata section (name, version, SPDX license, authors, tags,
/// properties, producer, element type) and the SHA-256 payload digest.
/// </summary>
public class ModelFileMetadataTests
{
    // Every valid case is also accepted by the reference `license-expression` package
    // (get_spdx_licensing().validate(..., strict=True) reports no syntax error), and every invalid case is
    // rejected by it, except the LicenseRef/DocumentRef forms, which it reports only as "unknown key" because it
    // checks list membership rather than the SPDX 2.3 Annex D grammar.
    [Theory]
    [InlineData("MIT")]
    [InlineData("Apache-2.0")]
    [InlineData("MIT OR Apache-2.0")]
    [InlineData("(MIT AND BSD-3-Clause) OR Apache-2.0")]
    [InlineData("GPL-2.0-only WITH Classpath-exception-2.0")]
    [InlineData("GPL-2.0+")]
    [InlineData("LicenseRef-Proprietary")]
    [InlineData("DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2")]
    [InlineData("NONE")]
    [InlineData("NOASSERTION")]
    public void SpdxExpression_AcceptsValidExpressions(string expression)
    {
        Assert.Null(SpdxLicenseExpression.Validate(expression));
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("MIT AND")]
    [InlineData("(MIT")]
    [InlineData("MIT)")]
    [InlineData("MIT WITH")]
    [InlineData("MIT/Apache-2.0")]
    [InlineData("Apache 2.0")]
    [InlineData("MIT OR OR Apache-2.0")]
    [InlineData("LicenseRef-")]
    [InlineData("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")]
    [InlineData("NONE AND MIT")]
    [InlineData("MIT WITH NONE")]
    [InlineData("MIT WITH NOASSERTION")]
    [InlineData("MIT WITH AND")]
    public void SpdxExpression_RejectsMalformedExpressions(string expression)
    {
        Assert.NotNull(SpdxLicenseExpression.Validate(expression));
    }

    [Fact]
    public void WrapWithHeader_WritesVersion2_ProducerAndPayloadDigest()
    {
        var payload = new byte[] { 1, 2, 3, 4, 5 };
        byte[] wrapped = ModelFileHeader.WrapWithHeader(payload, new StubModelSerializer(), new[] { 3 }, new[] { 1 },
            SerializationFormat.Binary);

        var info = ModelFileHeader.ReadHeader(wrapped);

        Assert.Equal(2, info.EnvelopeVersion);
        Assert.Equal("AiDotNet", info.Metadata.ProducerName);
        Assert.False(string.IsNullOrEmpty(info.Metadata.ProducerVersion));
        Assert.Null(info.Metadata.License);
        using var sha = SHA256.Create();
        Assert.Equal(sha.ComputeHash(payload), info.PayloadSha256);
        Assert.Equal(payload, ModelFileHeader.ExtractPayload(wrapped, info));
        Assert.Equal(wrapped.Length, info.HeaderLength + info.PayloadLength);
    }

    [Fact]
    public void ExtractPayload_CorruptedPayload_FailsTheDigestCheck()
    {
        var payload = new byte[] { 10, 20, 30, 40 };
        byte[] wrapped = ModelFileHeader.WrapWithHeader(payload, new StubModelSerializer(), Array.Empty<int>(),
            Array.Empty<int>(), SerializationFormat.Binary);
        wrapped[wrapped.Length - 1] ^= 0x01;

        var ex = Assert.Throws<InvalidDataException>(() => ModelFileHeader.ExtractPayload(wrapped));
        Assert.Contains("SHA-256", ex.Message);
    }

    [Fact]
    public void ExtractPayload_TruncatedFile_ThrowsInvalidData()
    {
        byte[] wrapped = ModelFileHeader.WrapWithHeader(new byte[] { 1, 2, 3, 4 }, new StubModelSerializer(),
            Array.Empty<int>(), Array.Empty<int>(), SerializationFormat.Binary);
        var truncated = new byte[wrapped.Length - 2];
        Array.Copy(wrapped, truncated, truncated.Length);

        Assert.Throws<InvalidDataException>(() => ModelFileHeader.ExtractPayload(truncated));
    }

    [Fact]
    public void Version1File_StillReads_WithEmptyMetadataAndNoDigest()
    {
        var payload = new byte[] { 7, 8, 9 };
        using var ms = new MemoryStream();
        using (var writer = new BinaryWriter(ms, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(ModelFileHeader.AimfMagic);
            writer.Write(1); // envelope version 1
            writer.Write((int)SerializationFormat.Binary);
            writer.Write("StubModel");
            writer.Write("Stub.Model, Stub");
            writer.Write(1); writer.Write(4); // input shape [4]
            writer.Write(1); writer.Write(2); // output shape [2]
            writer.Write(0); // dynamic input dims
            writer.Write(0); // dynamic output dims
            writer.Write((int)PayloadEncryptionScheme.None);
            writer.Write((long)payload.Length);
            writer.Write(payload);
        }

        byte[] data = ms.ToArray();
        var info = ModelFileHeader.ReadHeader(data);

        Assert.Equal(1, info.EnvelopeVersion);
        Assert.Equal(new[] { 4 }, info.InputShape);
        Assert.Equal(new[] { 2 }, info.OutputShape);
        Assert.Null(info.PayloadSha256);
        Assert.Equal(string.Empty, info.Metadata.ProducerName);
        Assert.Empty(info.Metadata.Properties);
        Assert.Equal(payload, ModelFileHeader.ExtractPayload(data, info));
    }

    [Fact]
    public void ExportConfigMetadata_RoundTripsThroughAnEncryptedHeader()
    {
        var config = new ExportConfig
        {
            ModelName = "house-prices",
            ModelVersion = "2.1.0",
            ModelDescription = "Ridge regression on the housing dataset.",
            License = "MIT OR Apache-2.0",
            Authors = new List<string> { "Ada", "Grace" },
            Tags = new List<string> { "regression", "tabular" },
            Properties = new Dictionary<string, string> { ["dataset"] = "housing-v3", ["metric.rmse"] = "0.42" }
        };
        var metadata = ModelFileMetadata.FromExportConfig(config, typeof(double));

        byte[] wrapped = ModelFileHeader.WrapWithHeaderEncrypted(new byte[] { 9, 9, 9 }, new StubModelSerializer(),
            new[] { 3 }, new[] { 1 }, SerializationFormat.Binary, new byte[16], new byte[12], new byte[16],
            PayloadEncryptionScheme.AesGcm256, null, metadata);
        var read = ModelFileHeader.ReadHeader(wrapped).Metadata;

        Assert.Equal("house-prices", read.Name);
        Assert.Equal("2.1.0", read.Version);
        Assert.Equal("Ridge regression on the housing dataset.", read.Description);
        Assert.Equal("MIT OR Apache-2.0", read.License);
        Assert.Equal(new[] { "Ada", "Grace" }, read.Authors);
        Assert.Equal(new[] { "regression", "tabular" }, read.Tags);
        Assert.Equal("housing-v3", read.Properties["dataset"]);
        Assert.Equal("0.42", read.Properties["metric.rmse"]);
        Assert.Equal("float64", read.ElementType);
        Assert.Equal("AiDotNet", read.ProducerName);
    }

    [Fact]
    public void ExportConfigMetadata_IncludeMetadataFalse_KeepsOnlyProducerAndElementType()
    {
        var config = new ExportConfig { ModelName = "secret-name", License = "MIT", IncludeMetadata = false };

        var metadata = ModelFileMetadata.FromExportConfig(config, typeof(float));

        Assert.Null(metadata.Name);
        Assert.Null(metadata.License);
        Assert.Equal("float32", metadata.ElementType);
        Assert.Equal("AiDotNet", metadata.ProducerName);
    }

    [Fact]
    public void ExportConfigValidate_RejectsMalformedSettings()
    {
        Assert.Throws<ArgumentException>(() => new ExportConfig { License = "MIT or" }.Validate());
        Assert.Throws<ArgumentException>(() => new ExportConfig { Authors = new List<string> { " " } }.Validate());
        Assert.Throws<ArgumentException>(() => new ExportConfig { Tags = new List<string> { "" } }.Validate());
        Assert.Throws<ArgumentException>(() =>
            new ExportConfig { Properties = new Dictionary<string, string> { [""] = "x" } }.Validate());
        Assert.Throws<ArgumentException>(() => new ExportConfig { BatchSize = 0 }.Validate());
        new ExportConfig { License = "Apache-2.0", Authors = new List<string> { "Ada" } }.Validate();
    }

    [Fact]
    public void ReadHeader_RejectsMetadataWithAnInvalidLicense()
    {
        byte[] wrapped = ModelFileHeader.WrapWithHeader(new byte[] { 1 }, new StubModelSerializer(),
            Array.Empty<int>(), Array.Empty<int>(), SerializationFormat.Binary);
        // The producer-only JSON ends with ..."producer_version":"<v>"}; splice a malformed license in front of it.
        int producer = IndexOf(wrapped, System.Text.Encoding.UTF8.GetBytes("{\"producer_name\""));
        Assert.True(producer > 0);
        byte[] injected = System.Text.Encoding.UTF8.GetBytes("{\"license\":\"MIT AND\",");
        int lengthOffset = producer - sizeof(int);
        int oldLength = BitConverter.ToInt32(wrapped, lengthOffset);
        using var ms = new MemoryStream();
        ms.Write(wrapped, 0, lengthOffset);
        ms.Write(BitConverter.GetBytes(oldLength + injected.Length - 1), 0, sizeof(int));
        ms.Write(injected, 0, injected.Length);
        ms.Write(wrapped, producer + 1, wrapped.Length - producer - 1);

        var ex = Assert.Throws<InvalidOperationException>(() => ModelFileHeader.ReadHeader(ms.ToArray()));
        Assert.Contains("SPDX", ex.Message);
    }

    [Fact]
    public void ReadHeader_RejectsTrailingContentAfterTheMetadataObject()
    {
        byte[] wrapped = ModelFileHeader.WrapWithHeader(new byte[] { 1 }, new StubModelSerializer(),
            Array.Empty<int>(), Array.Empty<int>(), SerializationFormat.Binary);
        int producer = IndexOf(wrapped, System.Text.Encoding.UTF8.GetBytes("{\"producer_name\""));
        Assert.True(producer > 0);
        int lengthOffset = producer - sizeof(int);
        int oldLength = BitConverter.ToInt32(wrapped, lengthOffset);
        byte[] garbage = System.Text.Encoding.UTF8.GetBytes("garbage");
        using var ms = new MemoryStream();
        ms.Write(wrapped, 0, lengthOffset);
        ms.Write(BitConverter.GetBytes(oldLength + garbage.Length), 0, sizeof(int));
        ms.Write(wrapped, producer, oldLength);
        ms.Write(garbage, 0, garbage.Length);
        ms.Write(wrapped, producer + oldLength, wrapped.Length - producer - oldLength);

        var ex = Assert.Throws<InvalidOperationException>(() => ModelFileHeader.ReadHeader(ms.ToArray()));
        Assert.Contains("not valid JSON", ex.Message);
    }

    [Fact]
    public void ReadHeader_FileEndingInsideTheHeader_ThrowsInvalidData()
    {
        byte[] wrapped = ModelFileHeader.WrapWithHeader(new byte[] { 1 }, new StubModelSerializer(),
            Array.Empty<int>(), Array.Empty<int>(), SerializationFormat.Binary);
        int producer = IndexOf(wrapped, System.Text.Encoding.UTF8.GetBytes("{\"producer_name\""));
        Assert.True(producer > 0);

        // Cut inside the metadata JSON, inside the digest, and inside the fixed fields before them.
        foreach (int length in new[] { producer + 3, wrapped.Length - 1 - 8 - 10, 6 })
        {
            var truncated = new byte[length];
            Array.Copy(wrapped, truncated, length);
            Assert.Throws<InvalidDataException>(() => ModelFileHeader.ReadHeader(truncated));
        }
    }

    private static int IndexOf(byte[] haystack, byte[] needle)
    {
        for (int i = 0; i + needle.Length <= haystack.Length; i++)
        {
            int j = 0;
            while (j < needle.Length && haystack[i + j] == needle[j]) j++;
            if (j == needle.Length) return i;
        }

        return -1;
    }
}
