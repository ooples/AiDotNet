using System;
using System.Text;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

public class ModelResultPayloadTests
{
    [Fact]
    public void Unwrap_ReturnsWhatWasWrapped()
    {
        var result = new byte[] { 1, 2, 3 };
        Assert.True(ModelResultPayload.TryUnwrap(ModelResultPayload.Wrap(result), out var read));
        Assert.Equal(result, read);
    }

    [Theory]
    [InlineData("")]
    [InlineData("AIDN")]
    [InlineData("AIDNRSLX and more")]
    [InlineData("{\"Model\":1}")]
    public void ModelBytes_AreNotTakenForAResult(string text)
    {
        Assert.False(ModelResultPayload.TryUnwrap(Encoding.ASCII.GetBytes(text), out var read));
        Assert.Empty(read);
    }

    [Fact]
    public void NewerFormat_IsRefused()
    {
        var payload = ModelResultPayload.Wrap(new byte[] { 1 });
        payload[8]++;
        var error = Assert.Throws<InvalidOperationException>(() => ModelResultPayload.TryUnwrap(payload, out _));
        Assert.Contains("Update AiDotNet", error.Message);
    }
}
