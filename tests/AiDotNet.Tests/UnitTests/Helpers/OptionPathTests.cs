using System;
using System.IO;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

public class OptionPathTests
{
    [Fact]
    public void ExistingPaths_AreReturned()
    {
        string file = Path.GetTempFileName();
        try
        {
            string folder = Path.GetTempPath();
            Assert.Equal(file, OptionPath.RequireFile(file, "A.B"));
            Assert.Equal(file, OptionPath.RequireFileOrDirectory(file, "A.B"));
            Assert.Equal(folder, OptionPath.RequireDirectory(folder, "A.B"));
            Assert.Equal(folder, OptionPath.RequireFileOrDirectory(folder, "A.B"));
            Assert.Throws<FileNotFoundException>(() => OptionPath.RequireFile(folder, "A.B"));
            Assert.Throws<DirectoryNotFoundException>(() => OptionPath.RequireDirectory(file, "A.B"));
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void MissingPath_NamesTheOptionAndThePath()
    {
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "tokenizer.model");
        foreach (var error in new Exception[]
        {
            Assert.Throws<FileNotFoundException>(() => OptionPath.RequireFile(missing, "SomeOptions.TokenizerPath")),
            Assert.Throws<DirectoryNotFoundException>(() => OptionPath.RequireDirectory(missing, "SomeOptions.TokenizerPath")),
            Assert.Throws<FileNotFoundException>(() => OptionPath.RequireFileOrDirectory(missing, "SomeOptions.TokenizerPath")),
        })
        {
            Assert.Contains("SomeOptions.TokenizerPath", error.Message);
            Assert.Contains(missing, error.Message);
        }

        Assert.Contains("SomeOptions.TokenizerPath",
            Assert.Throws<InvalidOperationException>(() => OptionPath.RequireFile(" ", "SomeOptions.TokenizerPath")).Message);
    }

    [Fact]
    public void PromptTokenizer_WithAMissingFile_NamesTheOption_AndBytesNeedNoFile()
    {
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "tokenizer.model");
        var error = Assert.Throws<FileNotFoundException>(() => LlmPromptTokenizer.Create(missing, null, "LISAOptions.TokenizerPath", 1, 3));
        Assert.Contains("LISAOptions.TokenizerPath", error.Message);

        // Without a path the tokenizer falls back to bytes.
        Assert.Equal(new[] { 1, 3 + 'a' }, LlmPromptTokenizer.Create(null, null, "LISAOptions.TokenizerPath", 1, 3).Encode("a", withBos: true));
    }
}
