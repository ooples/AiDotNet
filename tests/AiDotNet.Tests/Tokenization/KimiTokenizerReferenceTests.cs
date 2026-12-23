using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using Xunit;

namespace AiDotNet.Tests.Tokenization;

/// <summary>
/// The tokenizer of Kimi-VL gives the ids and texts of Moonshot AI's published <c>TikTokenTokenizer</c>
/// (<c>tools/reference-data/kimi_tokenizer_reference.py</c>), from the published files and after a model has stored it.
/// </summary>
public sealed class KimiTokenizerReferenceTests : IDisposable
{
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "aidn_kimi_tokenizer_" + Guid.NewGuid().ToString("N"));
    private readonly JsonElement _reference;

    public KimiTokenizerReferenceTests()
    {
        const string name = "kimi_tokenizer_reference.json";
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        string path = Path.Combine(dir.FullName, "Tokenization", "ReferenceData", name);
        while (!File.Exists(path))
        {
            dir = dir?.Parent ?? throw new FileNotFoundException(name);
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "Tokenization", "ReferenceData", name);
        }
        using var json = JsonDocument.Parse(File.ReadAllText(path));
        _reference = json.RootElement.Clone();
        Directory.CreateDirectory(_folder);
        File.WriteAllText(Path.Combine(_folder, "tiktoken.model"), _reference.GetProperty("model").GetString());
        File.WriteAllText(Path.Combine(_folder, "tokenizer_config.json"), _reference.GetProperty("config").GetRawText());
    }

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static int[] Ids(JsonElement c, string name) => c.GetProperty(name).EnumerateArray().Select(e => e.GetInt32()).ToArray();

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task EveryCase_MatchesThePublishedTokenizer(bool stored)
    {
        await Task.Yield();
        ITokenizer tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(_folder);
        if (stored) tokenizer = TokenizerState.FromBytes(TokenizerState.From(tokenizer).ToBytes()).ToTokenizer();
        var cases = _reference.GetProperty("cases").EnumerateArray().ToList();
        Assert.True(cases.Count >= 50);
        foreach (var c in cases)
        {
            string text = c.GetProperty("text").GetString() ?? "";
            var expected = Ids(c, "ids");
            var actual = tokenizer.Encode(text).TokenIds;
            Assert.True(expected.SequenceEqual(actual), $"'{text}': expected {string.Join(",", expected)}, got {string.Join(",", actual)}");
            Assert.Equal(c.GetProperty("decoded").GetString(), tokenizer.Decode(expected.ToList(), skipSpecialTokens: false));
        }
        foreach (var run in _reference.GetProperty("runs").EnumerateArray())
        {
            string text = string.Concat(Enumerable.Repeat(run.GetProperty("piece").GetString(), run.GetProperty("count").GetInt32())) + run.GetProperty("tail").GetString();
            var actual = tokenizer.Encode(text).TokenIds;
            Assert.Equal(run.GetProperty("ids").GetInt32(), actual.Count);
            Assert.Equal(Ids(run, "last"), actual.Skip(actual.Count - 20));
        }
    }

    [Fact]
    public void AnotherTokenizerClass_IsRefused()
    {
        File.WriteAllText(Path.Combine(_folder, "tokenizer_config.json"), "{\"tokenizer_class\":\"SomeOtherTokenizer\"}");
        Assert.Contains("SomeOtherTokenizer", Assert.Throws<NotSupportedException>(() => HuggingFaceTokenizerLoader.LoadFromDirectory(_folder)).Message);
    }
}
