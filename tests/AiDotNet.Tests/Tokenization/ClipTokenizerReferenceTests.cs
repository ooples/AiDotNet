using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using Xunit;

namespace AiDotNet.Tests.Tokenization;

/// <summary>
/// CLIP's tokenizer gives the ids and texts of Hugging Face's <c>CLIPTokenizer</c>, however it is loaded: from vocab.json
/// and merges.txt, from a directory with them, and from tokenizer.json. The ids are those of OpenAI CLIP's published
/// vocabulary, of which the reference keeps the tokens and merges its 62 texts use
/// (<c>tools/reference-data/clip_tokenizer_reference.py</c>).
/// </summary>
public class ClipTokenizerReferenceTests
{
    private static JsonElement Reference()
    {
        const string name = "clip_tokenizer_reference.json";
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        string path = Path.Combine(dir.FullName, "Tokenization", "ReferenceData", name);
        while (!File.Exists(path))
        {
            dir = dir?.Parent ?? throw new FileNotFoundException(name);
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "Tokenization", "ReferenceData", name);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static int[] Ids(JsonElement c, string name) => c.GetProperty(name).EnumerateArray().Select(e => e.GetInt32()).ToArray();

    /// <summary>A vocabulary whose words don't end in CLIP's marker is not CLIP's: its words are looked up as they are.</summary>
    [Fact(Timeout = 120000)]
    public async Task AVocabularyWithoutTheMarker_KeepsItsWords()
    {
        await Task.Yield();
        string folder = Path.Combine(Path.GetTempPath(), "clip-tokenizer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string vocab = Path.Combine(folder, "vocab.json"), merges = Path.Combine(folder, "merges.txt");
            File.WriteAllText(vocab, "{\"<|startoftext|>\":0,\"<|endoftext|>\":1,\"c\":2,\"a\":3,\"t\":4,\"ca\":5,\"cat\":6}");
            File.WriteAllLines(merges, new[] { "#version: 0.2", "c a", "ca t" });
            var ids = ClipTokenizerFactory.FromPretrained(vocab, merges).Encode("cat cat").TokenIds;
            Assert.Equal(new[] { 0, 6, 6 }, ids);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("factory")]
    [InlineData("directory")]
    [InlineData("tokenizer.json")]
    public async Task EveryCase_MatchesHuggingFace(string source)
    {
        await Task.Yield();
        var reference = Reference();
        string folder = Path.Combine(Path.GetTempPath(), "clip-tokenizer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string vocab = Path.Combine(folder, "vocab.json"), merges = Path.Combine(folder, "merges.txt");
            if (source == "tokenizer.json")
            {
                File.WriteAllText(Path.Combine(folder, "tokenizer.json"), reference.GetProperty("tokenizer_json").GetRawText());
            }
            else
            {
                File.WriteAllText(vocab, reference.GetProperty("vocab").GetRawText());
                File.WriteAllLines(merges, new[] { "#version: 0.2" }.Concat(reference.GetProperty("merges").EnumerateArray().Select(m => m.GetString() ?? "")));
            }
            File.WriteAllText(Path.Combine(folder, "tokenizer_config.json"),
                "{\"tokenizer_class\":\"CLIPTokenizer\",\"bos_token\":\"<|startoftext|>\",\"eos_token\":\"<|endoftext|>\","
                + "\"unk_token\":\"<|endoftext|>\",\"pad_token\":\"<|endoftext|>\"}");

            ITokenizer tokenizer = source == "factory"
                ? ClipTokenizerFactory.FromPretrained(vocab, merges)
                : HuggingFaceTokenizerLoader.LoadFromDirectory(folder);
            var options = ClipTokenizerFactory.GetDefaultEncodingOptions();
            var cases = reference.GetProperty("cases").EnumerateArray().ToList();
            Assert.True(cases.Count >= 50);
            Assert.Contains(cases, c => c.GetProperty("ids").GetArrayLength() > 77);
            foreach (var c in cases)
            {
                string text = c.GetProperty("text").GetString() ?? "";
                var expected = Ids(c, "ids");
                Assert.Equal(expected, tokenizer.Encode(text).TokenIds);
                var padded = tokenizer.Encode(text, options);
                Assert.Equal(Ids(c, "ids77"), padded.TokenIds);
                Assert.Equal(Ids(c, "mask77"), padded.AttentionMask);
                Assert.Equal(c.GetProperty("decoded").GetString(), tokenizer.Decode(expected.ToList()));
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
