using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Models;
using Newtonsoft.Json;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Tokenization;

/// <summary>
/// Unit tests for HuggingFace tokenizer loader.
/// </summary>
public class HuggingFaceLoaderTests : IDisposable
{
    private readonly string _tempDir;

    public HuggingFaceLoaderTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "hf_tokenizer_tests_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
        {
            try
            {
                Directory.Delete(_tempDir, true);
            }
            catch
            {
                // Ignore cleanup errors
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromDirectory_WithValidBpeFiles_LoadsTokenizer()
    {
        // Arrange
        CreateBpeTokenizerFiles();

        // Act
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(_tempDir);

        // Assert
        Assert.NotNull(tokenizer);
        Assert.True(tokenizer.VocabularySize > 0);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromDirectory_WithVocabJson_LoadsVocabulary()
    {
        // Arrange
        CreateWordPieceTokenizerFiles();

        // Act
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(_tempDir);

        // Assert
        Assert.NotNull(tokenizer);
        Assert.True(tokenizer.Vocabulary.ContainsToken("hello"));
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromDirectory_MissingDirectory_ThrowsException()
    {
        // Arrange
        var nonExistentPath = Path.Combine(_tempDir, "nonexistent");

        // Act & Assert
        Assert.Throws<DirectoryNotFoundException>(() =>
            HuggingFaceTokenizerLoader.LoadFromDirectory(nonExistentPath));
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromDirectory_MissingConfigFile_ThrowsException()
    {
        // Arrange - empty directory with no tokenizer files

        // Act & Assert
        Assert.Throws<FileNotFoundException>(() =>
            HuggingFaceTokenizerLoader.LoadFromDirectory(_tempDir));
    }

    [Fact(Timeout = 60000)]
    public async Task SaveToDirectory_CreatesVocabFile()
    {
        // Arrange
        var corpus = new List<string> { "Hello world", "Test text" };
        var tokenizer = AiDotNet.Tokenization.Algorithms.BpeTokenizer.Train(corpus, 100);
        var outputDir = Path.Combine(_tempDir, "output");

        // Act
        HuggingFaceTokenizerLoader.SaveToDirectory(tokenizer, outputDir);

        // Assert
        Assert.True(File.Exists(Path.Combine(outputDir, "vocab.json")));
        Assert.True(File.Exists(Path.Combine(outputDir, "tokenizer_config.json")));
    }

    [Fact(Timeout = 60000)]
    public async Task SaveToDirectory_ConfigContainsSpecialTokens()
    {
        // Arrange - Use BERT special tokens to test BERT-style token saving
        var corpus = new List<string> { "Hello world" };
        var tokenizer = AiDotNet.Tokenization.Algorithms.BpeTokenizer.Train(
            corpus, 100, AiDotNet.Tokenization.Models.SpecialTokens.Bert());
        var outputDir = Path.Combine(_tempDir, "output2");

        // Act
        HuggingFaceTokenizerLoader.SaveToDirectory(tokenizer, outputDir);

        // Assert
        var configPath = Path.Combine(outputDir, "tokenizer_config.json");
        var configJson = File.ReadAllText(configPath);
        var config = JsonConvert.DeserializeObject<TokenizerConfig>(configJson);

        Assert.NotNull(config);
        Assert.Equal("[UNK]", config.UnkToken);
        Assert.Equal("[PAD]", config.PadToken);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadAndSave_Roundtrip_PreservesVocabulary()
    {
        // Arrange
        CreateBpeTokenizerFiles();
        var outputDir = Path.Combine(_tempDir, "roundtrip");

        // Act
        var loaded = HuggingFaceTokenizerLoader.LoadFromDirectory(_tempDir);
        HuggingFaceTokenizerLoader.SaveToDirectory(loaded, outputDir);
        var reloaded = HuggingFaceTokenizerLoader.LoadFromDirectory(outputDir);

        // Assert
        Assert.Equal(loaded.VocabularySize, reloaded.VocabularySize);
    }

    [Fact]
    public void TokenizerOverrideReadsAnExplicitFileIndependentlyOfTheWeights()
    {
        CreateTokenizerJsonFile("bpe");
        var file = Path.Combine(_tempDir, "explicit.json");
        File.Move(Path.Combine(_tempDir, "tokenizer.json"), file);
        var source = AiDotNet.ModelLoading.Pretrained.PretrainedSource.Safetensors(_tempDir).WithTokenizer(file);
        var loaded = AiDotNet.ModelLoading.Pretrained.PretrainedFiles.OpenTokenizer(source);
        var expected = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(file);
        Assert.Equal(expected.Tokenize("test"), loaded.Tokenize("test"));
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromTokenizerJson_WithBpeModel_LoadsCorrectly()
    {
        // Arrange
        CreateTokenizerJsonFile("bpe");

        // Act
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            Path.Combine(_tempDir, "tokenizer.json"));

        // Assert
        Assert.NotNull(tokenizer);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromTokenizerJson_WithWordPieceModel_LoadsCorrectly()
    {
        // Arrange
        CreateTokenizerJsonFile("wordpiece");

        // Act
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            Path.Combine(_tempDir, "tokenizer.json"));

        // Assert
        Assert.NotNull(tokenizer);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromTokenizerJson_WithUnigramModel_LoadsCorrectly()
    {
        // Arrange
        CreateTokenizerJsonFile("unigram");

        // Act
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            Path.Combine(_tempDir, "tokenizer.json"));

        // Assert
        Assert.NotNull(tokenizer);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromTokenizerJson_ExtractsSpecialTokens()
    {
        // Arrange
        CreateTokenizerJsonFile("bpe");

        // Act
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            Path.Combine(_tempDir, "tokenizer.json"));

        // Assert
        Assert.NotNull(tokenizer.SpecialTokens);
        Assert.NotEmpty(tokenizer.SpecialTokens.UnkToken);
    }

    private void CreateBpeTokenizerFiles()
    {
        // Create vocab.json
        var vocab = new Dictionary<string, int>
        {
            { "[UNK]", 0 },
            { "[PAD]", 1 },
            { "[CLS]", 2 },
            { "[SEP]", 3 },
            { "hello", 4 },
            { "world", 5 },
            { "he", 6 },
            { "llo", 7 }
        };
        File.WriteAllText(Path.Combine(_tempDir, "vocab.json"),
            JsonConvert.SerializeObject(vocab));

        // Create merges.txt
        File.WriteAllText(Path.Combine(_tempDir, "merges.txt"),
            "#version: 0.2\nh e\nl l\nhe llo\nwor ld");

        // Create tokenizer_config.json
        var config = new TokenizerConfig
        {
            TokenizerClass = "GPT2Tokenizer",
            UnkToken = "[UNK]",
            PadToken = "[PAD]",
            ClsToken = "[CLS]",
            SepToken = "[SEP]"
        };
        File.WriteAllText(Path.Combine(_tempDir, "tokenizer_config.json"),
            JsonConvert.SerializeObject(config));
    }

    private void CreateWordPieceTokenizerFiles()
    {
        // Create vocab.json
        var vocab = new Dictionary<string, int>
        {
            { "[UNK]", 0 },
            { "[PAD]", 1 },
            { "[CLS]", 2 },
            { "[SEP]", 3 },
            { "[MASK]", 4 },
            { "hello", 5 },
            { "world", 6 },
            { "##ing", 7 }
        };
        File.WriteAllText(Path.Combine(_tempDir, "vocab.json"),
            JsonConvert.SerializeObject(vocab));

        // Create tokenizer_config.json
        var config = new TokenizerConfig
        {
            TokenizerClass = "BertTokenizer",
            UnkToken = "[UNK]",
            PadToken = "[PAD]",
            ClsToken = "[CLS]",
            SepToken = "[SEP]",
            MaskToken = "[MASK]"
        };
        File.WriteAllText(Path.Combine(_tempDir, "tokenizer_config.json"),
            JsonConvert.SerializeObject(config));
    }

    private void CreateTokenizerJsonFile(string modelType)
    {
        object vocab;
        object model;

        if (modelType == "unigram")
        {
            vocab = new object[]
            {
                new object[] { "[UNK]", 0.0 },
                new object[] { "[PAD]", 0.0 },
                new object[] { "hello", -1.0 },
                new object[] { "world", -1.5 }
            };
            model = new { type = "Unigram", vocab };
        }
        else
        {
            vocab = new Dictionary<string, int>
            {
                { "[UNK]", 0 },
                { "[PAD]", 1 },
                { "hello", 2 },
                { "world", 3 }
            };
            model = new
            {
                type = modelType == "wordpiece" ? "WordPiece" : "BPE",
                vocab,
                merges = modelType == "bpe" ? new[] { "h e", "l l" } : null
            };
        }

        var tokenizerJson = new
        {
            model,
            added_tokens = new[]
            {
                new { id = 0, content = "[UNK]", special = true },
                new { id = 1, content = "[PAD]", special = true }
            }
        };

        File.WriteAllText(Path.Combine(_tempDir, "tokenizer.json"),
            JsonConvert.SerializeObject(tokenizerJson));
    }
    // The ids are those of Hugging Face's tokenizers library for the same file.
    [Theory(Timeout = 60000)]
    [InlineData("always", "a</s>a", new[] { 4, 6, 4 })]
    [InlineData("always", "a</s> b[ ", new[] { 4, 6, 1, 3, 5, 1 })]
    [InlineData("always", "ab <mask> a", new[] { 4, 3, 7, 4 })]
    [InlineData("always", "</s>[a", new[] { 6, 1, 5, 2 })]
    [InlineData("always", "a<gap>  a a", new[] { 4, 8, 4, 4 })]
    [InlineData("first", "a</s>a", new[] { 4, 6, 2 })]
    [InlineData("first", "a</s> b[ ", new[] { 4, 6, 1, 3, 5, 1 })]
    [InlineData("first", "ab <mask> a", new[] { 4, 3, 7, 4 })]
    [InlineData("first", "</s>[a", new[] { 6, 5, 2 })]
    [InlineData("first", "a<gap>  a a", new[] { 4, 8, 2, 4 })]
    public async Task LoadFromTokenizerJson_UnigramAddedTokens_SplitTheTextAsHuggingFaceDoes(string scheme, string text, int[] expected)
    {
        await Task.Yield();
        var json = new
        {
            model = new
            {
                type = "Unigram", unk_id = 0,
                vocab = new object[]
                {
                    new object[] { "<unk>", 0.0 }, new object[] { "\u2581", -2.0 }, new object[] { "a", -2.0 }, new object[] { "b", -2.0 },
                    new object[] { "\u2581a", -1.5 }, new object[] { "[", -2.0 }, new object[] { "</s>", 0.0 },
                },
            },
            added_tokens = new[]
            {
                new { id = 6, content = "</s>", special = true, lstrip = false, rstrip = false },
                new { id = 7, content = "<mask>", special = true, lstrip = true, rstrip = false },
                new { id = 8, content = "<gap>", special = true, lstrip = false, rstrip = true },
            },
            pre_tokenizer = new { type = "Metaspace", replacement = "\u2581", prepend_scheme = scheme, split = true },
        };
        var path = Path.Combine(_tempDir, "tokenizer.json");
        File.WriteAllText(path, JsonConvert.SerializeObject(json));
        Assert.Equal(expected, HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path).Encode(text).TokenIds);
    }

    [Fact(Timeout = 60000)]
    public async Task LoadFromTokenizerJson_UnigramMetaspaceWithoutPostProcessor_MatchesHuggingFace()
    {
        await Task.Yield();

        // Issue #2890 (3). A Unigram tokenizer.json with a Metaspace pre-tokenizer (prepend_scheme "always") and
        // no post-processor: HF adds no specials (BERT [CLS]/[SEP] defaults used to become <unk> at both ends)
        // and prepends U+2581 to the first word (which used to be missing).
        var vocab = new object[]
        {
            new object[] { "<unk>", 0.0 },        // 0
            new object[] { "\u2581Hello", -2.0 }, // 1
            new object[] { "\u2581world", -2.0 }, // 2
            new object[] { "!", -3.0 },           // 3
            new object[] { "\u2581", -3.0 },      // 4
            new object[] { "Hello", -1.0 },       // 5 (only reachable without the Metaspace prefix)
            new object[] { "\u2581c", -2.0 },     // 6
            new object[] { "c", -3.0 },           // 7
            new object[] { "a", -3.0 },           // 8
            new object[] { "f", -3.0 },           // 9
            new object[] { "\u00e9", -3.0 },      // 10
            new object[] { "</s>", 0.0 },         // 11
        };

        object Json(object? postProcessor) => new
        {
            model = new { type = "Unigram", unk_id = 0, vocab },
            added_tokens = new[]
            {
                new { id = 0, content = "<unk>", special = true },
                new { id = 11, content = "</s>", special = true },
            },
            pre_tokenizer = new { type = "Metaspace", replacement = "\u2581", prepend_scheme = "always", split = true },
            post_processor = postProcessor,
        };

        var path = Path.Combine(_tempDir, "tokenizer.json");
        File.WriteAllText(path, JsonConvert.SerializeObject(Json(null)));
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);

        var hello = tokenizer.Encode("Hello world!");
        Assert.Equal(new List<string> { "\u2581Hello", "\u2581world", "!" }, hello.Tokens);
        Assert.Equal(new List<int> { 1, 2, 3 }, hello.TokenIds);

        var cafe = tokenizer.Encode("caf\u00e9");
        Assert.Equal(new List<string> { "\u2581c", "a", "f", "\u00e9" }, cafe.Tokens);
        Assert.Equal(new List<int> { 6, 8, 9, 10 }, cafe.TokenIds);
        Assert.Equal("Hello world!", tokenizer.Decode(hello.TokenIds));

        // Specials come only from the post-processor: a T5-style template appends </s>.
        var template = new
        {
            type = "TemplateProcessing",
            single = new object[] { new { Sequence = new { id = "A", type_id = 0 } }, new { SpecialToken = new { id = "</s>", type_id = 0 } } },
        };
        File.WriteAllText(path, JsonConvert.SerializeObject(Json(template)));
        var withTemplate = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);
        Assert.Equal(new List<int> { 1, 2, 3, 11 }, withTemplate.Encode("Hello world!").TokenIds);
    }
}
