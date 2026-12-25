using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.Latest;
using AiDotNet.Tokenization.Algorithms;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// A tokenizer made for the tests in the form of Llama 3's <c>tokenizer.json</c>: the 256 bytes, the words the tests and the
/// models' prompts use, made-up words up to id 127,999, and special tokens at the ids the models rely on. Only the ids of
/// single bytes and of the special tokens are the releases'.
/// </summary>
internal static class SmallLlamaTokenizer
{
    private const int FirstSpecial = 128000;

    // The words of Llasa's chat prompt and of the tests.
    private static readonly string[] Words =
    {
        "\n\n", ":\n\n", "Cutting", " Knowledge", " Date", " December", "202", "\n", "Today", " Jul", "system", "user", "assistant", "Convert",
        " the", " text", " to", " speech", " there", "General", " Ken", "obi", " Kenobi", "tara", " Hello", "26",
    };

    private static readonly Lazy<string> Csm = new(() => Write("csm", Array.Empty<string>()));
    private static readonly Lazy<string> Orpheus = new(() => Write("orpheus",
        Enumerable.Range(0, OrpheusTokens.CustomTokens).Select(i => $"<custom_token_{i}>").Append("<|audio|>"), special: false));
    private static readonly Lazy<string> Llasa = new(() => Write("llasa", new[]
        {
            "<|TEXT_GENERATION_START|>", "<|TEXT_GENERATION_END|>", "<|TEXT_UNDERSTANDING_START|>", "<|TEXT_UNDERSTANDING_END|>",
            "<|SPEECH_GENERATION_START|>", "<|SPEECH_GENERATION_END|>", "<|SPEECH_UNDERSTANDING_START|>", "<|SPEECH_UNDERSTANDING_END|>",
        }.Concat(Enumerable.Range(0, LlasaTokens.CodebookSize).Select(i => $"<|s_{i}|>")), special: false));
    private static readonly Lazy<string> Oute = new(() => Write("oute", OuteTokens()));

    public static CSM<T> Load<T>(CSM<T> model) { model.LoadTokenizer(Csm.Value); return model; }
    public static OrpheusTTS<T> Load<T>(OrpheusTTS<T> model) { model.LoadTokenizer(Orpheus.Value); return model; }
    public static Llasa<T> Load<T>(Llasa<T> model) { model.LoadTokenizer(Llasa.Value); return model; }
    public static OuteTTS<T> Load<T>(OuteTTS<T> model) { model.LoadTokenizer(Oute.Value); return model; }

    public static string CsmPath => Csm.Value;
    public static string OrpheusPath => Orpheus.Value;
    public static ByteLevelBpeTokenizer LlasaTokenizer => ByteLevelBpeTokenizer.FromJson(File.ReadAllText(Llasa.Value));
    public static ByteLevelBpeTokenizer OrpheusTokenizer => ByteLevelBpeTokenizer.FromJson(File.ReadAllText(Orpheus.Value));

    /// <summary>A release's own file, <c>AIDOTNET_TOKENIZER_DIR/&lt;name&gt;</c>, or null where it is not supplied.</summary>
    public static string? ReleaseFile(string name) =>
        Environment.GetEnvironmentVariable("AIDOTNET_TOKENIZER_DIR") is { Length: > 0 } directory && File.Exists(Path.Combine(directory, name))
            ? Path.Combine(directory, name) : null;

    private static IEnumerable<string> OuteTokens()
    {
        var numbered = new[] { ("c1", 1024), ("c2", 1024), ("energy", 1000), ("spectral_centroid", 1000), ("pitch", 1000) }
            .SelectMany(t => Enumerable.Range(0, t.Item2 + 1).Select(i => $"<|{t.Item1}_{i}|>"));
        var markers = new[]
        {
            "im_start", "im_end", "text_start", "text_end", "voice_characteristic_start", "voice_characteristic_end", "emotion_start",
            "emotion_end", "audio_start", "audio_end", "code", "word_start", "word_end", "features", "global_features_start", "global_features_end",
        }.Select(name => $"<|{name}|>");
        return numbered.Concat(markers).Concat(Enumerable.Range(0, 1001).Select(i => "<|t_" + (i / 100.0).ToString("F2", CultureInfo.InvariantCulture) + "|>"));
    }

    // GPT-2's order of the bytes: the printable Latin-1 characters stand for themselves and come first, then the others.
    private static List<(byte Byte, char Symbol)> Bytes()
    {
        static bool Printable(int b) => b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255;
        int next = 256;
        return Enumerable.Range(0, 256).Where(Printable).Select(b => ((byte)b, (char)b))
            .Concat(Enumerable.Range(0, 256).Where(b => !Printable(b)).Select(b => ((byte)b, (char)next++))).ToList();
    }

    private static string Write(string name, IEnumerable<string> added, bool special = true)
    {
        var bytes = Bytes();
        var symbols = bytes.ToDictionary(p => p.Byte, p => p.Symbol);
        string Symbols(string text) => new(System.Text.Encoding.UTF8.GetBytes(text).Select(b => symbols[b]).ToArray());
        var vocabulary = new JObject();
        foreach (var (_, symbol) in bytes) vocabulary[symbol.ToString()] = vocabulary.Count;
        foreach (string word in Words)
        {
            string key = Symbols(word);
            if (vocabulary[key] is null) vocabulary[key] = vocabulary.Count;
        }
        // Every other id is a word of its own, so any id decodes and encodes back to itself.
        for (int i = 0; vocabulary.Count < FirstSpecial; i++)
        {
            var letters = new char[4];
            for (int k = 0, rest = i; k < 4; k++, rest /= 26) letters[k] = (char)('a' + rest % 26);
            // Keep a release-style speaker-tag merge and a deliberately lossy Half ID.
            string word = vocabulary.Count switch
            {
                933 => "]\n",
                2049 => "Hello",
                _ => " zq" + new string(letters),
            };
            vocabulary[Symbols(word)] = vocabulary.Count;
        }
        var reserved = Enumerable.Range(0, 256).Select(i => i switch
        {
            0 => "<|begin_of_text|>", 1 => "<|end_of_text|>", 6 => "<|start_header_id|>", 7 => "<|end_header_id|>", 9 => "<|eot_id|>",
            _ => $"<|reserved_{i}|>",
        });
        var json = new JObject
        {
            ["added_tokens"] = new JArray(reserved.Concat(added).Select((token, i) => new JObject
            {
                ["id"] = FirstSpecial + i, ["content"] = token, ["special"] = special || i < 256,
                ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false,
            })),
            ["normalizer"] = null,
            ["pre_tokenizer"] = new JObject
            {
                ["type"] = "Sequence",
                ["pretokenizers"] = new JArray(
                    new JObject
                    {
                        ["type"] = "Split", ["behavior"] = "Isolated", ["invert"] = false,
                        ["pattern"] = new JObject { ["Regex"] = @"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+" },
                    },
                    new JObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = true, ["use_regex"] = false }),
            },
            ["post_processor"] = null,
            ["decoder"] = new JObject { ["type"] = "ByteLevel" },
            ["model"] = new JObject { ["type"] = "BPE", ["ignore_merges"] = true, ["vocab"] = vocabulary, ["merges"] = new JArray() },
        };
        string path = Path.Combine(Path.GetTempPath(), $"aidotnet-small-{name}-{Guid.NewGuid():N}.json");
        File.WriteAllText(path, json.ToString(Formatting.None));
        AppDomain.CurrentDomain.ProcessExit += (_, _) => File.Delete(path);
        return path;
    }
}
