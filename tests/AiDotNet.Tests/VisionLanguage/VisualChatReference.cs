using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Agentic.Models;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using AiDotNet.VisionLanguage;
using AiDotNet.VisionLanguage.Document;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// A Hugging Face reference of a model that chats about images (tools/reference-data): its images, and its weights written as
/// a published checkpoint, a directory with config.json and a double-precision model.safetensors.
/// </summary>
internal sealed class VisualChatReference : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidn_visual_chat_" + Guid.NewGuid().ToString("N"));

    public VisualChatReference(string name) => Fixture = JObject.Parse(File.ReadAllText(FixturePath(name)));

    public JObject Fixture { get; }

    // A null result delegates the measurement and its evidence to the normal training probe.
    // A verified refusal is useful contract coverage, but cannot establish option sensitivity.
    internal static bool CheckGeneratedOption(Type fixture, Type model, string option,
        Func<string, OptionSensitivityOutcome?> measure)
    {
        string key = PaperFidelityResultLog.ModelKey(model);
        OptionSensitivityOutcome? outcome;
        try
        {
            outcome = measure(option);
        }
        catch (Exception error)
        {
            PaperFidelityResultLog.Record(PaperFidelityCheck.OptionSensitivity, fixture, key, option,
                PaperFidelityResultLog.ErrorOutcome, $"{error.GetType().Name}: {error.Message}");
            throw;
        }
        if (!outcome.HasValue) return false;

        string? failure = outcome == OptionSensitivityOutcome.Sensitive ? null
            : $"This architecture rejects changes to {option}. No alternative configuration was measured.";
        PaperFidelityResultLog.Record(PaperFidelityCheck.OptionSensitivity, fixture, key, option,
            outcome.Value.ToString(), failure);
        return true;
    }

    // The general probe sees first-token scores. Exercise generation itself for the two limits,
    // without stopping on an early end token from a randomly initialized decoder.
    internal static OptionSensitivityOutcome? CheckChatOption<TOptions>(string option, TOptions settings,
        Func<TOptions, VisualChatModelBase<double>> create) where TOptions : GenerativeVLMOptions
    {
        if (option is nameof(settings.MaxSequenceLength) or nameof(settings.MaxGenerationLength))
        {
            int Generated()
            {
                using var model = create(settings);
                return model.AnswerAlternatives(Array.Empty<Tensor<double>>(), new string('x', 80), 1,
                    new TextGenerationOptions { StopTokenIds = Array.Empty<int>(), Sample = false }).Single().TokenCount;
            }

            settings.MaxGenerationLength = 2;
            Assert.Equal(2, Generated());
            if (option == nameof(settings.MaxGenerationLength))
            {
                settings.MaxGenerationLength = 1;
                Assert.Equal(1, Generated());
            }
            else
            {
                // Count the actual encoded prompt, including each model's chat template.
                // Leave room for exactly one answer token without changing MaxGenerationLength.
                var tokenizer = Assert.IsType<CharacterPieces>(settings switch
                {
                    GOTOCR2Options got => got.Tokenizer,
                    LLaVANeXTOptions llava => llava.Tokenizer,
                    Qwen2VLOptions qwen => qwen.Tokenizer,
                    _ => null
                });
                settings.MaxSequenceLength = tokenizer.Tokenize(Assert.Single(tokenizer.Texts)).Count + 1;
                Assert.Equal(1, Generated());
            }
            return OptionSensitivityOutcome.Sensitive;
        }

        // These shared base properties cannot select a different architecture. Require an
        // explicit, relevant error on the one changed field, with a valid control constructor.
        Action change;
        string reason;
        switch (option)
        {
            case nameof(settings.ArchitectureType):
                change = () => settings.ArchitectureType = GenerativeArchitectureType.UnifiedGeneration;
                reason = "architecture type";
                break;
            case nameof(InstructionTunedVLMOptions.InstructionArchitectureType) when settings is InstructionTunedVLMOptions tuned:
                change = () => tuned.InstructionArchitectureType = InstructionTunedArchitectureType.QFormerProjection;
                reason = "architecture type";
                break;
            case nameof(settings.NumHeads) when settings is InstructionTunedVLMOptions:
                change = () => settings.NumHeads++;
                reason = "VisionNumHeads";
                break;
            case nameof(settings.ImageSize) when settings is Qwen2VLOptions:
                change = () => settings.ImageSize++;
                reason = "MinPixels";
                break;
            case nameof(InstructionTunedVLMOptions.ProjectionDim) when settings is Qwen2VLOptions qwen:
                change = () => qwen.ProjectionDim++;
                reason = "ProjectionDim";
                break;
            case nameof(DocumentVLMOptions.IsOcrFree) when settings is GOTOCR2Options got:
                change = () => got.IsOcrFree = !got.IsOcrFree;
                reason = "without another OCR";
                break;
            case nameof(DocumentVLMOptions.MaxPages) when settings is GOTOCR2Options pages:
                change = () => pages.MaxPages++;
                reason = "ReadPages";
                break;
            default:
                return null;
        }
        create(settings).Dispose();
        change();
        Assert.Contains(reason, Assert.Throws<ArgumentException>(() => create(settings)).Message);
        return OptionSensitivityOutcome.NoValidPerturbation;
    }

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    /// <summary>A small model of the same class as release 0.236.1 saved it.</summary>
    public static byte[] SavedByRelease0236(string model) => File.ReadAllBytes(FixturePath(model + "_0.236.1.bin"));

    private static string FixturePath(string name)
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
    }

    public static T Get<T>(JObject parent, string name) where T : JToken =>
        parent[name] as T ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    public static double[] Values(JObject parent, string name) => Get<JArray>(parent, name).Select(v => (double)v).ToArray();

    public JObject Case(int image) => (JObject)Get<JArray>(Fixture, "images")[image];

    public Tensor<double> Image(int image) => new(
        Values(Case(image), "pixels").Select(v => v / 255).ToArray(), Values(Case(image), "shape").Select(v => (int)v).ToArray());

    public static void Same(double[] expected, Tensor<double> actual, string what, double tolerance = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) < tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {values[i]:R}");
    }

    public PretrainedSource Checkpoint(string set = "state", Func<string, string?>? rename = null, Action<JObject>? config = null)
    {
        string directory = Path.Combine(_root, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        var json = (JObject)Get<JObject>(Fixture, "config").DeepClone();
        config?.Invoke(json);
        File.WriteAllText(Path.Combine(directory, "config.json"), json.ToString());
        var header = new JObject();
        var tensors = new List<double[]>();
        long offset = 0;
        var values = Get<JObject>(Fixture, set);
        foreach (var property in values.Properties())
        {
            string? name = rename is null ? property.Name : rename(property.Name);
            if (name is null) continue;
            var data = Values(values, property.Name);
            header[name] = new JObject
            {
                ["dtype"] = "F64", ["shape"] = Get<JObject>(Fixture, "shapes")[property.Name],
                ["data_offsets"] = new JArray(offset, offset + 8L * data.Length),
            };
            offset += 8L * data.Length;
            tensors.Add(data);
        }
        var bytes = System.Text.Encoding.UTF8.GetBytes(header.ToString(Formatting.None));
        using var writer = new BinaryWriter(File.Create(Path.Combine(directory, "model.safetensors")));
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
        foreach (var tensor in tensors)
            foreach (double value in tensor) writer.Write(value);
        return PretrainedSource.Safetensors(directory);
    }

    // An image of the fixture as an uncompressed 24-bit bitmap: bottom-up rows of blue, green, red.
    public ImageContent Bitmap(int image)
    {
        var pixels = Values(Case(image), "pixels");
        int height = (int)Get<JArray>(Case(image), "shape")[1], width = (int)Get<JArray>(Case(image), "shape")[2];
        int stride = (3 * width + 3) / 4 * 4;
        var bytes = new byte[54 + stride * height];
        void Int(int at, int value) => BitConverter.GetBytes(value).CopyTo(bytes, at);
        bytes[0] = (byte)'B';
        bytes[1] = (byte)'M';
        Int(2, bytes.Length); Int(10, 54); Int(14, 40); Int(18, width); Int(22, height); Int(34, stride * height);
        bytes[26] = 1;
        bytes[28] = 24;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int c = 0; c < 3; c++)
                    bytes[54 + (height - 1 - y) * stride + 3 * x + 2 - c] = (byte)pixels[(c * height + y) * width + x];
        return ImageContent.FromBytes(bytes, ImageMediaType.Png);
    }

    /// <summary>The reference's tokenizer: a few whole pieces, and otherwise one token per character.</summary>
    internal sealed class CharacterPieces : TokenizerBase
    {
        private readonly string[] _whole;

        /// <param name="whole">The tokens before the printable characters; the first stands for unknown text.</param>
        /// <param name="end">The end token.</param>
        /// <param name="special">Further tokens that are left out of answers.</param>
        public CharacterPieces(string[] whole, string end, params string[] special) : base(
            new Vocabulary(whole.Concat(Enumerable.Range(32, 95).Select(c => ((char)c).ToString())).Select((t, id) => (t, id)).ToDictionary(p => p.t, p => p.id), whole[0]),
            new SpecialTokens { UnkToken = whole[0], BosToken = "", EosToken = end, PadToken = "", ClsToken = "", SepToken = "", MaskToken = "", AdditionalSpecialTokens = special.ToList() }) => _whole = whole;

        public List<string> Texts { get; } = new();

        public override List<string> Tokenize(string text)
        {
            Texts.Add(text);
            var tokens = new List<string>();
            for (int i = 0; i < text.Length; i += tokens[tokens.Count - 1].Length)
                tokens.Add(_whole.FirstOrDefault(w => string.CompareOrdinal(text, i, w, 0, w.Length) == 0) ?? text.Substring(i, 1));
            return tokens;
        }

        protected override string CleanupTokens(List<string> tokens) => string.Concat(tokens);
    }
}
