using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Agentic.Models;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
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
