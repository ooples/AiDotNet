using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tests.UnitTests.Diffusion.Published;

/// <summary>
/// The small Stable Diffusion of tools/reference-data/stable_diffusion_reference.py, written as a published model folder. The
/// weights are drawn from the tensors' names, as the script draws them.
/// </summary>
internal sealed class StableDiffusionReference : IDisposable
{
    private static readonly Lazy<JObject> Fixture = new(() =>
        JObject.Parse(File.ReadAllText(TextEncoderReference.FixturePath("stable_diffusion_reference.json"))));

    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidn_sd_" + Guid.NewGuid().ToString("N"));

    public static JObject Part(string name) => TextEncoderReference.Required<JObject>(Fixture.Value, name);
    public static double[] Values(string part, string name) => TextEncoderReference.Values(Part(part), name);
    public static double Value(string part, string name) => (double)TextEncoderReference.Required<JValue>(Part(part), name);

    /// <summary>SplitMix64 seeded with the name's FNV-1a hash, as numbers in [-1, 1), from element <paramref name="offset"/>.</summary>
    public static void Noise(string name, long offset, Span<double> values)
    {
        unchecked
        {
            ulong seed = 0xCBF29CE484222325;
            foreach (byte b in System.Text.Encoding.UTF8.GetBytes(name)) seed = (seed ^ b) * 0x100000001B3;
            for (int i = 0; i < values.Length; i++)
            {
                ulong z = seed + (ulong)(offset + i + 1) * 0x9E3779B97F4A7C15;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
                z ^= z >> 31;
                values[i] = (z >> 11) * (1.0 / (1L << 52)) - 1.0;
            }
        }
    }

    public static Tensor<double> Tensor(string name, params int[] shape)
    {
        var values = new double[shape.Aggregate(1, (count, size) => count * size)];
        Noise(name, 0, values);
        return new Tensor<double>(values, shape);
    }

    /// <summary>One of the script's directions, laid out like the state dict it is multiplied with.</summary>
    public static TorchTensorSource Direction(int index) =>
        TorchTensorSource.Generated((name, _, offset, values) => Noise($"direction{index}/{name}", offset, values));

    /// <summary>The weights of one of the script's networks, by the prefix it draws them under.</summary>
    public static TorchTensorSource Weights(string prefix) => TorchTensorSource.Generated((name, shape, offset, values) =>
        Weight($"{prefix}/{name}", shape).AsSpan((int)offset, values.Length).CopyTo(values));

    private static double[] Weight(string name, int[] shape)
    {
        var values = new double[shape.Aggregate(1, (count, size) => count * size)];
        Noise(name, 0, values);
        double fan = Math.Sqrt(shape.Skip(1).Aggregate(1, (count, size) => count * size));
        for (int i = 0; i < values.Length; i++)
            values[i] = name.EndsWith("bias", StringComparison.Ordinal) ? 0.05 * values[i]
                : shape.Length == 1 ? 1 + 0.1 * values[i]
                : values[i] / fan;
        return values;
    }

    /// <summary>Writes the model folder.</summary>
    /// <param name="config">Edits the configuration of a part, given its folder name.</param>
    /// <param name="rename">Renames a stored tensor, given its folder and name; null leaves it out.</param>
    /// <param name="without">Folders not to write.</param>
    public PretrainedSource Checkpoint(Action<string, JObject>? config = null, Func<string, string, string?>? rename = null, params string[] without)
    {
        string root = Path.Combine(_root, Guid.NewGuid().ToString("N"));
        string Folder(string name) => Directory.CreateDirectory(Path.Combine(root, name)).FullName;
        void WriteConfig(string part, string file, JObject json)
        {
            json = (JObject)json.DeepClone();
            config?.Invoke(part, json);
            File.WriteAllText(Path.Combine(Folder(part), file), json.ToString());
        }

        if (!without.Contains("scheduler")) WriteConfig("scheduler", "scheduler_config.json", Part("scheduler"));
        foreach (var (part, file) in new[]
        {
            ("unet", "diffusion_pytorch_model.safetensors"), ("vae", "diffusion_pytorch_model.safetensors"), ("text_encoder", "model.safetensors"),
        })
        {
            if (without.Contains(part)) continue;
            WriteConfig(part, "config.json", TextEncoderReference.Required<JObject>(Part(part), "config"));
            WriteWeights(Path.Combine(Folder(part), file), part, name => rename is null ? name : rename(part, name));
        }
        if (without.Contains("tokenizer")) return PretrainedSource.Safetensors(root);

        var tokenizer = Part("tokenizer");
        var vocabulary = new JObject();
        int id = 0;
        foreach (var token in TextEncoderReference.Required<JArray>(tokenizer, "tokens")) vocabulary[(string?)token ?? string.Empty] = id++;
        File.WriteAllText(Path.Combine(Folder("tokenizer"), "vocab.json"), vocabulary.ToString(Formatting.None));
        File.WriteAllText(Path.Combine(Folder("tokenizer"), "merges.txt"),
            "#version: 0.2\n" + string.Join("\n", TextEncoderReference.Required<JArray>(tokenizer, "merges").Select(m => (string?)m)) + "\n");
        WriteConfig("tokenizer", "tokenizer_config.json", TextEncoderReference.Required<JObject>(tokenizer, "config"));
        return PretrainedSource.Safetensors(root);
    }

    private static void WriteWeights(string path, string part, Func<string, string?> rename)
    {
        var header = new JObject();
        var tensors = new List<double[]>();
        long offset = 0;
        foreach (var property in TextEncoderReference.Required<JObject>(Part(part), "shapes").Properties())
        {
            if (rename(property.Name) is not { } stored) continue;
            var shape = property.Value.Select(size => (int)size).ToArray();
            var data = Weight($"{part}/{property.Name}", shape);
            header[stored] = new JObject
            {
                ["dtype"] = "F64", ["shape"] = property.Value.DeepClone(), ["data_offsets"] = new JArray(offset, offset + 8L * data.Length),
            };
            offset += 8L * data.Length;
            tensors.Add(data);
        }
        string text = header.ToString(Formatting.None);
        var bytes = System.Text.Encoding.UTF8.GetBytes(text.PadRight((text.Length + 7) / 8 * 8));
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
        foreach (var tensor in tensors)
            foreach (double value in tensor) writer.Write(value);
    }

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }
}
