using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Conditioning;

/// <summary>
/// Prompts through cuts of Google's published SigLIP tokenizers against transformers
/// (tools/reference-data/siglip_tokenizer_reference.py).
/// </summary>
public class SigLIPTokenizationTests
{
    [Theory(Timeout = 120000)]
    [InlineData("siglip")]
    [InlineData("siglip2")]
    public async Task TokenIds_MatchTransformers(string name)
    {
        await Task.Yield();
        var fixture = JObject.Parse(File.ReadAllText(TextEncoderReference.FixturePath("siglip_tokenizer_reference.json")));
        var reference = TextEncoderReference.Required<JObject>(fixture, name);
        var prompts = TextEncoderReference.Required<JArray>(fixture, "prompts").Select(p => (string?)p ?? string.Empty).ToArray();
        var expected = TextEncoderReference.Required<JArray>(reference, "ids").Select(row => row.Select(id => (double)id).ToArray()).ToArray();

        string directory = Path.Combine(Path.GetTempPath(), "aidn_siglip_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        ITokenizer tokenizer;
        try
        {
            foreach (var file in new[] { "tokenizer.json", "tokenizer_config.json" })
                File.WriteAllText(Path.Combine(directory, file), TextEncoderReference.Required<JObject>(reference, file).ToString());
            tokenizer = AutoTokenizer.FromPretrained(directory);
        }
        finally
        {
            Directory.Delete(directory, true);
        }

        TextConditioningBase<double> model = name == "siglip"
            ? new SigLIPTextConditioner<double>(tokenizer, options: new SigLIPTextConditionerOptions { NumLayers = 1 })
            : new SigLIP2TextConditioner<double>(tokenizer, options: new SigLIP2TextConditionerOptions { NumLayers = 1 });

        Assert.Equal((int)TextEncoderReference.Required<JValue>(fixture, "length"), model.MaxSequenceLength);
        Assert.Equal(expected.SelectMany(row => row).ToArray(), model.TokenizeBatch(prompts).ToArray());
        for (int i = 0; i < prompts.Length; i++) Assert.Equal(expected[i], model.Tokenize(prompts[i]).ToArray());
    }
}
