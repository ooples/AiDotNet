using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FrontEnd;
using AiDotNet.Tests.Helpers;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// Fish Speech's text front end against the releases' own code (tools/reference-data/fishspeech_text_reference.py):
/// clean_text and split_text of 1.5.1 (1.4's are not available), and 1.4's Chinese number normalizer (ChnNormedText).
/// </summary>
public class FishSpeechTextTests
{
    private static JObject Fixture()
    {
        const string fileName = "fishspeech_text_reference.json";
        string path = Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", fileName);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); !File.Exists(path) && dir is not null; dir = dir.Parent)
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", fileName);
        return JObject.Parse(File.ReadAllText(path));
    }

    [Fact]
    public void CleanAndSplit_MatchTheRelease()
    {
        var f = Fixture();
        var texts = f["texts"]!.Select(t => (string)t!).ToArray();
        var expected = f["v15"] ?? throw new InvalidOperationException("The fixture lacks Fish Speech 1.5 examples.");
        for (int i = 0; i < texts.Length; i++)
            Assert.True((string?)expected["clean"]?[i] == FishSpeechText.Clean(texts[i], FishSpeechVersion.V15), $"clean_text of text {i}");
        foreach (var length in f["lengths"]!.Select(n => (int)n))
            for (int i = 0; i < texts.Length; i++)
            {
                var want = expected["split"]![length.ToString()]![i]!.Select(s => (string)s!).ToArray();
                var got = FishSpeechText.Split(texts[i], length, FishSpeechVersion.V15).ToArray();
                Assert.True(want.SequenceEqual(got), $"split_text of text {i} at {length}: [{string.Join(" | ", want)}] vs [{string.Join(" | ", got)}]");
            }
    }

    [Fact]
    public void Version14WithCallerLayers_RejectsRawTextBeforeTokenization()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3,
            layers: new List<ILayer<double>> { new InputLayer<double>(3), new DenseLayer<double>(3) });
        using var model = new FishSpeech<double>(architecture);

        string missing = new string[1].Single(); // null, as code without nullable checks can pass it
        Assert.Throws<ArgumentNullException>(() => model.TextToTokens(missing));
        var error = Assert.Throws<NotSupportedException>(() => model.TextToTokens("Hello."));
        Assert.Contains("Predict", error.Message);
        Assert.Throws<NotSupportedException>(() => model.Tokenize("Hello."));
    }

    [Fact]
    public void Version14WithOnnxModel_RejectsRawTextBeforeRunningIt()
    {
        // A small graph that returns its token ids, so text that got through would give an output and no error.
        using var fixture = new OnnxVisionLanguageFixture();
        string path = fixture.WriteEncoder(OnnxVisionLanguageFixture.EncoderKind.Text, dynamicInputs: true,
            outputKind: OnnxVisionLanguageFixture.OutputKind.TokenSequence,
            textInputKind: OnnxVisionLanguageFixture.TextInputKind.TokensOnly);
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3);
        using var model = new FishSpeech<double>(architecture, path);

        Assert.True(model.IsOnnxMode);
        foreach (var call in new Action[] { () => model.Synthesize("Hello."), () => model.TextToTokens("Hello.") })
        {
            var error = Assert.Throws<NotSupportedException>(call);
            Assert.Contains("Fish Speech 1.4's text cleaning", error.Message);
            Assert.Contains("Predict", error.Message);
        }
    }

    [Fact]
    public void CleaningForVersion14_GivesAClearError()
    {
        var error = Assert.Throws<NotSupportedException>(() => FishSpeechText.Clean("Hello.", FishSpeechVersion.V14));
        Assert.Contains("Predict", error.Message);
        Assert.Throws<NotSupportedException>(() => FishSpeechText.Split("Hello.", 200, FishSpeechVersion.V14));
    }

    [Fact]
    public void ChineseNormalizer_MatchesTheRelease()
    {
        var f = Fixture();
        var texts = f["texts"]!.Select(t => (string)t!).ToArray();
        for (int i = 0; i < texts.Length; i++)
            Assert.Equal((string)f["v14"]!["normalized"]![i]!, ChineseNswNormalizer.Normalize(texts[i], fishSpeech: true));
    }
}
