using System;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FrontEnd;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// FireRedTTS's text front end against the release's own code (tools/reference-data/fireredtts_text_reference.py):
/// lingua's English/Chinese detection and sentencex's segmentation; and the error of the text steps that are not available.
/// </summary>
public class FireRedTtsTextTests
{
    private static JObject Fixture()
    {
        const string fileName = "fireredtts_text_reference.json";
        string path = Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", fileName);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); !File.Exists(path) && dir is not null; dir = dir.Parent)
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", fileName);
        return JObject.Parse(File.ReadAllText(path));
    }

    private static string Show(string s) => string.Concat(s.Select(c => c < 128 ? c.ToString() : $"\\u{(int)c:X4}"));

    [Fact]
    public void LanguageDetection_MatchesTheReleaseOnItsCases()
    {
        foreach (var c in Fixture()["cases"]!)
            Assert.True((string?)c["detected"] == FireRedTtsLanguageDetector.Detect((string?)c["rettt"] ?? ""), $"detection of '{Show((string?)c["text"] ?? "")}'");
    }

    [Fact]
    public void TextEntryPoints_GiveAClearError()
    {
        using var model = FireRedTtsFixture.CreateUntrained<double>();
        foreach (var call in new Action[] { () => model.SplitText("Hello."), () => model.TokenizeText("Hello."),
            () => model.TextToTokens("Hello."), () => model.Synthesize("Hello.") })
            Assert.Contains("Predict", Assert.Throws<NotSupportedException>(call).Message);
        Assert.Throws<ArgumentException>(() => model.TokenizeText("Hello.", "xx"));
    }

    [Fact]
    public void CallerSuppliedLayers_DoNotFallBackToCharacterEncoding()
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Generative, inputSize: 1, outputSize: 1, layers: [new DenseLayer<double>(1)]);
        using var model = new FireRedTTS<double>(architecture, FireRedTtsFixture.Options());

        Assert.Contains("Predict", Assert.Throws<NotSupportedException>(() => model.TextToTokens("Hello.")).Message);
        Assert.Contains("Predict", Assert.Throws<NotSupportedException>(() => model.Synthesize("Hello.")).Message);
        string missing = new string[1].Single(); // null, as code without nullable checks can pass it
        Assert.Throws<ArgumentNullException>(() => model.TextToTokens(missing));
        Assert.Throws<ArgumentNullException>(() => model.Synthesize(missing));
    }

    [Fact]
    public void LanguageDetection_MatchesLingua()
    {
        foreach (var p in Fixture()["probes"]!)
        {
            string text = (string)p["text"]!;
            Assert.True((string?)p["detected"] == FireRedTtsLanguageDetector.Detect(text), $"lingua on '{Show(text)}'");
        }
    }

    [Fact]
    public void Segmenter_MatchesSentencex()
    {
        var f = Fixture();
        foreach (var s in f["segments"]!.Concat(f["zh_segments"]!))
        {
            string text = (string)s["text"]!;
            var want = s["sentences"]!.Select(v => (string)v!).ToArray();
            var got = SentencexSegmenter.Segment(text);
            Assert.True(want.SequenceEqual(got), $"segment of '{Show(text)}': [{string.Join(" | ", want.Select(Show))}] vs [{string.Join(" | ", got.Select(Show))}]");
        }
    }
}
