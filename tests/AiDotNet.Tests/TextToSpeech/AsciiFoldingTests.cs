using System.Diagnostics;
using AiDotNet.TextToSpeech.FrontEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public sealed class AsciiFoldingTests
{
    private readonly AsciiFolding _folding = new();

    [Theory]
    [InlineData("", "")]
    [InlineData("Plain ASCII, 123!\n", "Plain ASCII, 123!\n")]
    [InlineData("Café déjà vu", "Cafe deja vu")]
    [InlineData("Cafe\u0301", "Cafe")]
    [InlineData("“Quoted” – text…", "\"Quoted\" - text...")]
    [InlineData("naïve Ægir", "naive AEgir")]
    [InlineData("Straße, łódź, Øre, þing", "Strasse, lodz, Ore, thing")]
    [InlineData("ＡＢＣ ﬁn", "ABC fin")]
    [InlineData("5 €", "5 EUR")]
    [InlineData("a\u00a0b\u200bc", "a bc")]
    [InlineData("٣٤", "34")]
    [InlineData("𝒳", "X")]
    public void Latin(string text, string expected) => Assert.Equal(expected, _folding.Convert(text));

    [Theory]
    [InlineData("Москва", "Moskva")]
    [InlineData("Хрущёв, борщ, съезд", "Khrushchev, borshch, sezd")]
    [InlineData("Київ", "Kiyiv")]
    [InlineData("Ελλάδα", "Ellada")]
    [InlineData("ουρανός", "ouranos")]
    [InlineData("東京", "dong jing")]
    [InlineData("在Paris的人", "zai Paris de ren")]
    [InlineData("人々", "ren ren")]
    [InlineData("서울", "seoul")]
    [InlineData("한글", "hangeul")]
    [InlineData("とうきょう", "tokyo")]
    [InlineData("नमस्ते", "namaste")]
    [InlineData("राम", "rama")]
    [InlineData("अंगोला, मुंबई", "angola, mumbai")]
    [InlineData("अफ़्रीका", "afrika")]
    [InlineData("കോട്ടയം", "kottayam")]
    [InlineData("ไทย", "thaiy")]
    [InlineData("コーヒーを飲む", "kohi o yin mu")]
    [InlineData("Հյուսիս", "Hyusis")]
    [InlineData("Ђорђе", "Dorde")]
    [InlineData("ਪੰਜਾਬੀ", "panjabi")]
    [InlineData("ᏣᎳᎩ", "tsalagi")]
    [InlineData("ქართული", "kartuli")]
    public void OtherScripts(string text, string expected) => Assert.Equal(expected, _folding.Convert(text));

    [Fact]
    public void OutputIsAlwaysAscii()
    {
        var text = new System.Text.StringBuilder();
        for (int code = 0x80; code < 0x30000; code++)
            if (code is < 0xd800 or > 0xdfff) text.Append(char.ConvertFromUtf32(code));
        text.Append('\ud800');   // an unpaired surrogate
        Assert.DoesNotContain(_folding.Convert(text.ToString()), c => c > 127);
    }

    [Fact]
    public void UncoveredCharactersAreReplacedAndReported()
    {
        using var output = new StringWriter();
        using var listener = new TextWriterTraceListener(output);
        Trace.Listeners.Add(listener);
        try
        {
            // A sign of Linear A, whose readings are unknown.
            var marking = new AsciiFolding("?");
            Assert.Equal("a?b?", marking.Convert("a\U00010600b\U00010600"));
            Assert.Equal("?", marking.Convert("\U00010600"));
            listener.Flush();
            Assert.Single(System.Text.RegularExpressions.Regex.Matches(output.ToString(), "U\\+10600").Cast<object>());
            Assert.Equal("ab", _folding.Convert("a\U00010600b"));
        }
        finally
        {
            Trace.Listeners.Remove(listener);
        }
    }
}
