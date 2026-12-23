using AiDotNet.TextToSpeech.FrontEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public sealed class JapaneseReadingsTests
{
    private readonly JapaneseReadings _readings = new();

    [Theory]
    [InlineData("今日は良い天気ですね。", "キョウハヨイテンキデスネ。")]
    [InlineData("東京タワーへ行く", "トウキョウタワーヘイク")]
    [InlineData("コーヒーを飲む", "コーヒーヲノム")]
    [InlineData("私はAIです", "ワタシハAIデス")]
    [InlineData("学校で日本語を勉強する", "ガッコウデニホンゴヲベンキョウスル")]
    [InlineData("一人で学校へ行った", "ヒトリデガッコウヘイッタ")]
    [InlineData("京都大学", "キョウトダイガク")]
    [InlineData("吾輩は猫である", "ワガハイハネコデアル")]
    [InlineData("三百六十五日", "サンビャクロクジュウゴニチ")]
    [InlineData("", "")]
    public void Sentences(string text, string expected) => Assert.Equal(expected, _readings.ToKatakana(text));

    [Fact]
    public void SegmentsKeepTheTextAndGiveBothScripts()
    {
        const string text = " 今日は  AIと\nコーヒー を😀飲む。 ";
        var segments = _readings.Convert(text);
        Assert.Equal(text, string.Concat(segments.Select(s => s.Orig)));
        Assert.Contains(("今日", "キョウ", "きょう"), segments);
        Assert.Contains(("コーヒー", "コーヒー", "こーひー"), segments);
        Assert.Contains(("AI", "AI", "AI"), segments);
    }

    [Theory]
    [InlineData("し ち つ ふ じ ぢ ず づ を", "shi chi tsu fu ji ji zu zu o")]
    [InlineData("とうきょう おおさか きゅうしゅう", "tōkyō ōsaka kyūshū")]
    [InlineData("けいさつ にいがた", "keisatsu niigata")]
    [InlineData("がっこう まっちゃ いっしょ", "gakkō matcha issho")]
    [InlineData("しんぶん きんえん きにゅう きんゆう", "shinbun kin'en kinyū kin'yū")]
    [InlineData("コーヒー パーティー フォーク ヴァイオリン ウィスキー チェス", "kōhī pātī fōku vaiorin wisukī chesu")]
    [InlineData("いすゞ さゝき", "isuzu sasaki")]
    public void Hepburn(string kana, string expected) => Assert.Equal(expected, new HepburnRomanizer().Convert(kana));

    [Theory]
    [InlineData((int)LongVowels.Unmarked, "tokyo kohi")]
    [InlineData((int)LongVowels.AsWritten, "toukyou koohii")]
    public void LongVowelStyles(int style, string expected) =>
        Assert.Equal(expected, new HepburnRomanizer((LongVowels)style).Convert("トウキョウ コーヒー"));
}
