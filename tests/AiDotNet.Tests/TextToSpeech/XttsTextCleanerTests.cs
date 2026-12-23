using System.Globalization;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// Number words, plural forms, separators and the words for "&amp;" and "%" are expected as Unicode CLDR 49 has them;
/// ordinals and abbreviations as the spelling rules named at each group write them. "Ours" marks a choice without a public rule.
/// </summary>
public sealed class XttsTextCleanerTests
{
    private static readonly XttsTextCleaner Cleaner = new();

    private static void Check(string language, string text, string expected) => Assert.Equal(expected, Cleaner.Clean(text, language));

    [Theory]
    [InlineData("  Hello,\t WORLD!\n\nYes. ", "hello, world! yes.")]
    [InlineData("Mr. Smith & Mrs. Jones", "mister smith and missus jones")]
    [InlineData("St. Peter lives on Main St.", "saint peter lives on main street.")]
    [InlineData("Apples, pears, etc. They sold.", "apples, pears, et cetera. they sold.")]
    [InlineData("No. 5", "number five")]
    [InlineData("1,234,567 people", "one million two hundred thirty-four thousand five hundred sixty-seven people")]
    [InlineData("3.14", "three point one four")]
    [InlineData("-5 or 10-20", "minus five or ten-twenty")]
    [InlineData("25% off", "twenty-five percent off")]
    [InlineData("the 1st, 22nd and 3rd", "the first, twenty-second and third")]
    [InlineData("$5", "five dollars")]
    [InlineData("$1", "one dollar")]
    [InlineData("$5.50", "five dollars and fifty cents")]        // Ours: "and" between the units.
    [InlineData("$0.99", "ninety-nine cents")]                    // Ours: the minor unit alone.
    [InlineData("£2.5 million", "two point five million pounds")]
    [InlineData("€1,000.00", "one thousand euros")]
    [InlineData("In 1999 and 2005", "in nineteen ninety-nine and two thousand five")]
    [InlineData("at 12:05", "at twelve zero five")]               // Ours: times part by part.
    [InlineData("007", "zero zero seven")]                        // Ours: leading zeros digit by digit.
    [InlineData("25°C, 1 °F", "twenty-five degrees celsius, one degree fahrenheit")]
    [InlineData("mp3", "mp three")]
    [InlineData("“Don’t”…", "\"don't\"...")]
    [InlineData("in 2020 $5", "in two thousand twenty five dollars")]
    [InlineData("version 1.2.3", "version one two three")]
    public void English(string text, string expected) => Check("en", text, expected);

    // RAE, Ortografía: Sr., EE. UU., n.º, 1.º, 1.ª, 1.er, 3.er; y becomes e before the sound i.
    [Theory]
    [InlineData("El Sr. López y la Sra. Ruiz", "el señor lópez y la señora ruiz")]
    [InlineData("EE. UU.", "estados unidos.")]
    [InlineData("n.º 5", "número cinco")]
    [InlineData("1.º, 1.ª, 3.er piso", "primero, primera, tercer piso")]
    [InlineData("Padres & Hijos, café & té", "padres e hijos, café y té")]
    [InlineData("1.234,5", "mil doscientos treinta y cuatro coma cinco")]
    [InlineData("15 000", "quince mil")]
    [InlineData("25 %", "veinticinco por ciento")]
    [InlineData("5 €", "cinco euros")]
    [InlineData("2 millones €", "dos millones de euros")]
    [InlineData("2 °C", "dos grados celsius")]
    public void Spanish(string text, string expected) => Check("es", text, expected);

    // OQLF: 1er, 1re, 2e, 2d, 2de; M., Mme, Mlle, Dr.
    [Theory]
    [InlineData("M. Dupont et Mme Roy", "monsieur dupont et madame roy")]
    [InlineData("le 1er, la 1re, le 2e, la 2de", "le premier, la première, le deuxième, la seconde")]
    [InlineData("1 234,5", "mille deux cent trente-quatre virgule cinq")]
    [InlineData("12\u202f345", "douze mille trois cent quarante-cinq")]
    [InlineData("25 %", "vingt-cinq pour cent")]
    [InlineData("5 €", "cinq euros")]
    [InlineData("2 millions €", "deux millions d'euros")]
    [InlineData("Paul & Marie", "paul et marie")]
    public void French(string text, string expected) => Check("fr", text, expected);

    // Amtliches Regelwerk (2006 numbering): § 101 abbreviations, § 104 ordinals with a full stop; the weak ending after "am".
    [Theory]
    [InlineData("Dr. Müller, z. B. Nr. 5", "doktor müller, zum beispiel nummer fünf")]
    [InlineData("am 3. Oktober", "am dritten oktober")]
    [InlineData("der 2. Weltkrieg", "der zweite weltkrieg")]
    [InlineData("Ich habe 5. Dann gehe ich.", "ich habe fünf. dann gehe ich.")]
    [InlineData("1.234,56", "eintausendzweihundertvierunddreißig komma fünf sechs")]
    [InlineData("3.5", "drei komma fünf")]                        // Ours: a lone full stop as decimal sign.
    [InlineData("25 %", "fünfundzwanzig prozent")]
    [InlineData("1 €", "ein euro")]
    [InlineData("1 Million", "eine million")]
    [InlineData("Haus & Hof", "haus und hof")]
    [InlineData("1.234.567", "eine million zweihundertvierunddreißigtausendfünfhundertsiebenundsechzig")]
    public void German(string text, string expected) => Check("de", text, expected);

    [Theory]
    [InlineData("O Sr. Silva & a Dra. Costa", "o senhor silva e a doutora costa")]
    [InlineData("1.º e 2.ª", "primeiro e segunda")]
    [InlineData("1.234,5", "mil duzentos e trinta e quatro vírgula cinco")]
    [InlineData("25%", "vinte e cinco por cento")]
    [InlineData("R$ 5,00", "cinco reais")]
    [InlineData("R$ 1", "um real")]
    public void Portuguese(string text, string expected) => Check("pt", text, expected);

    [Theory]
    [InlineData("Il sig. Rossi, il dott. Bianchi, ecc.", "il signor rossi, il dottor bianchi, eccetera.")]
    [InlineData("1º e 2ª", "primo e seconda")]
    [InlineData("1.234", "mille duecento trentaquattro")]
    [InlineData("3,5%", "tre virgola cinque percento")]
    [InlineData("5 €", "cinque euro")]
    [InlineData("Dolce & Gabbana", "dolce e gabbana")]
    public void Italian(string text, string expected) => Check("it", text, expected);

    // PWN 87.4: a full stop after ordinals, none before a month name. CLDR plural classes for złoty and degrees.
    [Theory]
    [InlineData("np. dr Nowak, itd.", "na przykład doktor nowak, i tak dalej.")]
    [InlineData("1 maja", "pierwszego maja")]
    [InlineData("1 zł, 2 zł, 5 zł", "jeden złoty, dwa złote, pięć złotych")]
    [InlineData("22 °C, 25 °C", "dwadzieścia dwa stopnie celsjusza, dwadzieścia pięć stopni celsjusza")]
    [InlineData("3,5", "trzy przecinek pięć")]
    [InlineData("15 000", "piętnaście tysięcy")]
    [InlineData("25%", "dwadzieścia pięć procent")]
    [InlineData("Kot & pies", "kot i pies")]
    public void Polish(string text, string expected) => Check("pl", text, expected);

    // TDK: 15. or 15'inci; %25 with the sign first.
    [Theory]
    [InlineData("%25", "yüzde yirmi beş")]
    [InlineData("25%", "yüzde yirmi beş")]
    [InlineData("3'üncü ve 5. kat", "üçüncü ve beşinci kat")]
    [InlineData("IŞIK İyi", "ışık iyi")]
    [InlineData("Dr. Yılmaz & Ali", "doktor yılmaz ve ali")]
    [InlineData("₺5", "beş lira")]
    [InlineData("1.234", "bin iki yüz otuz dört")]
    [InlineData("25 °C", "yirmi beş santigrat derece")]
    public void Turkish(string text, string expected) => Check("tr", text, expected);

    // Наращение: 5-й, 5-я, 5-го; a day before a month in the genitive. CLDR plural classes.
    [Theory]
    [InlineData("5-й, 5-я, 5-го", "пятый, пятая, пятого")]
    [InlineData("9 мая", "девятого мая")]
    [InlineData("1 %, 2 %, 5 %, 2,5 %", "один процент, два процента, пять процентов, два целых пять десятых процента")]
    [InlineData("1 ₽, 3 ₽, 11 ₽", "один рубль, три рубля, одиннадцать рублей")]
    [InlineData("и т. д.", "и так далее.")]
    [InlineData("№ 5", "номер пять")]
    [InlineData("15 000", "пятнадцать тысяч")]
    [InlineData("Хлеб & соль", "хлеб и соль")]
    public void Russian(string text, string expected) => Check("ru", text, expected);

    // Taalunie: 1e, 2e or 1ste, 2de; bijv., m.a.w.
    [Theory]
    [InlineData("de 1e, de 2de, de 3e", "de eerste, de tweede, de derde")]
    [InlineData("bijv. dhr. Jansen", "bijvoorbeeld de heer jansen")]
    [InlineData("25%", "vijfentwintig procent")]
    [InlineData("€ 5,50", "vijf euro en vijftig cent")]
    [InlineData("3,5", "drie komma vijf")]
    [InlineData("Jip & Janneke", "jip en janneke")]
    public void Dutch(string text, string expected) => Check("nl", text, expected);

    // ÚJČ: ordinals and days with a full stop. CLDR plural classes; procento is neuter.
    [Theory]
    [InlineData("1. května", "prvního května")]
    [InlineData("např. č. 5, atd.", "například číslo pět, a tak dále.")]
    [InlineData("1 %, 2 %, 5 %", "jedno procento, dvě procenta, pět procent")]
    [InlineData("1 Kč, 2 Kč, 5 Kč", "jedna koruna, dvě koruny, pět korun")]
    [InlineData("15 000", "patnáct tisíc")]
    [InlineData("pes & kočka", "pes a kočka")]
    public void Czech(string text, string expected) => Check("cs", text, expected);

    [Theory]
    [InlineData("٢٥٪", "خمسة وعشرون بالمائة")]
    [InlineData("25%", "خمسة وعشرون بالمائة")]
    [InlineData("د. أحمد", "دكتور أحمد")]
    [InlineData("قلم & كتاب", "قلم و كتاب")]
    [InlineData("$3", "ثلاثة دولارات")]
    [InlineData("$2", "دولاران")]
    public void Arabic(string text, string expected) => Check("ar", text, expected);

    // AkH. 12: ordinals and dates with a full stop.
    [Theory]
    [InlineData("a 3. sor", "a harmadik sor")]
    [InlineData("pl. kenyér, stb.", "például kenyér, satöbbi.")]
    [InlineData("25%", "huszonöt százalék")]
    [InlineData("500 Ft", "ötszáz forint")]
    [InlineData("25 °C", "huszonöt celsius-fok")]
    [InlineData("kutya & macska", "kutya és macska")]
    public void Hungarian(string text, string expected) => Check("hu", text, expected);

    // Paper, Sec. 2: romanized before tokenization. Revised Romanization of Korean.
    [Theory]
    [InlineData("안녕하세요", "annyeonghaseyo")]
    [InlineData("25%", "isibo peosenteu")]
    [InlineData("3개", "segae")]
    [InlineData("5,000원", "ocheonwon")]
    public void Korean(string text, string expected) => Check("ko", text, expected);

    [Theory]
    [InlineData("२५%", "पच्चीस प्रतिशत")]
    [InlineData("12,34,567", "बारह लाख चौंतीस हज़ार पाँच सौ सड़सठ")]
    [InlineData("₹1, ₹5", "एक रुपया, पाँच रुपये")]
    [InlineData("डॉ. शर्मा & राम", "डॉक्टर शर्मा और राम")]
    public void Hindi(string text, string expected) => Check("hi", text, expected);

    // Paper, Sec. 2. Pinyin of Unihan's kMandarin with tone digits, 0 for the neutral tone (our notation).
    [Theory]
    [InlineData("你好", "ni3 hao3")]
    [InlineData("你好，世界。", "ni3 hao3, shi4 jie4.")]
    [InlineData("妈妈骂马吗", "ma1 ma1 ma4 ma3 ma0")]
    [InlineData("女", "nv3")]
    [InlineData("25%", "bai3 fen1 zhi1 er4 shi2 wu3")]
    [InlineData("2024年", "er4 ling2 er4 si4 nian2")]
    [InlineData("¥5", "wu3 yuan2")]
    [InlineData("2个", "liang3 ge4")]
    public void Chinese(string text, string expected) => Check("zh", text, expected);

    // Paper, Sec. 2. Hepburn, long vowels as in kana.
    [Theory]
    [InlineData("東京", "toukyou")]
    [InlineData("私は行く", "watashi wa iku")]
    [InlineData("¥500", "gohyaku en")]
    [InlineData("コーヒー", "koohii")]
    public void Japanese(string text, string expected) => Check("ja", text, expected);

    [Fact]
    public void EveryLanguageLeavesNoDigitsOrMarkup()
    {
        foreach (string language in Cleaner.Languages)
        {
            string words = Cleaner.Clean("A 1 2.5 3,5 1,234 1.234 05 12:30 1.2.2024 -7 50% $5 5€ 9° 12345678901234567890123 *a* & @", language);
            Assert.DoesNotContain(words, c => char.IsDigit(c) && language != "zh" || c is '%' or '$' or '€' or '°' or '*' or '&' or '@');
            Assert.Equal("", Cleaner.Clean(" \t\n", language));
        }
    }

    [Theory]
    [InlineData("ko")]
    [InlineData("zh")]
    [InlineData("ja")]
    public void RomanizedTextIsAscii(string language) => Assert.DoesNotContain(Cleaner.Clean("서울 北京 とうきょう。5%", language), c => c > 127);

    [Fact]
    public void LanguagesAreThePapersAndHindi() =>
        Assert.Equal(new[] { "ar", "cs", "de", "en", "es", "fr", "hi", "hu", "it", "ja", "ko", "nl", "pl", "pt", "ru", "tr", "zh" },
            Cleaner.Languages.OrderBy(l => l, StringComparer.Ordinal));

    [Theory]
    [InlineData("sv")]
    [InlineData("EN")]
    [InlineData("pt-br")]
    [InlineData("")]
    public void AnUnknownLanguageIsAnErrorThatNamesTheSupportedOnes(string language)
    {
        var error = Assert.Throws<ArgumentException>(() => Cleaner.Clean("text", language));
        Assert.Contains($"'{language}'", error.Message);
        Assert.Contains("en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh, hu, ko, ja, hi", error.Message);
    }

    [Theory]
    [InlineData(null, "en")]
    [InlineData("text", null)]
    public void NullIsAnError(string? text, string? language) =>
        // The compiler can't know that the test passes null on purpose, so the call goes through reflection.
        Assert.IsType<ArgumentNullException>(Assert.Throws<System.Reflection.TargetInvocationException>(() =>
            typeof(XttsTextCleaner).GetMethod("Clean", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
                ?.Invoke(Cleaner, new object?[] { text, language })).InnerException);

    [Fact]
    public void TheMachinesCultureChangesNothing()
    {
        var before = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("tr-TR");
            Check("en", "I AM 1.5", "i am one point five");
        }
        finally { CultureInfo.CurrentCulture = before; }
    }

    [Fact]
    public void OneInstanceServesManyThreads()
    {
        var cleaner = new XttsTextCleaner();
        var languages = cleaner.Languages.Where(l => l != "ja").ToArray();
        Parallel.For(0, 64, i => Assert.NotEqual("", cleaner.Clean("Nr. 5 & 25 %", languages[i % languages.Length])));
    }
}
