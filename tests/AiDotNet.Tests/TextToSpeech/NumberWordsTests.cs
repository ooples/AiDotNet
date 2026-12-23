using System.Numerics;
using AiDotNet.TextToSpeech.FrontEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Number words checked by hand against each language's grammar.</summary>
public sealed class NumberWordsTests
{
    [Theory]
    // English: tens and units hyphenated.
    [InlineData("en", 0, "zero")]
    [InlineData("en", -5, "minus five")]
    [InlineData("en", 13, "thirteen")]
    [InlineData("en", 21, "twenty-one")]
    [InlineData("en", 101, "one hundred one")]
    [InlineData("en", 1234567, "one million two hundred thirty-four thousand five hundred sixty-seven")]
    // French: 70 and 90 on a base of twenty; vingt and cent take an s only when multiplied and last; mille never does.
    [InlineData("fr", 16, "seize")]
    [InlineData("fr", 80, "quatre-vingts")]
    [InlineData("fr", 81, "quatre-vingt-un")]
    [InlineData("fr", 99, "quatre-vingt-dix-neuf")]
    [InlineData("fr", 200, "deux cents")]
    [InlineData("fr", 201, "deux cent un")]
    [InlineData("fr", 80000, "quatre-vingt mille")]
    [InlineData("fr", 1000000, "un million")]
    [InlineData("fr_BE", 70, "septante")]
    // Spanish: cien alone, ciento before more; one word up to 29.
    [InlineData("es", 16, "dieciséis")]
    [InlineData("es", 22, "veintidós")]
    [InlineData("es", 31, "treinta y uno")]
    [InlineData("es", 100, "cien")]
    [InlineData("es", 101, "ciento uno")]
    [InlineData("es", 500, "quinientos")]
    [InlineData("es", 1999, "mil novecientos noventa y nueve")]
    // German: units before tens; eins only at the end.
    [InlineData("de", 1, "eins")]
    [InlineData("de", 17, "siebzehn")]
    [InlineData("de", 21, "einundzwanzig")]
    [InlineData("de", 30, "dreißig")]
    [InlineData("de", 2024, "zweitausendvierundzwanzig")]
    [InlineData("de", 1000000, "eine Million")]
    // Dutch: a diaeresis where two vowels meet.
    [InlineData("nl", 14, "veertien")]
    [InlineData("nl", 22, "tweeëntwintig")]
    [InlineData("nl", 80, "tachtig")]
    // Italian: tens drop their vowel before uno and otto; final tre takes an accent in compounds.
    [InlineData("it", 17, "diciassette")]
    [InlineData("it", 21, "ventuno")]
    [InlineData("it", 23, "ventitré")]
    [InlineData("it", 28, "ventotto")]
    [InlineData("it", 1000, "mille")]
    [InlineData("it", 2000, "duemila")]
    // Portuguese (Brazil): e between hundreds, tens and units.
    [InlineData("pt", 16, "dezesseis")]
    [InlineData("pt-PT", 16, "dezasseis")]
    [InlineData("pt", 101, "cento e um")]
    [InlineData("pt", 1999, "mil novecentos e noventa e nove")]
    // Russian, Polish, Czech: the noun of thousands and millions declines by number.
    [InlineData("ru", 11, "одиннадцать")]
    [InlineData("ru", 40, "сорок")]
    [InlineData("ru", 2000, "две тысячи")]
    [InlineData("ru", 5000, "пять тысяч")]
    [InlineData("ru", 21000, "двадцать одна тысяча")]
    [InlineData("pl", 15, "piętnaście")]
    [InlineData("pl", 2000, "dwa tysiące")]
    [InlineData("pl", 5000, "pięć tysięcy")]
    [InlineData("cs", 14, "čtrnáct")]
    [InlineData("cs", 200, "dvě stě")]
    [InlineData("cs", 5000, "pět tisíc")]
    // Hungarian, Turkish.
    [InlineData("hu", 0, "nulla")]
    [InlineData("hu", 11, "tizenegy")]
    [InlineData("hu", 22, "huszonkettő")]
    [InlineData("tr", 11, "on bir")]
    [InlineData("tr", 1000, "bin")]
    [InlineData("tr", 100, "yüz")]
    // Korean and Japanese: no "one" before hundred and thousand.
    [InlineData("ko", 11, "십일")]
    [InlineData("ko", 100, "백")]
    [InlineData("ko", 10000, "만")]
    [InlineData("ja", 0, "ゼロ")]
    [InlineData("ja", 1234, "千二百三十四")]
    [InlineData("ja", 10000, "一万")]
    // Arabic: polar 3 to 10, invariable 11 to 19, units before tens, dual and plural of thousand.
    [InlineData("ar", 3, "ثلاثة")]
    [InlineData("ar", 11, "أحد عشر")]
    [InlineData("ar", 12, "اثنا عشر")]
    [InlineData("ar", 21, "واحد وعشرون")]
    [InlineData("ar", 200, "مائتان")]
    [InlineData("ar", 2000, "ألفان")]
    [InlineData("ar", 3000, "ثلاثة آلاف")]
    [InlineData("ar", 11000, "أحد عشر ألفًا")]
    [InlineData("ar", 100000, "مائة ألف")]
    [InlineData("ar", 1999, "ألف وتسعمائة وتسعة وتسعون")]
    // Languages beyond the callers' needs.
    [InlineData("sv", 21, "tjugoett")]
    [InlineData("da", 50, "halvtreds")]
    [InlineData("uk", 40, "сорок")]
    [InlineData("vi", 21, "hai mươi mốt")]
    [InlineData("hi", 25, "पच्चीस")]
    [InlineData("zh", 105, "一百零五")]
    public void Cardinals(string language, int value, string expected) =>
        Assert.Equal(expected, new NumberWords(language).ToCardinal(new BigInteger(value)));

    [Theory]
    [InlineData("en", 3.14, "three point one four")]
    [InlineData("en", 0.5, "zero point five")]
    [InlineData("en", -1.05, "minus one point zero five")]
    [InlineData("fr", 3.14, "trois virgule un quatre")]
    [InlineData("es", 3.14, "tres coma uno cuatro")]
    [InlineData("de", 3.14, "drei Komma eins vier")]
    [InlineData("ru", 3.14, "три целых четырнадцать сотых")]
    [InlineData("ru", 21.5, "двадцать одна целая пять десятых")]
    [InlineData("ja", 3.14, "三点一四")]
    [InlineData("ar", 3.14, "ثلاثة فاصلة واحد أربعة")]
    [InlineData("en", 5.0, "five")]
    public void Decimals(string language, double value, string expected) =>
        Assert.Equal(expected, new NumberWords(language).ToCardinal(value));

    [Theory]
    [InlineData("en", 1, "first")]
    [InlineData("en", 12, "twelfth")]
    [InlineData("en", 21, "twenty-first")]
    [InlineData("en", 100, "one hundredth")]
    [InlineData("fr", 1, "premier")]
    [InlineData("fr", 2, "deuxième")]
    [InlineData("fr", 9, "neuvième")]
    [InlineData("es", 3, "tercero")]
    [InlineData("es", 21, "vigésimo primero")]
    [InlineData("de", 3, "dritte")]
    [InlineData("de", 7, "siebte")]
    [InlineData("de", 20, "zwanzigste")]
    [InlineData("nl", 1, "eerste")]
    [InlineData("nl", 8, "achtste")]
    [InlineData("it", 11, "undicesimo")]
    [InlineData("it", 23, "ventitreesimo")]
    [InlineData("pt", 100, "centésimo")]
    [InlineData("ru", 3, "третий")]
    [InlineData("ru", 21, "двадцать первый")]
    [InlineData("ru", 100, "сотый")]
    [InlineData("pl", 2, "drugi")]
    [InlineData("pl", 21, "dwudziesty pierwszy")]
    [InlineData("cs", 1, "první")]
    [InlineData("hu", 1, "első")]
    [InlineData("hu", 11, "tizenegyedik")]
    [InlineData("tr", 1, "birinci")]
    [InlineData("tr", 4, "dördüncü")]
    [InlineData("ko", 1, "첫 번째")]
    [InlineData("ko", 11, "열한 번째")]
    [InlineData("ar", 1, "الأول")]
    [InlineData("ar", 11, "الحادي عشر")]
    [InlineData("ar", 21, "الحادي والعشرون")]
    [InlineData("ar", 101, "الأول بعد المائة")]
    public void Ordinals(string language, int value, string expected) =>
        Assert.Equal(expected, new NumberWords(language).ToOrdinal(new BigInteger(value)));

    [Theory]
    [InlineData("en", 1999, "nineteen ninety-nine")]
    [InlineData("en", 1905, "nineteen oh-five")]
    [InlineData("en", 2000, "two thousand")]
    [InlineData("de", 1999, "neunzehnhundertneunundneunzig")]
    [InlineData("es", 1999, "mil novecientos noventa y nueve")]
    [InlineData("es", 2024, "dos mil veinticuatro")]
    [InlineData("fr", 2024, "deux mille vingt-quatre")]
    [InlineData("ja", 1999, "千九百九十九")]
    public void Years(string language, int value, string expected) =>
        Assert.Equal(expected, new NumberWords(language).ToYear(new BigInteger(value)));

    [Theory]
    [InlineData("en", 1.0, "USD", ",", "one dollar, zero cents")]
    [InlineData("en", 2.5, "USD", ",", "two dollars, fifty cents")]
    [InlineData("en", 0.01, "GBP", ",", "zero pounds, one penny")]
    [InlineData("en", -3.05, "USD", ",", "minus three dollars, five cents")]
    [InlineData("fr", 0.01, "EUR", " et", "zéro euro et un centime")]
    [InlineData("fr", 2.5, "EUR", " et", "deux euros et cinquante centimes")]
    [InlineData("fr", 1000000, "EUR", " et", "un million d'euros et zéro centime")]
    [InlineData("fr", 21, "GBP", "|", "vingt-et-une livres| zéro penny")]
    [InlineData("es", 21.01, "USD", " con", "veintiún dólares con un centavo")]
    [InlineData("es", 1, "GBP", " con", "una libra con cero peniques")]
    [InlineData("es", 1000000, "EUR", "|", "un millón de euros| cero céntimos")]
    [InlineData("de", 1, "EUR", " und", "ein Euro und null Cent")]
    [InlineData("de", 2.5, "GBP", " und", "zwei Pfund und fünfzig Pence")]
    [InlineData("pt", 2.01, "USD", " e", "dois dólares e um centavo")]
    [InlineData("it", 1.02, "USD", " e", "un dollaro e due centesimi")]
    [InlineData("ru", 1.02, "USD", ",", "один доллар, два цента")]
    [InlineData("ru", 25.11, "USD", ",", "двадцать пять долларов, одиннадцать центов")]
    [InlineData("pl", 1.22, "EUR", ",", "jedno euro, dwadzieścia dwa centy")]
    [InlineData("pl", 5.05, "USD", ",", "pięć dolarów, pięć centów")]
    [InlineData("cs", 2.05, "GBP", ",", "dvě libry, pět pencí")]
    [InlineData("hu", 2.22, "USD", ",", "két dollár, huszonkét cent")]
    [InlineData("tr", 2.5, "EUR", ",", "iki avro, elli sent")]
    [InlineData("ko", 2.5, "USD", ",", "이 달러, 오십 센트")]
    [InlineData("ar", 1.02, "USD", ",", "دولار واحد, سنتان")]
    [InlineData("ar", 3.11, "USD", ",", "ثلاثة دولارات, أحد عشر سنتًا")]
    [InlineData("ar", 200.0, "USD", ",", "مائتا دولار, صفر سنت")]
    public void Currencies(string language, double value, string currency, string separator, string expected) =>
        Assert.Equal(expected, new NumberWords(language).ToCurrency(value, currency, separator));

    [Fact]
    public void CallersCanNameOtherCurrencies()
    {
        var krona = new CurrencyUnits(
            new CurrencyUnit("feminine", "kronor", null, ("one", "krona")), new CurrencyUnit("neuter", "öre"));
        Assert.Equal("två kronor och femtio öre", new NumberWords("sv").ToCurrency(2.5, krona, " och"));
        var yen = new CurrencyUnits(new CurrencyUnit("masculine", "yen"), minor: null, digits: 0);
        Assert.Equal("three hundred yen", new NumberWords("en").ToCurrency(300, yen, ","));
        Assert.Throws<NotSupportedException>(() => new NumberWords("en").ToCurrency(1, "XYZ", ","));
        Assert.Throws<NotSupportedException>(() => new NumberWords("sv").ToCurrency(1, "USD", ","));
    }

    [Theory]
    [InlineData("10", "十")]
    [InlineData("1,234", "千二百三十四")]
    [InlineData("3.14", "三点一四")]
    [InlineData("０．０５", "ゼロ点ゼロ五")]
    [InlineData("-7", "マイナス七")]
    public void JapaneseNumbersAsWritten(string text, string expected) => Assert.Equal(expected, new NumberWords("ja").Convert(text));

    [Fact]
    public void TextThatIsNoNumberIsRefused() => Assert.Throws<FormatException>(() => new NumberWords("ja").Convert("十"));

    [Fact]
    public void NumbersWithoutANamedPowerAreReadByDigit()
    {
        var english = new NumberWords("en");
        var value = BigInteger.Parse("1000000000000000002");
        Assert.Equal("one zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero two", english.ToCardinal(value));
        Assert.Throws<OverflowException>(() => english.ToOrdinal(value));
        Assert.Throws<OverflowException>(() => english.ToCurrency(1e19, "USD", ","));
        Assert.Throws<OverflowException>(() => english.ToCardinal(double.PositiveInfinity));
    }

    [Fact]
    public void VerboseEnglishJoinsWithAnd() =>
        Assert.Equal("one thousand two hundred and thirty-four", new NumberWords("en", verbose: true).ToCardinal(new BigInteger(1234)));

    [Fact]
    public void OtherFormsAreReachable() =>
        Assert.Equal("двадцати одному", new NumberWords("ru").ToForm(new BigInteger(21), "cardinal-masculine-dative"));

    [Fact]
    public void EveryLanguageSpellsWithoutDigitsOrBreakMarks()
    {
        foreach (string language in NumberWords.Languages.Where(l => l != "root"))
        {
            var words = new NumberWords(language);
            foreach (int value in new[] { 0, 1, 11, 19, 21, 100, 101, 999, 1000, 1000000 })
            {
                string text = words.ToCardinal(new BigInteger(value));
                Assert.NotEqual("", text);
                Assert.DoesNotContain(text, c => char.IsDigit(c) || c is '\u00ad' or '\u200b');
            }
        }
    }

    [Fact]
    public void OneInstanceServesManyThreads()
    {
        var words = new NumberWords("ru");
        Assert.All(ParallelEnumerable.Range(0, 2000).Select(i => (i, Text: words.ToCardinal(new BigInteger(i % 50)))).ToList(),
            r => Assert.Equal(new NumberWords("ru").ToCardinal(new BigInteger(r.i % 50)), r.Text));
    }
}
