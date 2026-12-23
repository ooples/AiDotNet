namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>The name of a unit of money: its gender and its form for each CLDR plural category.</summary>
/// <param name="gender">The gender its number agrees with: masculine, feminine or neuter.</param>
/// <param name="other">The form for the category "other", and for any category not in <paramref name="forms"/>.</param>
/// <param name="afterMillions">The form with its preposition after a round number of millions, where the language has one.</param>
/// <param name="forms">Category and form, in pairs.</param>
internal sealed class CurrencyUnit(string gender, string other, string? afterMillions = null, params (string Category, string Form)[] forms)
{
    internal string Gender { get; } = gender;
    internal string? AfterMillions { get; } = afterMillions;

    internal string Form(string category)
    {
        foreach (var (name, form) in forms)
            if (name == category) return form;
        return other;
    }
}

/// <summary>The units of a currency in one language.</summary>
/// <remarks>
/// CLDR has no names for minor units, so the built-in names (USD, EUR and GBP) follow each language's grammar: singular
/// after one and plural otherwise in the Germanic and Romance languages (French counts zero as singular); no plural after a
/// numeral in Hungarian, Turkish, Korean and Japanese, nor for units of measure in German and Dutch; nominative singular,
/// nominative plural and genitive plural after 1, 2 to 4 and 5 and above in Russian (genitive singular after 2 to 4),
/// Polish and Czech; and the Arabic singular, dual, genitive plural (3 to 10) and accusative singular (11 to 99).
/// </remarks>
internal sealed class CurrencyUnits(CurrencyUnit main, CurrencyUnit? minor, int digits = 2)
{
    internal CurrencyUnit Main { get; } = main;

    /// <summary>The minor unit, or null for a currency without one.</summary>
    internal CurrencyUnit? Minor { get; } = minor;

    /// <summary>The number of decimal digits the minor unit stands for.</summary>
    internal int Digits { get; } = digits;

    private const string M = "masculine", F = "feminine", N = "neuter";

    /// <summary>The built-in names.</summary>
    /// <exception cref="NotSupportedException">There are none for the language and currency.</exception>
    internal static CurrencyUnits Find(string language, string currency) => (language, currency) switch
    {
        ("en", "USD") => Pair(Plain(M, "dollar", "dollars"), Plain(M, "cent", "cents")),
        ("en", "EUR") => Pair(Plain(M, "euro", "euros"), Plain(M, "cent", "cents")),
        ("en", "GBP") => Pair(Plain(M, "pound", "pounds"), Plain(M, "penny", "pence")),
        ("fr", "USD") => Pair(Plain(M, "dollar", "dollars", "de dollars"), Plain(M, "cent", "cents")),
        ("fr", "EUR") => Pair(Plain(M, "euro", "euros", "d'euros"), Plain(M, "centime", "centimes")),
        ("fr", "GBP") => Pair(Plain(F, "livre", "livres", "de livres"), Plain(M, "penny", "pence")),
        ("es", "USD") => Pair(Plain(M, "dólar", "dólares", "de dólares"), Plain(M, "centavo", "centavos")),
        ("es", "EUR") => Pair(Plain(M, "euro", "euros", "de euros"), Plain(M, "céntimo", "céntimos")),
        ("es", "GBP") => Pair(Plain(F, "libra", "libras", "de libras"), Plain(M, "penique", "peniques")),
        ("pt", "USD") => Pair(Plain(M, "dólar", "dólares", "de dólares"), Plain(M, "centavo", "centavos")),
        ("pt", "EUR") => Pair(Plain(M, "euro", "euros", "de euros"), Plain(M, "cêntimo", "cêntimos")),
        ("pt", "GBP") => Pair(Plain(F, "libra", "libras", "de libras"), Plain(M, "penny", "pence")),
        ("it", "USD") => Pair(Plain(M, "dollaro", "dollari", "di dollari"), Plain(M, "centesimo", "centesimi")),
        ("it", "EUR") => Pair(Plain(M, "euro", "euro", "di euro"), Plain(M, "centesimo", "centesimi")),
        ("it", "GBP") => Pair(Plain(F, "sterlina", "sterline", "di sterline"), Plain(M, "penny", "pence")),
        ("de", "USD") => Pair(Same(M, "Dollar"), Same(M, "Cent")),
        ("de", "EUR") => Pair(Same(M, "Euro"), Same(M, "Cent")),
        ("de", "GBP") => Pair(Same(N, "Pfund"), Plain(M, "Penny", "Pence")),
        ("nl", "USD") => Pair(Same(M, "dollar"), Same(M, "cent")),
        ("nl", "EUR") => Pair(Same(M, "euro"), Same(M, "cent")),
        ("nl", "GBP") => Pair(Same(N, "pond"), Plain(M, "penny", "pence")),
        ("ru", "USD") => Pair(Slavic(M, "доллар", "доллара", "долларов"), Slavic(M, "цент", "цента", "центов")),
        ("ru", "EUR") => Pair(Same(M, "евро"), Slavic(M, "цент", "цента", "центов")),
        ("ru", "GBP") => Pair(Slavic(M, "фунт", "фунта", "фунтов"), Slavic(M, "пенс", "пенса", "пенсов")),
        ("pl", "USD") => Pair(Slavic(M, "dolar", "dolary", "dolarów"), Slavic(M, "cent", "centy", "centów")),
        ("pl", "EUR") => Pair(Same(N, "euro"), Slavic(M, "cent", "centy", "centów")),
        ("pl", "GBP") => Pair(Slavic(M, "funt", "funty", "funtów"), Slavic(M, "pens", "pensy", "pensów")),
        ("cs", "USD") => Pair(Slavic(M, "dolar", "dolary", "dolarů"), Slavic(M, "cent", "centy", "centů")),
        ("cs", "EUR") => Pair(Slavic(N, "euro", "eura", "eur"), Slavic(M, "cent", "centy", "centů")),
        ("cs", "GBP") => Pair(Slavic(F, "libra", "libry", "liber"), Slavic(N, "penny", "pence", "pencí")),
        ("hu", "USD") => Pair(Same(M, "dollár"), Same(M, "cent")),
        ("hu", "EUR") => Pair(Same(M, "euró"), Same(M, "cent")),
        ("hu", "GBP") => Pair(Same(M, "font"), Same(M, "penny")),
        ("tr", "USD") => Pair(Same(M, "dolar"), Same(M, "sent")),
        ("tr", "EUR") => Pair(Same(M, "avro"), Same(M, "sent")),
        ("tr", "GBP") => Pair(Same(M, "sterlin"), Same(M, "peni")),
        ("ko", "USD") => Pair(Same(M, "달러"), Same(M, "센트")),
        ("ko", "EUR") => Pair(Same(M, "유로"), Same(M, "센트")),
        ("ko", "GBP") => Pair(Same(M, "파운드"), Same(M, "펜스")),
        ("ja", "USD") => Pair(Same(M, "ドル"), Same(M, "セント")),
        ("ja", "EUR") => Pair(Same(M, "ユーロ"), Same(M, "セント")),
        ("ja", "GBP") => Pair(Same(M, "ポンド"), Same(M, "ペンス")),
        ("ar", "USD") => Pair(Arabic("دولار", "دولاران", "دولارات", "دولارًا"), Arabic("سنت", "سنتان", "سنتات", "سنتًا")),
        ("ar", "EUR") => Pair(Arabic("يورو", "يوروان", "يورو", "يورو"), Arabic("سنت", "سنتان", "سنتات", "سنتًا")),
        ("ar", "GBP") => Pair(Arabic("جنيه إسترليني", "جنيهان إسترلينيان", "جنيهات إسترلينية", "جنيهًا إسترلينيًا"), Arabic("بنس", "بنسان", "بنسات", "بنسًا")),
        _ => throw new NotSupportedException($"No unit names for the currency '{currency}' in the language '{language}'."),
    };

    private static CurrencyUnits Pair(CurrencyUnit main, CurrencyUnit minor) => new(main, minor);

    private static CurrencyUnit Same(string gender, string name) => new(gender, name);

    private static CurrencyUnit Plain(string gender, string one, string other, string? afterMillions = null) =>
        new(gender, other, afterMillions, ("one", one));

    private static CurrencyUnit Slavic(string gender, string one, string few, string many) =>
        new(gender, many, null, ("one", one), ("few", few));

    private static CurrencyUnit Arabic(string singular, string dual, string plural, string accusative) =>
        new(M, singular, null, ("two", dual), ("few", plural), ("many", accusative));
}
