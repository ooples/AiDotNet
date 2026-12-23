using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.TextToSpeech.FrontEnd;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>What <see cref="XttsTextCleaner"/> knows about one language: separators, abbreviations, symbols and units.</summary>
/// <remarks>
/// <para>From Unicode CLDR 49: decimal and group separators, the word for "&amp;" (the "and" of a list of two; Korean and
/// Japanese use their own), the names of percent and degrees with their plural forms, the month names, the words for
/// millions and up, and the home currencies.</para>
/// <para>Ours: the abbreviations marked so in the lists, where an abbreviation counts as one (before a number, a name), how the
/// other symbols are read aloud (CLDR names the character, "plus sign"; speech wants "plus"), the names of minor units, and
/// leaving out marks that are only markup (* _ ~ | \ ^ `).</para>
/// </remarks>
internal sealed class XttsTextRules
{
    /// <summary>Where an abbreviation has the given meaning.</summary>
    private enum Place { Anywhere, BeforeNumber, AfterNumber, BeforeName, EndsSentence }

    private const string M = "masculine", F = "feminine", N = "neuter";
    private const string SymbolOrder = "&@+=#§×÷±%‰°€$£";

    private readonly Dictionary<char, string> _symbols = new();
    private readonly List<(Regex Pattern, Dictionary<string, string> Words, Place Place)> _abbreviations = new();

    internal XttsTextRules(string language)
    {
        Language = language;
        bool comma = language is "es" or "fr" or "de" or "pt" or "it" or "pl" or "tr" or "ru" or "nl" or "cs" or "hu";
        Decimal = comma ? ',' : '.';
        // A thin space groups in every language (ISO 80000-1); an ordinary one where it is the usual sign.
        Groups = (comma ? "." : ",") + "\u202f" + (language is "es" or "fr" or "pt" or "pl" or "ru" or "cs" or "hu" ? " " : "");

        string[] words = Symbols(language).Split('|');
        for (int i = 0; i < SymbolOrder.Length; i++) _symbols[SymbolOrder[i]] = words[i];

        Percent = language switch
        {
            "de" => Unit(N, "Prozent"),
            "pl" => Unit(M, "procent"),
            "ru" => Unit(M, "процента", ("one", "процент"), ("few", "процента"), ("many", "процентов")),
            "cs" => Unit(N, "procent", ("one", "procento"), ("few", "procenta"), ("many", "procenta")),
            _ => null,
        };
        (PercentBefore, PercentAfter) = language switch
        {
            "en" => ("", "percent"),
            "es" => ("", "por ciento"),
            "fr" => ("", "pour cent"),
            "pt" => ("", "por cento"),
            "it" => ("", "percento"),
            "tr" => ("yüzde", ""),
            "nl" => ("", "procent"),
            "ar" => ("", "بالمائة"),
            "hu" => ("", "százalék"),
            "ko" => ("", "퍼센트"),
            "hi" => ("", "प्रतिशत"),
            "zh" => ("百分之", ""),
            "ja" => ("", "パーセント"),
            _ => ("", ""),
        };
        Degree = language switch
        {
            "en" => Unit(M, "degrees", ("one", "degree")),
            "es" => Unit(M, "grados", ("one", "grado")),
            "fr" => Unit(M, "degrés", ("one", "degré")),
            "de" => Unit(N, "Grad"),
            "pt" => Unit(M, "graus", ("one", "grau")),
            "it" => Unit(M, "gradi", ("one", "grado")),
            "pl" => Unit(M, "stopnia", ("one", "stopień"), ("few", "stopnie"), ("many", "stopni")),
            "tr" => Unit(M, "derece"),
            "ru" => Unit(M, "градуса", ("one", "градус"), ("few", "градуса"), ("many", "градусов")),
            "nl" => Unit(M, "graden", ("one", "graad")),
            "cs" => Unit(M, "stupňů", ("one", "stupeň"), ("few", "stupně"), ("many", "stupně")),
            "ar" => Unit(F, "درجة", ("two", "درجتان"), ("few", "درجات")),
            "hu" => Unit(M, "fok"),
            "ko" => Unit(M, "도"),
            "hi" => Unit(M, "डिग्री"),
            _ => Unit(M, "度"),
        };
        // Before and after the number with its degree word.
        (Celsius, Fahrenheit) = language switch
        {
            "pl" => (("", "Celsjusza"), ("", "Fahrenheita")),
            "tr" => (("", "santigrat"), ("", "fahrenhayt")),
            "ru" => (("", "Цельсия"), ("", "Фаренгейта")),
            "cs" => (("", "Celsia"), ("", "Fahrenheita")),
            "ar" => (("", "مئوية"), ("", "فهرنهايت")),
            "ko" => (("섭씨", ""), ("화씨", "")),
            "hi" => (("", "सेल्सियस"), ("", "फ़ेरनहाइट")),
            "zh" => (("摄氏", ""), ("华氏", "")),
            "ja" => (("摂氏", ""), ("華氏", "")),
            _ => (("", "Celsius"), ("", "Fahrenheit")),
        };
        Months = language switch
        {
            "de" => "Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember",
            "pl" => "stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|września|października|listopada|grudnia",
            "ru" => "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря",
            "cs" => "ledna|února|března|dubna|května|června|července|srpna|září|října|listopadu|prosince",
            "hu" => "január|február|március|április|május|június|július|augusztus|szeptember|október|november|december",
            _ => "",
        };
        Scales = language switch
        {
            "en" => new[] { ("thousand|million|billion|trillion", M) },
            "es" => new[] { ("mil millones|millones|millón|billones|billón", M) },
            "fr" => new[] { ("millions?|milliards?|billions?", M) },
            "de" => new[] { ("Million(?:en)?|Milliarden?|Billion(?:en)?", F) },
            "pt" => new[] { ("milhões|milhão|bilhões|bilhão|trilhões|trilhão", M) },
            "it" => new[] { ("milioni|milione|miliardi|miliardo", M) },
            "pl" => new[] { ("milion(?:a|y|ów)?|miliard(?:a|y|ów)?|bilion(?:a|y|ów)?", M) },
            "tr" => new[] { ("milyon|milyar|trilyon", M) },
            "ru" => new[] { ("миллион(?:а|ов)?|миллиард(?:а|ов)?|триллион(?:а|ов)?", M) },
            "nl" => new[] { ("miljoen|miljard|biljoen", M) },
            "cs" => new[] { ("milion(?:u|y|ů)?|bilion(?:u|y|ů)?", M), ("miliarda|miliardy|miliard", F) },
            "ar" => new[] { ("مليون|ملايين|مليار|ترليون", M) },
            "hu" => new[] { ("millió|milliárd|billió", M) },
            "ko" => new[] { ("만|억|조", M) },
            "hi" => new[] { ("लाख|करोड़|अरब|खरब", M) },
            "zh" => new[] { ("万亿|万|亿", M) },
            _ => new[] { ("万|億|兆", M) },
        };
        // The dollar, euro and pound have names in the converter, except in Chinese and Hindi.
        AddCurrency(language, "USD", "US$", "$", "USD");
        AddCurrency(language, "EUR", "€", "EUR");
        AddCurrency(language, "GBP", "£", "GBP");
        AddHomeCurrency(language);
        CurrencyJoint = language switch
        {
            "en" => " and", "es" => " con", "fr" => " et", "de" => " und", "pt" => " e", "it" => " e", "nl" => " en", "ar" => " و", _ => "",
        };
        AddAbbreviations(language);
    }

    internal string Language { get; }
    internal char Decimal { get; }

    /// <summary>The characters that may stand between groups of three digits.</summary>
    internal string Groups { get; }

    /// <summary>The percent word for languages in which it agrees with its number, or null.</summary>
    internal CurrencyUnit? Percent { get; }
    internal string PercentBefore { get; }
    internal string PercentAfter { get; }
    internal CurrencyUnit Degree { get; }
    internal (string Before, string After) Celsius { get; }
    internal (string Before, string After) Fahrenheit { get; }

    /// <summary>The month names after a day, as alternatives; empty where a day before a month is a plain number.</summary>
    internal string Months { get; }

    /// <summary>The words for large round numbers, as alternatives, with their gender.</summary>
    internal (string Words, string Gender)[] Scales { get; }

    /// <summary>The currencies by sign or code.</summary>
    internal Dictionary<string, CurrencyUnits> Currencies { get; } = new(StringComparer.Ordinal);

    /// <summary>What stands between the main and the minor unit.</summary>
    internal string CurrencyJoint { get; }

    /// <summary>Whether words are written without spaces between them.</summary>
    internal bool Unspaced => Language is "zh" or "ja";

    /// <summary>One spelling for the variants of digits, spaces, quotation marks, dashes and minus signs; invisible marks removed.</summary>
    internal static string Unify(string text)
    {
        var output = new StringBuilder(text.Length);
        text = text.Normalize(NormalizationForm.FormC);
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (char.IsDigit(c)) { output.Append((char)('0' + (int)char.GetNumericValue(c))); continue; }
            bool inNumber = i > 0 && i + 1 < text.Length && char.IsDigit(text[i - 1]) && char.IsDigit(text[i + 1]);
            switch (c)
            {
                // Byte order mark, zero-width space, directional marks, soft hyphen, word joiner.
                case '\ufeff' or '\u200b' or '\u200e' or '\u200f' or '\u061c' or '\u00ad' or '\u2060':
                case >= '\u202a' and <= '\u202e' or >= '\u2066' and <= '\u2069':
                    break;
                case '\u00a0' or '\u2007' or '\u2009' or '\u202f': output.Append('\u202f'); break;
                case '\u201c' or '\u201d' or '\u201e' or '\u201f' or '«' or '»': output.Append('"'); break;
                case '\u2018' or '\u2019' or '\u201a' or '\u201b' or '\u02bc': output.Append('\''); break;
                case '\u2010' or '\u2011' or '\u2012' or '\u2212' or '－': output.Append('-'); break;
                case '…': output.Append("..."); break;
                case '٫': output.Append('.'); break;
                case '٬': output.Append(','); break;
                case '٪' or '％': output.Append('%'); break;
                case '＄': output.Append('$'); break;
                case '＆': output.Append('&'); break;
                case '￥': output.Append('¥'); break;
                case '．' when inNumber: output.Append('.'); break;
                case '，' when inNumber: output.Append(','); break;
                case '：' when inNumber: output.Append(':'); break;
                case '℃': output.Append("°C"); break;
                case '℉': output.Append("°F"); break;
                default: output.Append(c); break;
            }
        }
        return output.ToString();
    }

    internal string ExpandAbbreviations(string text)
    {
        foreach (var (pattern, words, place) in _abbreviations)
        {
            string source = text;
            text = pattern.Replace(source, match =>
            {
                string expansion = words[Key(match.Groups["k"].Value, place)];
                // One full stop ends both the abbreviation and the sentence, so the sentence keeps it.
                if (!match.Value.TrimEnd().EndsWith(".", StringComparison.Ordinal)) return expansion;
                int next = match.Index + match.Length;
                while (next < source.Length && source[next] is (' ' or '\u202f' or '"' or '\'' or ')')) next++;
                bool ends = next >= source.Length || source[next] is '\n' or '\r' || place == Place.EndsSentence && char.IsUpper(source[next]);
                return ends ? expansion + "." : expansion;
            });
        }
        return text;
    }

    internal string ReplaceSymbols(string text)
    {
        if (Language == "es") text = SpanishAnd.Replace(text, " e ");
        var output = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            if (_symbols.TryGetValue(c, out string? word))
            {
                if (Unspaced) output.Append(word);
                else output.Append(' ').Append(word).Append(' ');
            }
            else output.Append(c is '*' or '_' or '~' or '|' or '\\' or '^' or '`' ? ' ' : c);
        }
        return SpaceBeforeMark.Replace(output.ToString(), "$1");
    }

    // RAE: y becomes e before the sound i, but not before a diphthong (hielo).
    private static readonly Regex SpanishAnd = new(@"\s*&\s*(?=h?[ií](?![aeouáéóú]))", RegexOptions.CultureInvariant | RegexOptions.IgnoreCase);

    // Only after a word that replaced a sign: French writes a space before ? and ! itself, and " ." is never wanted.
    private static readonly Regex SpaceBeforeMark = new(@" +([.,)\]](?:\s|$))", RegexOptions.CultureInvariant);

    private static string Symbols(string language) => language switch
    {
        "en" => "and|at|plus|equals|hash|section|times|divided by|plus or minus|percent|per mille|degrees|euro|dollar|pound",
        "es" => "y|arroba|más|igual a|almohadilla|sección|por|entre|más menos|por ciento|por mil|grados|euro|dólar|libra",
        "fr" => "et|arobase|plus|égal|dièse|paragraphe|fois|divisé par|plus ou moins|pour cent|pour mille|degrés|euro|dollar|livre",
        "de" => "und|at|plus|gleich|Raute|Paragraf|mal|geteilt durch|plus minus|Prozent|Promille|Grad|Euro|Dollar|Pfund",
        "pt" => "e|arroba|mais|igual a|cerquilha|seção|vezes|dividido por|mais ou menos|por cento|por mil|graus|euro|dólar|libra",
        "it" => "e|chiocciola|più|uguale|cancelletto|paragrafo|per|diviso|più o meno|percento|per mille|gradi|euro|dollaro|sterlina",
        "pl" => "i|małpa|plus|równa się|kratka|paragraf|razy|podzielić przez|plus minus|procent|promil|stopni|euro|dolar|funt",
        "tr" => "ve|et|artı|eşittir|kare|bölüm|çarpı|bölü|artı eksi|yüzde|binde|derece|avro|dolar|sterlin",
        "ru" => "и|собака|плюс|равно|решётка|параграф|умножить на|разделить на|плюс минус|процент|промилле|градусов|евро|доллар|фунт",
        "nl" => "en|at|plus|is gelijk aan|hekje|paragraaf|maal|gedeeld door|plus min|procent|promille|graden|euro|dollar|pond",
        "cs" => "a|zavináč|plus|rovná se|mřížka|paragraf|krát|děleno|plus minus|procent|promile|stupňů|euro|dolar|libra",
        "ar" => "و|آت|زائد|يساوي|رقم|قسم|ضرب|على|زائد ناقص|بالمائة|في الألف|درجة|يورو|دولار|جنيه",
        "hu" => "és|kukac|plusz|egyenlő|kettőskereszt|paragrafus|szorozva|osztva|plusz mínusz|százalék|ezrelék|fok|euró|dollár|font",
        "ko" => "및|골뱅이|더하기|는|샵|조항|곱하기|나누기|플러스마이너스|퍼센트|퍼밀|도|유로|달러|파운드",
        "hi" => "और|ऐट|प्लस|बराबर|हैश|धारा|गुणा|भाग|प्लस माइनस|प्रतिशत|प्रति हज़ार|डिग्री|यूरो|डॉलर|पाउंड",
        "zh" => "和|艾特|加|等于|井号|节|乘以|除以|正负|百分号|千分号|度|欧元|美元|英镑",
        "ja" => "と|アット|プラス|イコール|シャープ|節|かける|わる|プラスマイナス|パーセント|パーミル|度|ユーロ|ドル|ポンド",
        _ => throw new ArgumentException($"No symbol names for the language '{language}'.", nameof(language)),
    };

    private static CurrencyUnit Unit(string gender, string other, params (string Category, string Form)[] forms) => new(gender, other, null, forms);

    private void AddCurrency(string language, string code, params string[] signs)
    {
        CurrencyUnits units = (language, code) switch
        {
            ("zh", "USD") => new(Unit(M, "美元"), Unit(M, "美分")),
            ("zh", "EUR") => new(Unit(M, "欧元"), Unit(M, "欧分")),
            ("zh", "GBP") => new(Unit(M, "英镑"), Unit(M, "便士")),
            ("hi", "USD") => new(Unit(M, "डॉलर"), Unit(M, "सेंट")),
            ("hi", "EUR") => new(Unit(M, "यूरो"), Unit(M, "सेंट")),
            ("hi", "GBP") => new(Unit(M, "पाउंड"), Unit(M, "पेंस")),
            _ => CurrencyUnits.Find(language, code),
        };
        foreach (string sign in signs) Currencies[sign] = units;
    }

    private void AddHomeCurrency(string language)
    {
        (CurrencyUnits? units, string signs) = language switch
        {
            "pt" => (new CurrencyUnits(new CurrencyUnit(M, "reais", "de reais", ("one", "real")), Unit(M, "centavos", ("one", "centavo"))), "R$|BRL"),
            "pl" => (new CurrencyUnits(Unit(M, "złotych", ("one", "złoty"), ("few", "złote")), Unit(M, "groszy", ("one", "grosz"), ("few", "grosze"))), "zł|PLN"),
            "tr" => (new CurrencyUnits(Unit(M, "lira"), Unit(M, "kuruş")), "₺|TL|TRY"),
            "ru" => (new CurrencyUnits(Unit(M, "рублей", ("one", "рубль"), ("few", "рубля")), Unit(F, "копеек", ("one", "копейка"), ("few", "копейки"))), "₽|руб.|руб|RUB"),
            "cs" => (new CurrencyUnits(Unit(F, "korun", ("one", "koruna"), ("few", "koruny")), Unit(M, "haléřů", ("one", "haléř"), ("few", "haléře"))), "Kč|CZK"),
            "hu" => (new CurrencyUnits(Unit(M, "forint"), null), "Ft|HUF"),
            "ko" => (new CurrencyUnits(Unit(M, "원"), null), "₩|KRW"),
            "hi" => (new CurrencyUnits(Unit(M, "रुपये", ("one", "रुपया")), Unit(M, "पैसे", ("one", "पैसा"))), "₹|रु.|Rs.|Rs|INR"),
            "zh" => (new CurrencyUnits(Unit(M, "元"), Unit(M, "分")), "¥|CNY|RMB"),
            "ja" => (new CurrencyUnits(Unit(M, "円"), null), "¥|JPY"),
            _ => ((CurrencyUnits?)null, ""),
        };
        if (units is null) return;
        foreach (string sign in signs.Split('|')) Currencies[sign] = units;
    }

    /// <summary>
    /// Lists are "short=long" pairs separated by "|"; a space in a short form may be missing in the text. The source named for a
    /// language has the first list's short forms; for those in <c>ours</c> no source was found, so they are our own choice.
    /// </summary>
    private void AddAbbreviations(string language)
    {
        switch (language)
        {
            case "en":
                // U.S. GPO Style Manual 2016, ch. 9.
                Add(Place.BeforeNumber, "No.=number|Nos.=numbers|p.=page|pp.=pages|vol.=volume|ch.=chapter|fig.=figure", ours: "#=number");
                Add(Place.BeforeName, "St.=Saint");
                Add(Place.EndsSentence, "etc.=et cetera|a.m.=a m|p.m.=p m|Jr.=junior|Sr.=senior|Ltd.=limited|Co.=company|Corp.=corporation", ours: "Inc.=incorporated");
                Add(Place.Anywhere, "Mr.=mister|Dr.=doctor|Prof.=professor|St.=street|Ave.=avenue|Rd.=road|Gen.=general|Col.=colonel|Capt.=captain|Lt.=lieutenant|Gov.=governor|Rev.=reverend|Hon.=honorable|vs.=versus|e.g.=for example|i.e.=that is|approx.=approximately", ours: "Mr=mister|Mrs.=missus|Mrs=missus|Ms.=miz|Ms=miz|Dr=doctor|Sgt.=sergeant|Mt.=mount|dept.=department");
                break;
            case "es":
                // RAE and ASALE, Ortografía básica, list of abbreviations.
                Add(Place.BeforeNumber, "n.º=número|núm.=número|pág.=página|p.=página|vol.=volumen|cap.=capítulo|art.=artículo|tel.=teléfono", ours: "nº=número|págs.=páginas");
                Add(Place.BeforeName, "D.=don|D.ª=doña|Dña.=doña|Sto.=santo", ours: "Sta.=santa");
                Add(Place.EndsSentence, "etc.=etcétera|EE. UU.=Estados Unidos", ours: "EE.UU.=Estados Unidos");
                Add(Place.Anywhere, "Sr.=señor|Sra.=señora|Sr.ª=señora|Srta.=señorita|Dr.=doctor|Dra.=doctora|Prof.=profesor|Prof.ª=profesora|Lic.=licenciado|Ing.=ingeniero|Ud.=usted|Avda.=avenida|Av.=avenida|p. ej.=por ejemplo|aprox.=aproximadamente", ours: "Sres.=señores|Sras.=señoras|Uds.=ustedes|Vd.=usted|Vds.=ustedes");
                break;
            case "fr":
                // Bureau de la traduction (Canada), Le guide du rédacteur, ch. 1.
                Add(Place.BeforeNumber, "nº=numéro|p.=page|vol.=volume|chap.=chapitre", ours: "n°=numéro|pp.=pages|art.=article|tél.=téléphone");
                Add(Place.BeforeName, "M.=monsieur|MM.=messieurs|Me=maître|Pr=professeur", ours: "St=saint|Ste=sainte");
                Add(Place.EndsSentence, "etc.=et cetera");
                Add(Place.Anywhere, "Mme=madame|Mmes=mesdames|Mlle=mademoiselle|Mlles=mesdemoiselles|Dr=docteur|bd=boulevard|p. ex.=par exemple", ours: "Dr.=docteur|av.=avenue|c.-à-d.=c'est-à-dire|env.=environ");
                break;
            case "de":
                // Amtliches Regelwerk der deutschen Rechtschreibung 2024.
                Add(Place.BeforeNumber, "Nr.=Nummer|Bd.=Band|Abb.=Abbildung", ours: "Nrn.=Nummern|S.=Seite|Kap.=Kapitel|Art.=Artikel|Abs.=Absatz|Tel.=Telefon");
                Add(Place.BeforeName, "St.=Sankt", ours: "Hr.=Herr|Fr.=Frau");
                Add(Place.EndsSentence, "usw.=und so weiter|etc.=et cetera|u. a.=unter anderem", ours: "u. Ä.=und Ähnliches|v. Chr.=vor Christus|n. Chr.=nach Christus");
                Add(Place.Anywhere, "Dipl.-Ing.=Diplomingenieur|z. B.=zum Beispiel|bzw.=beziehungsweise|ca.=circa|vgl.=vergleiche|z. T.=zum Teil", ours: "Dr.=Doktor|Prof.=Professor|d. h.=das heißt|ggf.=gegebenenfalls|evtl.=eventuell|inkl.=inklusive|Str.=Straße|Mio.=Millionen|Mrd.=Milliarden");
                break;
            case "pt":
                // Academia Brasileira de Letras, Reduções.
                Add(Place.BeforeNumber, "núm.=número|pág.=página|págs.=páginas|p.=página|vol.=volume|cap.=capítulo|art.=artigo|tel.=telefone", ours: "n.º=número|nº=número");
                Add(Place.BeforeName, "S.ta=santa|Sto.=santo", ours: "Sta.=santa");
                Add(Place.EndsSentence, "etc.=et cetera|Ltda.=limitada");
                Add(Place.Anywhere, "Sr.=senhor|Dr.=doutor|Dra.=doutora|Prof.=professor|Prof.ª=professora|Av.=avenida|p. ex.=por exemplo|aprox.=aproximadamente", ours: "Sra.=senhora|Sr.ª=senhora|Srta.=senhorita|Srs.=senhores|Dr.ª=doutora|Profa.=professora|Eng.=engenheiro|R.=rua");
                break;
            case "it":
                // Wikizionario, Appendice:Abbreviazioni; no official list found.
                Add(Place.BeforeNumber, "n.=numero|pag.=pagina|pagg.=pagine|p.=pagina|vol.=volume|cap.=capitolo|art.=articolo|tel.=telefono", ours: "n°=numero|nº=numero");
                Add(Place.EndsSentence, "ecc.=eccetera|a.C.=avanti Cristo|d.C.=dopo Cristo");
                Add(Place.Anywhere, "sig.=signor|sig.ra=signora|sig.na=signorina|sigg.=signori|dott.=dottor|dr.=dottor|ing.=ingegner|geom.=geometra|ca.=circa", ours: "dott.ssa=dottoressa|prof.=professor|prof.ssa=professoressa|avv.=avvocato|on.=onorevole|p. es.=per esempio");
                break;
            case "pl":
                // Polish Wikipedia, Skrót; no official list opened.
                Add(Place.BeforeNumber, "", ours: "nr=numer|s.=strona|str.=strona|t.=tom|rozdz.=rozdział|art.=artykuł|ok.=około|tel.=telefon");
                Add(Place.AfterNumber, "", ours: "r.=roku|w.=wiek|tys.=tysięcy|mln=milionów|mld=miliardów|godz.=godzin|min=minut");
                Add(Place.BeforeName, "", ours: "ul.=ulica|al.=aleja|pl.=plac|św.=święty|ks.=ksiądz");
                Add(Place.EndsSentence, "itd.=i tak dalej|itp.=i tym podobne", ours: "m.in.=między innymi");
                Add(Place.Anywhere, "dr=doktor|np.=na przykład", ours: "prof.=profesor|mgr=magister|inż.=inżynier|tzw.=tak zwany|tzn.=to znaczy|tj.=to jest|godz.=godzina");
                break;
            case "tr":
                // TDK, Kısaltmalar Dizini.
                Add(Place.BeforeNumber, "No.=numara|s.=sayfa|tel.=telefon", ours: "No:=numara|c.=cilt");
                Add(Place.EndsSentence, "vb.=ve benzeri|vs.=vesaire|vd.=ve diğerleri");
                Add(Place.Anywhere, "Dr.=doktor|Prof.=profesör|Av.=avukat|Cad.=caddesi|Mah.=mahallesi|Apt.=apartmanı", ours: "Doç.=doçent|Sok.=sokağı|örn.=örneğin|bkz.=bakınız|yy.=yüzyıl");
                break;
            case "ru":
                // Мильчин, Чельцова, Справочник издателя и автора (orfogrammka.ru), not an official list; it uses these without explaining them.
                Add(Place.BeforeNumber, "№=номер", ours: "стр.=страница|с.=страница|гл.=глава|рис.=рисунок|ст.=статья|тел.=телефон");
                Add(Place.AfterNumber, "млрд=миллиардов", ours: "г.=года|гг.=годов|в.=век|вв.=века|тыс.=тысяч|млн=миллионов|коп.=копеек|мин.=минут|ч.=часов");
                Add(Place.BeforeName, "", ours: "г.=город|ул.=улица|пр.=проспект|пл.=площадь|им.=имени|св.=святой");
                Add(Place.EndsSentence, "и т. д.=и так далее|и т. п.=и тому подобное", ours: "и др.=и другие|и пр.=и прочее");
                Add(Place.Anywhere, "т. е.=то есть", ours: "т. к.=так как|т. н.=так называемый|напр.=например|проф.=профессор|акад.=академик|д-р=доктор|г-н=господин|г-жа=госпожа|н. э.=нашей эры");
                break;
            case "nl":
                // Besluit bekendmaking spellingvoorschriften 2005, rule 17.1.
                Add(Place.BeforeNumber, "blz.=bladzijde|p.=pagina", ours: "nr.=nummer|nrs.=nummers|hfst.=hoofdstuk|art.=artikel|tel.=telefoon");
                Add(Place.BeforeName, "", ours: "St.=sint");
                Add(Place.EndsSentence, "", ours: "enz.=enzovoort|etc.=et cetera|e.d.=en dergelijke|v. Chr.=voor Christus|n. Chr.=na Christus");
                Add(Place.Anywhere, "mr.=meester|bijv.=bijvoorbeeld|bv.=bijvoorbeeld|m.a.w.=met andere woorden", ours: "dhr.=de heer|mevr.=mevrouw|mw.=mevrouw|dr.=doctor|drs.=doctorandus|prof.=professor|ir.=ingenieur|ing.=ingenieur|d.w.z.=dat wil zeggen|o.a.=onder andere|ca.=circa|a.u.b.=alstublieft|t.o.v.=ten opzichte van|i.p.v.=in plaats van");
                break;
            case "cs":
                // ÚJČ, Internetová jazyková příručka, Zkratky čistě grafické.
                Add(Place.BeforeNumber, "č.=číslo|str.=strana|s.=strana|cca=cirka", ours: "kap.=kapitola|obr.=obrázek|tel.=telefon");
                Add(Place.AfterNumber, "mil.=milionů|mld.=miliard", ours: "tis.=tisíc|hod.=hodin|min.=minut");
                Add(Place.BeforeName, "p.=pan", ours: "ul.=ulice|nám.=náměstí|sv.=svatý");
                Add(Place.EndsSentence, "atd.=a tak dále|apod.=a podobně|aj.=a jiné|př. n. l.=před naším letopočtem|n. l.=našeho letopočtu");
                Add(Place.Anywhere, "např.=například|tzv.=takzvaný|tj.=to jest|tzn.=to znamená|pí=paní|popř.=popřípadě", ours: "prof.=profesor|doc.=docent|Dr.=doktor|Ing.=inženýr|MUDr.=doktor medicíny|Mgr.=magistr|Bc.=bakalář|resp.=respektive");
                break;
            case "ar":
                // Diwan al-Arab, article on abbreviations; no academy list found.
                Add(Place.BeforeNumber, "", ours: "ص.=صفحة");
                Add(Place.AfterNumber, "م.=ميلادي|هـ=هجري");
                Add(Place.EndsSentence, "إلخ=إلى آخره", ours: "إلخ.=إلى آخره|الخ=إلى آخره");
                Add(Place.Anywhere, "د.=دكتور|أ.د.=أستاذ دكتور", ours: "أ.=أستاذ|م.=مهندس");
                break;
            case "hu":
                // AkH. 12, § 284 and the list of abbreviations.
                Add(Place.BeforeNumber, "tel.=telefon|de.=délelőtt|du.=délután");
                Add(Place.EndsSentence, "stb.=satöbbi|Kft.=korlátolt felelősségű társaság|Zrt.=zártkörűen működő részvénytársaság");
                Add(Place.Anywhere, "pl.=például|ún.=úgynevezett|ill.=illetve|dr.=doktor|prof.=professzor|id.=idősebb|ifj.=ifjabb|özv.=özvegy|kb.=körülbelül|vö.=vesd össze|u.=utca|old.=oldal");
                break;
            case "ko":
                // no public list found.
                Add(Place.BeforeNumber, "", ours: "No.=넘버|p.=페이지");
                break;
            case "hi":
                // no public list found.
                Add(Place.BeforeNumber, "", ours: "क्र.=क्रमांक|पृ.=पृष्ठ|नं.=नंबर");
                Add(Place.EndsSentence, "", ours: "इ.=इत्यादि");
                Add(Place.Anywhere, "", ours: "डॉ.=डॉक्टर|डा.=डॉक्टर|प्रो.=प्रोफ़ेसर|श्री.=श्री|कु.=कुमारी|पं.=पंडित|कि.मी.=किलोमीटर");
                break;
        }
    }

    private static string Key(string shortForm, Place place)
    {
        var key = new StringBuilder(shortForm.Length);
        foreach (char c in shortForm) if (c is not (' ' or '\u202f')) key.Append(c);
        return place == Place.BeforeName ? key.ToString() : key.ToString().ToLowerInvariant();
    }

    private void Add(Place place, string list, string ours = "")
    {
        var words = new Dictionary<string, string>(StringComparer.Ordinal);
        var shortForms = new List<string>();
        foreach (string pair in (list + "|" + ours).Split('|'))
        {
            if (pair.Length == 0) continue;
            int cut = pair.IndexOf('=');
            string shortForm = pair.Substring(0, cut);
            shortForms.Add(shortForm);
            words[Key(shortForm, place)] = pair.Substring(cut + 1);
        }
        // The longest form first, so that "Sr.ª" isn't read as "Sr.". A form that ends in a letter ends at a word boundary.
        var alternatives = shortForms.OrderByDescending(s => s.Length).Select(s =>
            string.Join("[ \u202f]?", s.Split(' ').Select(Regex.Escape)) + (char.IsLetterOrDigit(s[s.Length - 1]) ? @"(?![\p{L}\p{M}\p{N}.])" : ""));
        string body = "(?<k>" + string.Join("|", alternatives) + ")";
        const string start = @"(?<![\p{L}\p{M}\p{N}.])";
        string pattern = place switch
        {
            Place.BeforeNumber => start + body + "[ \u202f]?(?=[0-9])",
            Place.AfterNumber => "(?<=[0-9][ \u202f]?)" + body,
            // A capitalized word, not another initial.
            Place.BeforeName => start + body + @"(?=[ \u202f]\p{Lu}[\p{Ll}'])",
            _ => start + body,
        };
        var options = RegexOptions.CultureInvariant | (place == Place.BeforeName ? RegexOptions.None : RegexOptions.IgnoreCase);
        // A number takes its word on the other side of a space.
        if (place == Place.BeforeNumber) foreach (string key in words.Keys.ToList()) words[key] += " ";
        if (place == Place.AfterNumber) foreach (string key in words.Keys.ToList()) words[key] = " " + words[key];
        _abbreviations.Add((new Regex(pattern, options), words, place));
    }
}
