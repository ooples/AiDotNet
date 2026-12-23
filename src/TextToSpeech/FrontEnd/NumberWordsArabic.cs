using System.Numerics;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// Modern Standard Arabic numbers in the nominative, by the grammar of numerals: 3 to 10 take the opposite gender of what
/// they count (so the forms with tāʾ marbūṭa count masculine nouns and stand alone), 11 and 12 agree in both parts, 13 to
/// 19 are polar in the units and agree in the ten, units come before tens, and each part is joined with wa-.
/// </summary>
internal static class NumberWordsArabic
{
    internal const string Minus = "ناقص";

    private static readonly string[] CountingMasculine =
    {
        "صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة", "أحد عشر", "اثنا عشر",
        "ثلاثة عشر", "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر",
    };

    private static readonly string[] CountingFeminine =
    {
        "صفر", "واحدة", "اثنتان", "ثلاث", "أربع", "خمس", "ست", "سبع", "ثماني", "تسع", "عشر", "إحدى عشرة", "اثنتا عشرة",
        "ثلاث عشرة", "أربع عشرة", "خمس عشرة", "ست عشرة", "سبع عشرة", "ثماني عشرة", "تسع عشرة",
    };

    private static readonly string[] Tens = { "", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون" };

    private static readonly string[] Hundreds =
    {
        "", "مائة", "مائتان", "ثلاثمائة", "أربعمائة", "خمسمائة", "ستمائة", "سبعمائة", "ثمانمائة", "تسعمائة",
    };

    // Singular, dual, plural after 3 to 10, accusative after 11 to 99. All are masculine.
    private static readonly string[][] Powers =
    {
        new[] { "ألف", "ألفان", "آلاف", "ألفًا" },
        new[] { "مليون", "مليونان", "ملايين", "مليونًا" },
        new[] { "مليار", "ملياران", "مليارات", "مليارًا" },
        new[] { "تريليون", "تريليونان", "تريليونات", "تريليونًا" },
        new[] { "كوادريليون", "كوادريليونان", "كوادريليونات", "كوادريليونًا" },
    };

    private static readonly string[] Ordinals =
    {
        "", "الأول", "الثاني", "الثالث", "الرابع", "الخامس", "السادس", "السابع", "الثامن", "التاسع", "العاشر",
    };

    private static readonly BigInteger Limit = BigInteger.Pow(1000, 6);

    /// <summary>A cardinal; the digits after the separator are read one by one after "fāṣila".</summary>
    internal static string Cardinal(DecimalNumber value, bool feminine)
    {
        var words = new List<string>();
        if (value.IsNegative) words.Add(Minus);
        if (value.Whole < Limit) words.Add(Whole(value.Whole, feminine));
        else words.AddRange(value.Whole.ToString(CultureInfo.InvariantCulture).Select(d => CountingMasculine[d - '0']));
        if (value.Fraction.Length > 0)
        {
            words.Add("فاصلة");
            words.AddRange(value.Fraction.Select(d => CountingMasculine[d - '0']));
        }
        return string.Join(" ", words);
    }

    private static string Whole(BigInteger value, bool feminine)
    {
        if (value.IsZero) return CountingMasculine[0];
        var parts = new List<string>();
        for (int power = Powers.Length; power > 0; power--)
        {
            var unit = BigInteger.Pow(1000, power);
            int count = (int)(value / unit);
            value %= unit;
            if (count == 0) continue;
            string[] names = Powers[power - 1];
            int last = count % 100;
            if (count == 1) parts.Add(names[0]);
            else if (count == 2) parts.Add(names[1]);
            else if (last is 1 or 2)
            {
                // 101 thousand is a hundred thousand and a thousand.
                parts.Add(Construct(count - last) + " " + names[0]);
                parts.Add(names[last - 1]);
            }
            else parts.Add((last == 0 ? Construct(count) : BelowThousand(count, feminine: false)) + " " + names[last == 0 ? 0 : last <= 10 ? 2 : 3]);
        }
        if (!value.IsZero) parts.Add(BelowThousand((int)value, feminine));
        return string.Join(" و", parts);
    }

    /// <summary>Full hundreds before a noun: the dual loses its nūn.</summary>
    private static string Construct(int hundreds) => hundreds == 200 ? "مائتا" : Hundreds[hundreds / 100];

    private static string BelowThousand(int value, bool feminine)
    {
        string[] units = feminine ? CountingFeminine : CountingMasculine;
        var parts = new List<string>();
        if (value >= 100) parts.Add(Hundreds[value / 100]);
        value %= 100;
        if (value >= 20)
        {
            // In compounds one is "iḥdā" for a feminine noun.
            if (value % 10 > 0) parts.Add(feminine && value % 10 == 1 ? "إحدى" : units[value % 10]);
            parts.Add(Tens[value / 10]);
        }
        else if (value > 0)
        {
            parts.Add(units[value]);
        }
        return string.Join(" و", parts);
    }

    /// <summary>
    /// Masculine ordinals from 1 to 1999: above a hundred "the first after the hundred", which is how the grammar forms them.
    /// </summary>
    internal static bool TryOrdinal(BigInteger value, out string words)
    {
        words = "";
        if (value < 1 || value >= 2000) return false;
        int number = (int)value, rest = number % 100, hundreds = number % 1000 / 100;
        string below = rest switch
        {
            0 => "",
            <= 10 => Ordinals[rest],
            < 20 => (rest == 11 ? "الحادي" : Ordinals[rest - 10]) + " عشر",
            _ => (rest % 10 == 0 ? "" : (rest % 10 == 1 ? "الحادي" : Ordinals[rest % 10]) + " و") + "ال" + Tens[rest / 10],
        };
        // After "baʿda" the dual is in the genitive.
        string hundred = hundreds == 0 ? "" : "ال" + (hundreds == 2 && (rest > 0) ? "مائتين" : Hundreds[hundreds]);
        string thousand = number >= 1000 ? "الألف" : "";
        string above = hundred.Length > 0 && thousand.Length > 0 ? thousand + " و" + hundred : hundred + thousand;
        words = below.Length > 0 && above.Length > 0 ? below + " بعد " + above : below + above;
        return true;
    }
}
