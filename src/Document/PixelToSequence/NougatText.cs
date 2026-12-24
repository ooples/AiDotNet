using System.Globalization;
using System.Text.RegularExpressions;
using AiDotNet.Helpers;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// The rules that turn what Nougat writes into clean Markdown. They follow <c>postprocessing.py</c> of the authors' code
/// (https://github.com/facebookresearch/nougat, MIT licence, Copyright (c) Meta Platforms, Inc. and affiliates).
/// </summary>
/// <remarks>The authors look the last word up in a dictionary to decide whether a space follows it, so that pages can be joined.
/// Without that dictionary their code always adds the space, and so does this one.</remarks>
internal static class NougatText
{
    private const RegexOptions Lines = RegexOptions.Multiline;

    /// <summary>Cleans the text of one page.</summary>
    internal static string Clean(string text)
    {
        // Titles this long are not titles.
        text = RegexHelper.Replace(text, @"(?:\n|^)#+ \d*\W? ?(.{100,})", "\n$1").Trim();
        text = text.Replace("\n* [leftmargin=*]\n", "\n");
        text = RegexHelper.Replace(text, @"^#+ (?:\.?(?:\d|[ixv])+)*\s*(?:$|\n\s*)", "", Lines);
        string[] lines = text.Split('\n');
        string final = lines[lines.Length - 1];
        // A title with nothing below it was made up.
        if (lines.Length > 1 && final.StartsWith("#", StringComparison.Ordinal) && final.TrimStart('#').StartsWith(" ", StringComparison.Ordinal))
            text = string.Join("\n", lines.Take(lines.Length - 1));
        text = CutRepetition(text);
        text = RemoveRepeatedReferences(text);
        text = RegexHelper.Replace(text, @"^\* \[\d+\](\s?[A-W]\.+\s?){10,}.*$", "", Lines);
        text = RegexHelper.Replace(text, @"^(\* \[\d+\])\[\](.*)$", "$1$2", Lines);
        text = RegexHelper.Replace(text, @"(^\w\n\n|\n\n\w$)", "");
        // Formulas written as emphasis.
        text = RegexHelper.Replace(text, @"([\s.,()])_([a-zA-Z0-9])__([a-zA-Z0-9]){1,3}_([\s.,:()])", @"$1\($2_{$3}\)$4");
        text = RegexHelper.Replace(text, @"([\s.,\d])_([a-zA-Z0-9])_([\s.,\d;])", @"$1\($2\)$3");
        text = RegexHelper.Replace(text, @"(\nFootnote .*?:) (?:footnotetext|thanks):\W*(.*(?:\n\n|$))", "$1 $2");
        text = RegexHelper.Replace(text, @"\[FOOTNOTE:.+?\](.*?)\[ENDFOOTNOTE\]", "");
        text = SplitLists(text);

        // How this page joins the next one.
        if (text.EndsWith(".", StringComparison.Ordinal) || text.EndsWith("}", StringComparison.Ordinal)) text += "\n\n";
        string last = text.Substring(text.LastIndexOf('\n') + 1);
        if (RegexHelper.IsMatch(text, "^[A-Z0-9,;:]$")) text += " ";
        else if (StartsWithAny(text, "#", "**", @"\begin")) text = "\n\n" + text;
        else if (StartsWithAny(last, "#", "Figure", "Table")) text += "\n\n";
        else text += " ";

        foreach (string line in text.Split('\n'))
            if (Count(line, @"\begin{tabular}") > 15 || Count(line, @"\multicolumn") > 60 || Count(line, "&") > 400) text = text.Replace(line, "");
        text = text.Replace(@"\begin{table} \begin{tabular}", "\\begin{table}\n\\begin{tabular}")
            .Replace(@"\end{tabular} \end{table}", "\\end{tabular}\n\\end{table}").Replace(@"\end{table} Tab", "\\end{table}\nTab");
        text = RegexHelper.Replace(text, @"(^.+)\\begin{tab", "$1\n\\begin{tab", Lines);
        text = text.Replace(@"\begin{tabular}{l l}  & \\ \end{tabular}", "").Replace("\\begin{tabular}{}\n\n\\end{tabular}", "")
            .Replace(@"\begin{array}[]{", @"\begin{array}{");
        text = RegexHelper.Replace(text, @"\\begin{tabular}{([clr ]){2,}}\s*[& ]*\s*(\\\\)? \\end{tabular}", "");
        text = RegexHelper.Replace(text, @"(\*\*S\. A\. B\.\*\*\n+){2,}", "");
        text = RegexHelper.Replace(text, @"^#+( [\[\d\w])?$", "", Lines);
        text = RegexHelper.Replace(text, @"^\.\s*$", "", Lines);
        return RegexHelper.Replace(text, @"\n{3,}", "\n\n");
    }

    /// <summary>Writes equation numbers, bold formulas and links the way Markdown readers understand them.</summary>
    internal static string ForMarkdown(string text)
    {
        text = RegexHelper.Replace(text, @"^\(([\d.]+[a-zA-Z]?)\) \\\[(.+?)\\\]$", @"\[$2 \tag{$1}\]", Lines);
        text = RegexHelper.Replace(text, @"^\\\[(.+?)\\\] \(([\d.]+[a-zA-Z]?)\)$", @"\[$1 \tag{$2}\]", Lines);
        text = RegexHelper.Replace(text, @"^\\\[(.+?)\\\] \(([\d.]+[a-zA-Z]?)\) (\\\[.+?\\\])$", @"\[$1 \tag{$2}\] $3", Lines);
        text = text.Replace(@"\. ", ". ").Replace(@"\bm{", @"\mathbf{").Replace(@"{\\bm ", @"\mathbf{");
        text = RegexHelper.Replace(text, @"\\mbox{ ?\\boldmath\$(.*?)\$}", @"\mathbf{$1}");
        text = RegexHelper.Replace(text, @"((?:http|ftp|https):\/\/(?:[\w_-]+(?:(?:\.[\w_-]+)+))(?:[\w.,@?^=%&:\/~+#-]*[\w@?^=%&\/~+#-]))", "[$1]($1)");
        return RegexHelper.Replace(text, @"```\s*(.+?)\s*```", "```\n$1\n```", RegexOptions.Singleline);
    }

    private static bool StartsWithAny(string text, params string[] starts) => starts.Any(start => text.StartsWith(start, StringComparison.Ordinal));

    private static int Count(string text, string part)
    {
        int count = 0;
        for (int at = text.IndexOf(part, StringComparison.Ordinal); at >= 0; at = text.IndexOf(part, at + part.Length, StringComparison.Ordinal)) count++;
        return count;
    }

    // If the text ends in one passage of at least 30 characters again and again, keeps it once, up to the end of its sentence.
    internal static string CutRepetition(string text)
    {
        const int shortest = 30;
        string lower = text.ToLowerInvariant();
        int length = lower.Length, repeated = 0;
        for (int size = shortest; size < length / 2; size++)
            if (string.CompareOrdinal(lower, length - (2 * size), lower, length - size, size) == 0) repeated = size;
        if (repeated == 0) return text;

        string passage = lower.Substring(length - repeated);
        int kept = length;
        while (kept >= repeated && string.CompareOrdinal(lower, kept - repeated, passage, 0, repeated) == 0) kept -= repeated;
        string tail = lower.Substring(kept);
        char[] ends = { '.', '?', '!', '\n' };
        while (true)
        {
            int end = kept < length ? lower.IndexOfAny(ends, kept) : -1;
            int start = kept > 1 ? lower.LastIndexOfAny(ends, kept - 1, kept - 1) : -1;
            if (end <= 0 || start <= 0) break;
            kept = end + 1;
            if (tail.Contains(lower.Substring(start, end - start))) break;
        }
        return text.Substring(0, kept);
    }

    private static string WithoutNumbers(string line) => RegexHelper.Replace(line, @"(?:[\d_]|\*\*)", "").Trim();

    // Twice the longest common subsequence over both lengths.
    internal static double Likeness(string a, string b)
    {
        if (a.Length + b.Length == 0) return 1;
        var row = new int[b.Length + 1];
        foreach (char c in a)
        {
            int diagonal = 0;
            for (int j = 1; j <= b.Length; j++)
            {
                int above = row[j];
                row[j] = c == b[j - 1] ? diagonal + 1 : Math.Max(above, row[j - 1]);
                diagonal = above;
            }
        }
        return 2.0 * row[b.Length] / (a.Length + b.Length);
    }

    // Reference lists that say almost the same in more than 15 lines are made up.
    private static string RemoveRepeatedReferences(string text)
    {
        string[] lines = text.Split('\n'), clean = lines.Select(WithoutNumbers).ToArray();
        var alike = new bool[lines.Length];
        for (int i = 0; i + 1 < lines.Length; i++)
        {
            int j = i + 1;
            while (clean[j].Length == 0 && j < lines.Length - 1) j++;
            if (clean[i].Length is > 3 and < 200 && clean[j].Length is > 3 and < 200 && !clean[i].StartsWith("[MISSING_PAGE", StringComparison.Ordinal)
                && (clean[i] == clean[j] || Likeness(clean[i], clean[j]) > 0.9))
                for (int k = i; k < j; k++) alike[k] = true;
        }
        int[] marked = Enumerable.Range(0, lines.Length).Where(i => alike[i]).ToArray();
        var made = new List<string>();
        for (int i = 0, first = 0; i < marked.Length; i++)
        {
            if (i + 1 < marked.Length && marked[i + 1] - marked[i] <= 3) continue;
            if (marked[i] + 2 - marked[first] > 15) made.Add(Passage(lines, clean, marked[first], marked[i] + 2));
            first = i + 1;
        }
        for (int i = made.Count - 1; i >= 0; i--)
            if (made[i].Length > 0) text = text.Replace(made[i], "\n\n[MISSING_PAGE_POST]\n\n");
        return RegexHelper.Replace(text, @"## References\n+\[MISSING_PAGE_POST(:\d+)?\]", "\n\n[MISSING_PAGE_POST$1]");
    }

    // The made-up lines [from, to) with the lines around them that belong to them.
    private static string Passage(string[] lines, string[] clean, int from, int to)
    {
        const string Entry = "* [";
        string pattern = clean[from];
        bool startsInside = false;
        int before = Math.Max(0, from - 1), stop = Math.Max(0, from - 5);
        for (int i = before; i > stop; i--)
        {
            if (lines[i].Length == 0) continue;
            if (lines[i] == "## References")
            {
                from = i;
                break;
            }
            if (Likeness(pattern, WithoutNumbers(lines[i])) >= 0.9) continue;
            from = i + 1;
            string above = lines[Math.Max(0, i - 1)];
            int entry = above.IndexOf(Entry, StringComparison.Ordinal);
            string reference = WithoutNumbers(entry < 0 ? "" : above.Substring(entry + Entry.Length));
            if (reference.Length >= 0.75 * pattern.Length && Likeness(pattern, reference) < 0.9) from = i;
            startsInside = true;
            break;
        }
        for (int i = Math.Min(lines.Length, to), end = Math.Min(lines.Length, to + 5); i < end; i++)
        {
            if (Likeness(pattern, WithoutNumbers(lines[i])) >= 0.9) continue;
            to = i;
            break;
        }
        to = Math.Min(to, lines.Length - 1);
        string passage = string.Join("\n", lines.Skip(from).Take(to + 1 - from));

        // What follows the shared start of the last two lines belongs to the next page.
        string previous = lines[to - 1], next = lines[to];
        int a = -1, b = -1;
        while (Advance(previous, ref a) && Advance(next, ref b) && previous[a] == next[b])
        {
        }
        if (startsInside && passage.IndexOf(Entry, StringComparison.Ordinal) is var first and >= 0) passage = passage.Substring(first);
        int beyond = b < 0 ? 0 : next.Length - Math.Min(b, next.Length - 1) - 1;
        return passage.Substring(0, Math.Max(0, passage.Length - beyond)).Trim();

        // To the next character that is not a number; at the end, the position stays on the last one.
        static bool Advance(string line, ref int at)
        {
            while (at + 1 < line.Length)
            {
                at++;
                if (!IsNumber(line[at])) return true;
            }
            return false;
        }

        static bool IsNumber(char c) => char.GetUnicodeCategory(c) is UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber;
    }

    // Puts list items that were written on one line on lines of their own, indented by their numbering.
    private static string SplitLists(string text)
    {
        var matches = RegexHelper.Matches(text, @"(?:^)(-|\*)?(?!-|\*) ?((?:\d|[ixv])+ )?.+? (-|\*) (((?:\d|[ixv])+)\.(\d|[ixv]) )?.*(?:$)",
            RegexOptions.IgnoreCase | Lines).Cast<Match>().Reverse().ToList();
        foreach (var match in matches)
        {
            if (!match.Groups[1].Success) continue;
            string mark = match.Groups[3].Value + " ";
            string[] items = match.Value.Split(new[] { mark }, StringSplitOptions.None).Skip(1).ToArray();
            var list = new System.Text.StringBuilder();
            for (int i = 0; i < items.Length; i++)
            {
                string item = items[i].Trim();
                int space = item.IndexOf(' ');
                if (space < 0 || space == item.Length - 1) continue;
                string number = item.Substring(0, space);
                int level = RegexHelper.IsMatch(number, @"^[\dixv]+((?:\.[\dixv])?)+$", RegexOptions.IgnoreCase | Lines) ? number.Count(c => c == '.') : 0;
                if (i > 0) list.Append('\n');
                list.Append('\t', level).Append(i > 0 || match.Index == 0 ? mark : match.Groups[1].Value + " ").Append(item);
            }
            string rest = text.Substring(match.Index + match.Length);
            text = text.Substring(0, match.Index) + list + (rest.Length == 0 ? "\n" : rest);
        }
        return text;
    }
}
