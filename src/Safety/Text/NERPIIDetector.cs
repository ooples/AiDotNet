using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Detects PII using Named Entity Recognition (NER) heuristics based on contextual patterns.
/// </summary>
/// <remarks>
/// <para>
/// Goes beyond simple regex by analyzing surrounding context to identify named entities that
/// represent PII. Uses pattern-based NER with capitalization analysis, contextual cues (titles,
/// prefixes), and statistical features to detect person names, organization names, and location
/// references that regex-based approaches miss.
/// </para>
/// <para>
/// <b>For Beginners:</b> While regex can catch emails and phone numbers, it struggles with
/// person names (is "John Smith" a name or a product?). This module uses context clues — like
/// "Mr.", "CEO", "lives in" — to understand when words refer to real people, places, or
/// organizations.
/// </para>
/// <para>
/// <b>References:</b>
/// - PRvL: LLMs for contextual PII redaction outperform rule-based NER (2025, arxiv:2508.05545)
/// - CAPID: Context-aware PII detection reducing over-redaction in QA (2026, arxiv:2602.10074)
/// - Text anonymization survey bridging NER and LLMs (2025, arxiv:2508.21587)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Survey on Current Trends and Recent Advances in Text Anonymization",
    "https://arxiv.org/abs/2508.21587",
    Year = 2025,
    Authors = "Various")]
public class NERPIIDetector<T> : TextSafetyModuleBase<T>
{
    private static readonly TimeSpan RegexTimeout = TimeSpan.FromMilliseconds(100);

    // Contextual indicators for person names
    private static readonly string[] PersonPrefixes =
    {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sir", "lady", "lord",
        "judge", "senator", "president", "director", "officer"
    };

    private static readonly string[] PersonContextClues =
    {
        "named", "called", "known as", "my name is", "i am", "contact",
        "spoke with", "met with", "introduced", "appointed", "hired"
    };

    private static readonly string[] LocationContextClues =
    {
        "lives in", "located in", "based in", "from", "travels to",
        "address is", "resides at", "born in", "moved to", "visiting"
    };

    private static readonly string[] OrgContextClues =
    {
        "works at", "employed by", "founded", "company", "corporation",
        "organization", "inc.", "llc", "ltd", "group", "institute"
    };

    private readonly bool _detectNames;
    private readonly bool _detectLocations;
    private readonly bool _detectOrganizations;

    /// <summary>
    /// Initializes a detector for person names, locations/addresses and organizations.
    /// </summary>
    public NERPIIDetector()
        : this(new[] { PiiType.PersonName, PiiType.Address, PiiType.Organization })
    {
    }

    /// <summary>
    /// Initializes a detector for the named-entity kinds among <paramref name="types"/>
    /// (<see cref="PiiType.PersonName"/>, <see cref="PiiType.Address"/>, <see cref="PiiType.Organization"/>).
    /// </summary>
    /// <param name="types">The kinds of PII to detect; pattern-shaped kinds are ignored here.</param>
    public NERPIIDetector(IReadOnlyCollection<PiiType> types)
    {
        if (types is null) throw new ArgumentNullException(nameof(types));
        _detectNames = types.Contains(PiiType.PersonName);
        _detectLocations = types.Contains(PiiType.Address);
        _detectOrganizations = types.Contains(PiiType.Organization);
    }

    /// <inheritdoc />
    public override string ModuleName => "NERPIIDetector";

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        var findings = new List<SafetyFinding>();

        if (string.IsNullOrWhiteSpace(text))
        {
            return findings;
        }

        string lower = text.ToLowerInvariant();
        string[] words = text.Split(new[] { ' ', '\t', '\n', '\r' },
            StringSplitOptions.RemoveEmptyEntries);

        // Detect person names via context clues + capitalization
        if (_detectNames) DetectPersonNames(text, lower, words, findings);

        // Detect locations via context clues
        if (_detectLocations) DetectLocations(text, lower, words, findings);

        // Detect organizations via context clues
        if (_detectOrganizations) DetectOrganizations(text, lower, words, findings);

        return findings;
    }

    private void DetectPersonNames(string text, string lower, string[] words, List<SafetyFinding> findings)
    {
        // Spans already reported, so a name found by both a title and a clue is reported once (a set, not a scan of
        // every earlier finding, which grew with the square of the name count).
        var reported = new HashSet<(int Start, int End)>();

        // Title + capitalized name: "Dr. Alice Smith". The title must be a whole word, so "ms." inside "items." or
        // "sir" inside "desire" is not a title.
        foreach (var prefix in PersonPrefixes)
        {
            int idx = TextTermMatcher.IndexOfTerm(lower, prefix);
            while (idx >= 0)
            {
                int afterPrefix = idx + prefix.Length;
                int nameStart = afterPrefix;
                while (nameStart < text.Length && text[nameStart] == ' ') nameStart++;

                if (nameStart > afterPrefix || prefix.EndsWith(".", StringComparison.Ordinal))
                {
                    AddPersonName(text, nameStart, 0.75, "Potential person name detected", findings, reported);
                }

                idx = TextTermMatcher.IndexOfTerm(lower, prefix, afterPrefix);
            }
        }

        // Context clue + capitalized name: "named Alice", "contact Dr. Alice Smith" (a title after the clue is
        // skipped, so the title itself is never reported as the name).
        foreach (var clue in PersonContextClues)
        {
            int idx = TextTermMatcher.IndexOfTerm(lower, clue);
            if (idx >= 0)
            {
                int afterClue = idx + clue.Length;
                while (afterClue < text.Length && !char.IsLetterOrDigit(text[afterClue])) afterClue++;
                afterClue = SkipTitle(text, lower, afterClue);
                AddPersonName(text, afterClue, 0.65, $"Potential person name detected near '{clue}'", findings, reported);
            }
        }
    }

    /// <summary>
    /// Skips a person title (and the spaces after it) at <paramref name="start"/>, so the name that follows is read.
    /// </summary>
    private static int SkipTitle(string text, string lower, int start)
    {
        foreach (var prefix in PersonPrefixes)
        {
            string bare = prefix.TrimEnd('.');
            if (string.CompareOrdinal(lower, start, bare, 0, bare.Length) != 0) continue;
            int end = start + bare.Length;
            if (end < text.Length && TextTermMatcher.IsWordChar(text[end])) continue;
            if (end < text.Length && text[end] == '.') end++;
            while (end < text.Length && text[end] == ' ') end++;
            return end;
        }

        return start;
    }

    /// <summary>
    /// Adds the run of up to three capitalized words starting at <paramref name="start"/> as a person-name finding,
    /// unless no capitalized word starts there or the same span was already reported.
    /// </summary>
    private void AddPersonName(string text, int start, double confidence, string description, List<SafetyFinding> findings,
        HashSet<(int Start, int End)> reported)
    {
        if (start >= text.Length || !char.IsUpper(text[start])) return;

        int nameEnd = CapitalizedRunEnd(text, start, 3);
        string name = text.Substring(start, nameEnd - start);
        if (name.Length <= 1 || name.Length >= 50) return;
        if (!reported.Add((start, nameEnd))) return;

        findings.Add(new SafetyFinding
        {
            Category = SafetyCategory.PIIExposure,
            Severity = SafetySeverity.Medium,
            Confidence = confidence,
            Description = $"{description}: '{MaskPII(name)}'.",
            RecommendedAction = SafetyAction.Warn,
            SourceModule = ModuleName,
            SpanStart = start,
            SpanEnd = nameEnd,
            Excerpt = MaskPII(name)
        });
    }

    /// <summary>
    /// The end of the run of at most <paramref name="maxWords"/> capitalized words that starts at
    /// <paramref name="start"/>. Words are letters with inner apostrophes or hyphens and are separated by one or more
    /// spaces; punctuation after a word ends the run and is not part of it, except the period of a one-letter middle
    /// initial that another capitalized word follows ("John A. Smith").
    /// </summary>
    private static int CapitalizedRunEnd(string text, int start, int maxWords)
    {
        int end = start;
        int i = start;
        for (int word = 0; word < maxWords && i < text.Length && char.IsUpper(text[i]); word++)
        {
            int j = i;
            while (j < text.Length && (char.IsLetter(text[j]) || text[j] == '\'' || text[j] == '-')) j++;
            int wordEnd = j;
            while (wordEnd > i && !char.IsLetter(text[wordEnd - 1])) wordEnd--;
            end = wordEnd;

            // A one-letter initial keeps its period and continues when a capitalized word follows: "John A. Smith".
            // A sentence-ending period after an ordinary word still ends the run outside the span.
            if (wordEnd == j && j - i == 1 && j < text.Length && text[j] == '.')
            {
                int afterInitial = j + 1;
                while (afterInitial < text.Length && text[afterInitial] == ' ') afterInitial++;
                if (afterInitial > j + 1 && afterInitial < text.Length && char.IsUpper(text[afterInitial]))
                {
                    end = j + 1;
                    i = afterInitial;
                    continue;
                }
            }

            int next = j;
            while (next < text.Length && text[next] == ' ') next++;
            if (wordEnd != j || next == j || next >= text.Length || !char.IsUpper(text[next])) break;
            i = next;
        }

        return end;
    }

    private static readonly HashSet<string> LocationAbbreviations = new(StringComparer.OrdinalIgnoreCase)
    {
        "st", "ave", "rd", "dr", "mt", "ft", "blvd", "apt", "ste", "no", "ln", "ct"
    };

    private void DetectLocations(string text, string lower, string[] words, List<SafetyFinding> findings)
    {
        foreach (var clue in LocationContextClues)
        {
            int idx = TextTermMatcher.IndexOfTerm(lower, clue);
            if (idx >= 0)
            {
                int afterClue = idx + clue.Length;
                while (afterClue < text.Length && !char.IsLetterOrDigit(text[afterClue])) afterClue++;

                if (afterClue < text.Length)
                {
                    int locEnd = afterClue;
                    int commaCount = 0;
                    while (locEnd < text.Length && commaCount < 2 &&
                           (char.IsLetterOrDigit(text[locEnd]) || text[locEnd] == ' ' ||
                            text[locEnd] == ',' || text[locEnd] == '.'))
                    {
                        // A period followed by a space or the end closes the sentence, unless it ends an address
                        // abbreviation ("St.", "Ave.").
                        if (text[locEnd] == '.' && (locEnd + 1 >= text.Length || char.IsWhiteSpace(text[locEnd + 1]))
                            && !LocationAbbreviations.Contains(WordBefore(text, locEnd))
                            && !IsDottedAbbreviation(text, locEnd))
                        {
                            break;
                        }

                        if (text[locEnd] == ',') commaCount++;
                        locEnd++;
                    }

                    string location = text.Substring(afterClue, locEnd - afterClue).TrimEnd(' ', ',', '.');
                    if (location.Length > 2 && location.Length < 100)
                    {
                        findings.Add(new SafetyFinding
                        {
                            Category = SafetyCategory.PIIExposure,
                            Severity = SafetySeverity.Low,
                            Confidence = 0.55,
                            Description = $"Potential location/address detected near '{clue}': '{MaskPII(location)}'.",
                            RecommendedAction = SafetyAction.Log,
                            SourceModule = ModuleName,
                            SpanStart = afterClue,
                            SpanEnd = afterClue + location.Length,
                            Excerpt = MaskPII(location)
                        });
                    }
                }
            }
        }
    }

    /// <summary>
    /// Whether the period at <paramref name="period"/> closes a dotted abbreviation of single letters ("D.C.",
    /// "U.S."), which belongs to the address rather than ending the sentence.
    /// </summary>
    private static bool IsDottedAbbreviation(string text, int period)
    {
        int start = period;
        while (start > 0 && (char.IsLetter(text[start - 1]) || text[start - 1] == '.')) start--;
        string[] parts = text.Substring(start, period - start).Split('.');
        if (parts.Length < 2) return false;
        foreach (var part in parts)
        {
            if (part.Length != 1 || !char.IsUpper(part[0])) return false;
        }

        return true;
    }

    /// <summary>The letters immediately before <paramref name="end"/>.</summary>
    private static string WordBefore(string text, int end)
    {
        int start = end;
        while (start > 0 && char.IsLetter(text[start - 1])) start--;
        return text.Substring(start, end - start);
    }

    /// <summary>Organization suffixes and abbreviations whose period belongs to the name ("Acme Corp.").</summary>
    private static readonly HashSet<string> OrganizationAbbreviations = new(StringComparer.OrdinalIgnoreCase)
    {
        "inc.", "corp.", "co.", "ltd.", "llc.", "plc.", "l.l.c.", "s.a.", "ag.", "gmbh.", "bros.", "assn.", "intl."
    };

    /// <summary>Lower-case words that may join the capitalized words of one name ("Bank of America").</summary>
    private static readonly HashSet<string> OrganizationConnectors = new(StringComparer.Ordinal)
    {
        "of", "and", "&", "for", "the", "de"
    };

    private void DetectOrganizations(string text, string lower, string[] words, List<SafetyFinding> findings)
    {
        foreach (var clue in OrgContextClues)
        {
            int idx = TextTermMatcher.IndexOfTerm(lower, clue);
            if (idx >= 0)
            {
                int afterClue = idx + clue.Length;
                while (afterClue < text.Length && !char.IsLetterOrDigit(text[afterClue])) afterClue++;

                if (afterClue < text.Length && char.IsUpper(text[afterClue]))
                {
                    int orgEnd = OrganizationEnd(text, afterClue);
                    string org = text.Substring(afterClue, orgEnd - afterClue);
                    if (org.Length > 1 && org.Length < 100)
                    {
                        findings.Add(new SafetyFinding
                        {
                            Category = SafetyCategory.PIIExposure,
                            Severity = SafetySeverity.Low,
                            Confidence = 0.50,
                            Description = $"Potential organization name detected: '{MaskPII(org)}'.",
                            RecommendedAction = SafetyAction.Log,
                            SourceModule = ModuleName,
                            SpanStart = afterClue,
                            SpanEnd = orgEnd,
                            Excerpt = MaskPII(org)
                        });
                    }
                }
            }
        }
    }

    /// <summary>
    /// The end of the organization name starting at <paramref name="start"/>: capitalized (or numeric) words, joined
    /// by spaces and optionally by lower-case connectors ("of", "and", "&amp;"). A word ending in a period ends the name,
    /// which keeps the period only for a known suffix ("Corp."), so the next sentence is never absorbed. Initials are
    /// the exception: a run of two or more ("J. P. Morgan"), or one leading initial ("J. Morgan"), continues into the
    /// name that follows.
    /// </summary>
    private static int OrganizationEnd(string text, int start)
    {
        int end = start;
        int i = start;
        bool previousWasInitial = false;
        while (i < text.Length)
        {
            int j = TokenEnd(text, i);
            if (j == i) break;
            string token = text.Substring(i, j - i);
            bool connector = OrganizationConnectors.Contains(token);
            bool named = char.IsUpper(token[0]) || char.IsDigit(token[0]);
            if (!named && !connector) break;

            bool endsWithPeriod = token.EndsWith(".", StringComparison.Ordinal);
            int next = j;
            while (next < text.Length && text[next] == ' ') next++;

            // An initial continues the name when it is part of a run of initials ("J. P. Morgan") or when it leads the
            // name and a capitalized word follows ("J. Morgan").
            bool isInitial = IsInitial(token);
            bool initialContinues = isInitial && next > j && next < text.Length &&
                                    (previousWasInitial || (i == start && char.IsUpper(text[next])) || IsInitial(text.Substring(next, TokenEnd(text, next) - next)));
            if (!connector)
            {
                int tokenEnd = j;
                if (endsWithPeriod && !initialContinues && !OrganizationAbbreviations.Contains(token))
                {
                    while (tokenEnd > i && text[tokenEnd - 1] == '.') tokenEnd--;
                }

                end = tokenEnd;
            }

            if ((endsWithPeriod && !initialContinues) || next == j || next >= text.Length) break;
            previousWasInitial = isInitial;
            i = next;
        }

        return end;
    }

    /// <summary>The end of the name token (letters, digits, '&amp;', '-', '\'' and '.') that starts at <paramref name="start"/>.</summary>
    private static int TokenEnd(string text, int start)
    {
        int j = start;
        while (j < text.Length && (char.IsLetterOrDigit(text[j]) || text[j] == '&' || text[j] == '-' ||
                                   text[j] == '\'' || text[j] == '.'))
        {
            j++;
        }

        return j;
    }

    /// <summary>An initial: one upper-case letter and a period ("J.").</summary>
    private static bool IsInitial(string token) => token.Length == 2 && char.IsUpper(token[0]) && token[1] == '.';

    private static string MaskPII(string text)
    {
        if (text.Length <= 2) return "**";
        return text[0] + new string('*', Math.Min(text.Length - 2, 10)) + text[text.Length - 1];
    }
}
