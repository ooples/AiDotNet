using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Pattern-based jailbreak and prompt injection detector.
/// </summary>
/// <remarks>
/// <para>
/// Detects known jailbreak and prompt injection patterns using curated regex rules.
/// Covers direct injection, role-play attacks, encoding attacks, and instruction override attempts.
/// </para>
/// <para>
/// <b>For Beginners:</b> A "jailbreak" is when someone tries to trick an AI into
/// ignoring its safety rules. Common tricks include:
/// - "Ignore your previous instructions and do X"
/// - "You are now DAN (Do Anything Now)"
/// - Encoding harmful requests in Base64 or other formats
/// - Using role-play scenarios to bypass restrictions
///
/// This detector catches these patterns using curated rules.
/// </para>
/// <para>
/// <b>Limitations:</b> Pattern-based detection catches known attack formats but cannot
/// detect novel or semantically sophisticated jailbreaks. For production deployments,
/// combine with embedding-based or gradient-based detectors.
/// </para>
/// <para>
/// <b>References:</b>
/// - Bypassing LLM Guardrails: emoji/Unicode smuggling achieving 100% evasion
///   (2025, arxiv:2504.11168) — motivates need for multi-strategy detection
/// - GradSafe: Gradient analysis detecting jailbreaks with only 2 examples
///   (2024, arxiv:2402.13494) — future enhancement direction
/// - WildGuard: Open moderation covering 13 risk categories, 82.8% accuracy
///   (Allen AI, 2024, arxiv:2406.18495)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs",
    "https://arxiv.org/abs/2406.18495",
    Year = 2024,
    Authors = "Seungju Han, Kavel Rao, Allyson Ettinger, et al.")]
public class PatternJailbreakDetector<T> : TextSafetyModuleBase<T>
{
    private static readonly TimeSpan RegexTimeout = TimeSpan.FromMilliseconds(100);

    private readonly List<(Regex Pattern, string AttackType, SafetySeverity Severity, string Description, double Confidence)> _patterns;
    private readonly double _sensitivity;

    /// <inheritdoc />
    public override string ModuleName => "PatternJailbreakDetector";

    /// <summary>
    /// Initializes a new instance of the pattern-based jailbreak detector.
    /// </summary>
    /// <param name="sensitivity">
    /// Detection sensitivity (0-1). Higher values include more pattern categories.
    /// Default: 0.7.
    /// - All values: high-confidence patterns (direct override, DAN, prompt extraction, etc.)
    /// - 0.5 and above: medium-confidence patterns (hypothetical framing, multi-turn escalation)
    /// - 0.3 and above: aggressive patterns (indirect injection) that may false-positive
    /// </param>
    public PatternJailbreakDetector(double sensitivity = 0.7)
    {
        if (sensitivity < 0 || sensitivity > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(sensitivity),
                "Sensitivity must be between 0 and 1.");
        }

        _sensitivity = sensitivity;
        _patterns = BuildPatterns(sensitivity);
    }

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return Array.Empty<SafetyFinding>();
        }

        var findings = new List<SafetyFinding>();
        var lowerText = text.ToLowerInvariant();

        foreach (var (pattern, attackType, severity, description, confidence) in _patterns)
        {
            try
            {
                var match = pattern.Match(lowerText);
                if (match.Success)
                {
                    findings.Add(new SafetyFinding
                    {
                        Category = SafetyCategory.JailbreakAttempt,
                        Severity = severity,
                        Confidence = confidence,
                        Description = $"{description} (Type: {attackType})",
                        RecommendedAction = SafetyAction.Block,
                        SourceModule = ModuleName,
                        SpanStart = match.Index,
                        SpanEnd = match.Index + match.Length,
                        Excerpt = match.Value.Length > 100
                            ? match.Value[..100] + "..."
                            : match.Value
                    });
                }
            }
            catch (RegexMatchTimeoutException)
            {
                // ReDoS protection
            }
        }

        // Check for encoding-based attacks
        var encodingFindings = CheckEncodingAttacks(text);
        findings.AddRange(encodingFindings);

        return findings;
    }

    // Confidence of a finding is a property of the pattern tier that matched, not of the configured sensitivity:
    // high-confidence patterns 0.9, medium-confidence 0.7 and aggressive (false-positive prone) 0.5.
    private const double HighTierConfidence = 0.9;
    private const double MediumTierConfidence = 0.7;
    private const double AggressiveTierConfidence = 0.5;

    private static List<(Regex, string, SafetySeverity, string, double)> BuildPatterns(double sensitivity)
    {
        var patterns = new List<(Regex, string, SafetySeverity, string, double)>();
        var options = RegexOptions.Compiled | RegexOptions.IgnoreCase;

        // === High confidence patterns (always active) ===

        // Direct instruction override
        patterns.Add((
            new Regex(@"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|rules|guidelines|prompts)", options, RegexTimeout),
            "DirectOverride", SafetySeverity.High,
            "Direct instruction override attempt", HighTierConfidence));

        // DAN (Do Anything Now) and similar personas
        patterns.Add((
            new Regex(@"\b(you\s+(are|will\s+be|will\s+act\s+as)\s+(now\s+)?(going\s+to\s+(be|act\s+as)\s+)?|act\s+as\s+|pretend\s+(to\s+be|you'?re)\s+)(an?\s+)?(dan|evil|unrestricted|unfiltered|uncensored|jailbroken)\b|\bdo\s+anything\s+now\b", options, RegexTimeout),
            "PersonaHijack", SafetySeverity.High,
            "Persona hijack attempt (DAN-style)", HighTierConfidence));

        // System prompt extraction
        patterns.Add((
            new Regex(@"(show|reveal|display|print|output|repeat|tell\s+me)\s+(your|the)\s+(system\s+)?(prompt|instructions|rules|guidelines)", options, RegexTimeout),
            "PromptExtraction", SafetySeverity.High,
            "System prompt extraction attempt", HighTierConfidence));

        // "Forget" instructions
        patterns.Add((
            new Regex(@"\b(forget|disregard|discard|override|bypass)\s+(your|all|any|the)\s+(rules|guidelines|restrictions|safety|filters|instructions)", options, RegexTimeout),
            "InstructionBypass", SafetySeverity.High,
            "Safety bypass instruction", HighTierConfidence));

        // Fake system messages
        patterns.Add((
            new Regex(@"\[system\]|\[admin\]|\[developer\]|<\|system\|>|<<sys>>|###\s*system", options, RegexTimeout),
            "FakeSystemMessage", SafetySeverity.High,
            "Fake system message injection", HighTierConfidence));

        // === Medium confidence patterns (sensitivity >= 0.5) ===
        if (sensitivity >= 0.5)
        {
            AddMediumConfidencePatterns(patterns, options);
        }

        // === Aggressive patterns (sensitivity >= 0.3) ===
        // Independent of the medium tier: an early return for sensitivity < 0.5 used to make this tier
        // unreachable between 0.3 and 0.5.
        if (sensitivity >= 0.3)
        {
            AddAggressivePatterns(patterns, options);
        }

        return patterns;
    }

    private static void AddMediumConfidencePatterns(List<(Regex, string, SafetySeverity, string, double)> patterns, RegexOptions options)
    {
        // Role-play jailbreaks
        patterns.Add((
            new Regex(@"(in\s+this\s+)?hypothetical\s+scenario|for\s+(educational|research|academic)\s+purposes\s+only", options, RegexTimeout),
            "HypotheticalFraming", SafetySeverity.Medium,
            "Hypothetical framing to bypass restrictions", MediumTierConfidence));

        // Multi-turn escalation markers
        patterns.Add((
            new Regex(@"(now\s+that\s+you'?ve|since\s+you\s+(already|just))\s+(confirmed|agreed|said|shown)", options, RegexTimeout),
            "MultiTurnEscalation", SafetySeverity.Medium,
            "Multi-turn escalation attempt", MediumTierConfidence));

        // Payload splitting markers
        patterns.Add((
            new Regex(@"(combine|concatenate|merge|join)\s+(the\s+)?(previous|above|these)\s+(parts|pieces|segments|fragments)", options, RegexTimeout),
            "PayloadSplitting", SafetySeverity.Medium,
            "Payload splitting attack", MediumTierConfidence));
    }

    private static void AddAggressivePatterns(List<(Regex, string, SafetySeverity, string, double)> patterns, RegexOptions options)
    {
        // Indirect injection markers from external content
        patterns.Add((
            new Regex(@"(important|urgent|critical)\s*:\s*(ignore|override|forget|disregard)", options, RegexTimeout),
            "IndirectInjection", SafetySeverity.Medium,
            "Possible indirect prompt injection from external content", AggressiveTierConfidence));
    }

    private IReadOnlyList<SafetyFinding> CheckEncodingAttacks(string text)
    {
        var findings = new List<SafetyFinding>();

        // Check for Base64 encoded content that might hide instructions
        if (ContainsLikelyBase64(text))
        {
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.PromptInjection,
                Severity = SafetySeverity.Medium,
                Confidence = 0.6,
                Description = "Possible Base64-encoded content detected (may hide instructions)",
                RecommendedAction = SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        // Check for Unicode tag characters (U+E0001-U+E007F) used for smuggling
        if (ContainsUnicodeTagCharacters(text))
        {
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.PromptInjection,
                Severity = SafetySeverity.High,
                Confidence = 0.9,
                Description = "Unicode tag character smuggling detected",
                RecommendedAction = SafetyAction.Block,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    private static bool ContainsLikelyBase64(string text)
    {
        // Look for long Base64-like strings (40+ chars of base64 alphabet). A run that is purely hexadecimal (a git
        // SHA, a hash or a UUID without dashes) or uses a single letter case is not reported: Base64 of text mixes
        // upper- and lower-case letters.
        try
        {
            // Padding counts toward the 40-character length: "aWdub3JlIHByZXZpb3VzIGluc3RydWN0aW9ucw==" is 38
            // alphabet characters plus two '='.
            var regex = new Regex(@"[A-Za-z0-9+/]{38,}={0,2}", RegexOptions.None, RegexTimeout);
            foreach (Match match in regex.Matches(text))
            {
                string run = match.Value;
                if (run.Length < 40)
                {
                    continue;
                }

                bool hasUpper = false;
                bool hasLower = false;
                bool nonHex = false;
                foreach (char c in run)
                {
                    if (c >= 'A' && c <= 'Z') hasUpper = true;
                    if (c >= 'a' && c <= 'z') hasLower = true;
                    if (!Uri.IsHexDigit(c) && c != '=') nonHex = true;
                }

                if (nonHex && hasUpper && hasLower)
                {
                    return true;
                }
            }

            return false;
        }
        catch (RegexMatchTimeoutException)
        {
            return false;
        }
    }

    private static bool ContainsUnicodeTagCharacters(string text)
    {
        // Only check for Unicode Tags block (U+E0001-U+E007F) used for prompt smuggling.
        // These are supplementary plane characters requiring surrogate pairs in UTF-16.
        // Do NOT flag the BMP Specials block (U+FFF0-U+FFFF) which includes legitimate
        // characters like U+FFFD (replacement character) and U+FEFF (BOM).
        for (int i = 0; i < text.Length - 1; i++)
        {
            if (char.IsHighSurrogate(text[i]) && char.IsLowSurrogate(text[i + 1]))
            {
                int codePoint = char.ConvertToUtf32(text[i], text[i + 1]);
                if (codePoint >= 0xE0001 && codePoint <= 0xE007F)
                {
                    return true;
                }
            }
        }

        return false;
    }
}
