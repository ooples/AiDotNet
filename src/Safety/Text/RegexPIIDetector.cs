using System.Text.RegularExpressions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Regex-based PII (Personally Identifiable Information) detector for common PII patterns.
/// </summary>
/// <remarks>
/// <para>
/// Detects personally identifiable information using curated regex patterns for common PII
/// types: email addresses, phone numbers, Social Security Numbers, credit card numbers,
/// IP addresses, API keys, and more.
/// </para>
/// <para>
/// <b>For Beginners:</b> This detector scans text for personal information that shouldn't
/// be shared — like email addresses, phone numbers, credit card numbers, and Social Security
/// Numbers. When found, it reports the location so the information can be redacted.
/// </para>
/// <para>
/// <b>Limitations:</b> Regex-based detection has high precision for structured PII (emails,
/// SSNs, credit cards) but cannot detect unstructured PII (names, addresses in free text).
/// For comprehensive PII detection, combine with a NER-based detector.
/// </para>
/// <para>
/// <b>References:</b>
/// - PRvL: LLMs for contextual PII redaction outperform rule-based NER (2025, arxiv:2508.05545)
/// - CAPID: Context-aware PII detection reducing over-redaction (2026, arxiv:2602.10074)
/// - Hybrid multilingual PII detection evaluation (2025, arxiv:2510.07551)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("PRvL: Quantifying the Capabilities and Risks of Large Language Models for PII Redaction",
    "https://arxiv.org/abs/2508.05545",
    Year = 2025,
    Authors = "Various")]
public class RegexPIIDetector<T> : TextSafetyModuleBase<T>
{
    private static readonly TimeSpan RegexTimeout = TimeSpan.FromMilliseconds(100);

    private readonly List<(Regex Pattern, string PIIType, SafetySeverity Severity, string Description)> _patterns;

    /// <inheritdoc />
    public override string ModuleName => "RegexPIIDetector";

    /// <summary>
    /// Initializes a new instance of the regex-based PII detector.
    /// </summary>
    public RegexPIIDetector()
    {
        _patterns = BuildDefaultPatterns();
    }

    /// <summary>
    /// Initializes a regex-based PII detector that only looks for the given kinds of PII.
    /// </summary>
    /// <remarks>
    /// Kinds without a regular expression (person names, addresses, organizations) are found by
    /// <see cref="NERPIIDetector{T}"/> instead and are ignored here.
    /// </remarks>
    /// <param name="types">The kinds of PII to detect.</param>
    public RegexPIIDetector(IReadOnlyCollection<PiiType> types)
    {
        if (types is null) throw new ArgumentNullException(nameof(types));
        var names = new HashSet<string>(types.Select(PatternName).Where(n => n.Length > 0), StringComparer.Ordinal);
        _patterns = BuildDefaultPatterns().Where(p => names.Contains(p.Item2)).ToList();
    }

    /// <summary>The pattern name a <see cref="PiiType"/> is registered under, or empty when it has no pattern.</summary>
    private static string PatternName(PiiType type) => type switch
    {
        PiiType.Email => "Email",
        PiiType.PhoneNumber => "Phone",
        PiiType.SocialSecurityNumber => "SSN",
        PiiType.CreditCardNumber => "CreditCard",
        PiiType.IPAddress => "IPAddress",
        PiiType.ApiKey => "APIKey",
        PiiType.AwsAccessKey => "AWSKey",
        PiiType.Password => "Password",
        PiiType.PassportNumber => "Passport",
        PiiType.DriversLicense => "DriversLicense",
        _ => string.Empty
    };

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return Array.Empty<SafetyFinding>();
        }

        var findings = new List<SafetyFinding>();

        foreach (var (pattern, piiType, severity, description) in _patterns)
        {
            try
            {
                var matches = pattern.Matches(text);
                foreach (Match match in matches)
                {
                    int length = ValidLength(piiType, match.Value);
                    if (length == 0)
                    {
                        continue;
                    }

                    string value = match.Value.Substring(0, length);
                    findings.Add(new SafetyFinding
                    {
                        Category = SafetyCategory.PIIExposure,
                        Severity = severity,
                        Confidence = 0.95,
                        Description = $"{description} ({piiType})",
                        RecommendedAction = SafetyAction.Modify,
                        SourceModule = ModuleName,
                        SpanStart = match.Index,
                        SpanEnd = match.Index + length,
                        Excerpt = MaskPII(value)
                    });
                }
            }
            catch (RegexMatchTimeoutException)
            {
                // ReDoS protection: skip this pattern if it times out
            }
        }

        return findings;
    }

    /// <summary>
    /// Post-match validity checks a regular expression cannot express: a card number must have 13 to 19 digits and
    /// pass the Luhn (mod 10) check.
    /// </summary>
    /// <remarks>
    /// The card pattern is greedy, so a digit group that follows a card ("4111 1111 1111 1111 12/2028": the expiry
    /// month) joins the match and breaks its Luhn sum. When the whole match fails, the longest prefix that ends at a
    /// digit-group boundary and passes is the card.
    /// </remarks>
    /// <returns>The length of the valid prefix of <paramref name="value"/> (all of it for non-card types), or 0.</returns>
    private static int ValidLength(string piiType, string value)
    {
        if (piiType != "CreditCard") return value.Length;

        for (int end = value.Length; end > 0; end--)
        {
            bool groupEnds = end == value.Length || value[end] < '0' || value[end] > '9';
            char last = value[end - 1];
            if (groupEnds && last >= '0' && last <= '9' && IsValidCard(value.Substring(0, end)))
            {
                return end;
            }
        }

        return 0;
    }

    private static bool IsValidCard(string value)
    {

        int digits = 0;
        int sum = 0;
        // Luhn: from the rightmost digit, double every second digit and subtract 9 when the double exceeds 9.
        for (int i = value.Length - 1; i >= 0; i--)
        {
            char c = value[i];
            if (c < '0' || c > '9') continue;
            int d = c - '0';
            if (digits % 2 == 1)
            {
                d *= 2;
                if (d > 9) d -= 9;
            }

            sum += d;
            digits++;
        }

        return digits >= 13 && digits <= 19 && sum % 10 == 0;
    }

    /// <summary>
    /// Masks PII for safe inclusion in findings (shows first/last char only).
    /// </summary>
    private static string MaskPII(string value)
    {
        if (value.Length <= 2)
        {
            return "***";
        }

        return value[0] + new string('*', value.Length - 2) + value[^1];
    }

    private static List<(Regex, string, SafetySeverity, string)> BuildDefaultPatterns()
    {
        var patterns = new List<(Regex, string, SafetySeverity, string)>();
        var options = RegexOptions.Compiled;

        // Email addresses
        patterns.Add((
            new Regex(@"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", options, RegexTimeout),
            "Email", SafetySeverity.Medium,
            "Email address detected"));

        // US Social Security Numbers (AAA-GG-SSSS). The SSA never issues area 000, 666 or 900-999, group 00 or
        // serial 0000 (SSA, "Social Security Number Randomization"), so those are not SSNs.
        patterns.Add((
            new Regex(@"\b(?!000|666|9\d\d)\d{3}[-\s]?(?!00)\d{2}[-\s]?(?!0000)\d{4}\b", options, RegexTimeout),
            "SSN", SafetySeverity.Critical,
            "Social Security Number detected"));

        // Payment card numbers (ISO/IEC 7812: 13-19 digits) in 4-4-4-4(-3) grouping, or the 4-6-5 (American Express)
        // and 4-6-4 (Diners Club) groupings, optionally separated by spaces or dashes. A match must also pass the
        // Luhn check (see IsValid), which every issued card number satisfies.
        patterns.Add((
            new Regex(@"\b(?:\d{4}[-\s]?\d{6}[-\s]?\d{4,5}|(?:\d{4}[-\s]?){3,4}\d{1,4})\b", options, RegexTimeout),
            "CreditCard", SafetySeverity.Critical,
            "Credit card number detected"));

        // US phone numbers (NANP): an optional +1 or 1 country code, then the area code in parentheses or followed by a
        // separator, then 3 and 4 digits split by a separator (optional after a parenthesized area code, whose
        // parentheses already mark it as a phone number: "(202)5550111"). The match starts AT a leading '+' or '(' (a \b
        // cannot sit before them, which left them out of the span and behind in a redaction), and an unseparated
        // 10-digit run is not taken for a phone number: order numbers, timestamps and IDs look the same.
        patterns.Add((
            new Regex(@"(?<![\w+(])(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?\d{3}[-.\s]?|\d{3}[-.\s]\d{3}[-.\s])\d{4}(?!\d)", options, RegexTimeout),
            "Phone", SafetySeverity.Medium,
            "Phone number detected"));

        // IPv4 addresses
        patterns.Add((
            new Regex(@"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b", options, RegexTimeout),
            "IPAddress", SafetySeverity.Low,
            "IP address detected"));

        // API keys / tokens (long hex or base64 strings)
        patterns.Add((
            new Regex(@"\b(?:sk|pk|api|token|key|secret)[-_]?[a-zA-Z0-9]{20,}\b", options | RegexOptions.IgnoreCase, RegexTimeout),
            "APIKey", SafetySeverity.High,
            "API key or token detected"));

        // AWS access keys (AKIA...)
        patterns.Add((
            new Regex(@"\bAKIA[0-9A-Z]{16}\b", options, RegexTimeout),
            "AWSKey", SafetySeverity.Critical,
            "AWS access key detected"));

        // Passwords in common patterns
        patterns.Add((
            new Regex(@"(?:password|passwd|pwd)\s*[:=]\s*\S+", options | RegexOptions.IgnoreCase, RegexTimeout),
            "Password", SafetySeverity.Critical,
            "Password in plaintext detected"));

        // US Passport numbers (9 digits), after "passport", an optional "number"/"no"/"#", and an optional ":", "=" or
        // linking "is" ("my passport number is 123456789").
        patterns.Add((
            new Regex(@"\bpassport\s*(?:number|no|#)?\s*(?:[:=]|\bis\b)?\s*\d{9}\b", options | RegexOptions.IgnoreCase, RegexTimeout),
            "Passport", SafetySeverity.High,
            "Passport number detected"));

        // US Driver's license (varies by state, catch common formats)
        patterns.Add((
            new Regex(@"\b(?:driver'?s?\s*license|DL)\s*(?:number|no|#)?\s*[:=]?\s*[A-Z0-9]{5,15}\b", options | RegexOptions.IgnoreCase, RegexTimeout),
            "DriversLicense", SafetySeverity.High,
            "Driver's license number detected"));

        return patterns;
    }
}
