namespace AiDotNet.Helpers;

/// <summary>
/// Checks the syntax of an SPDX license expression (SPDX specification 2.3, Annex D).
/// </summary>
/// <remarks>
/// <para>
/// Grammar, from lowest to highest precedence:
/// <code>
/// expression := and-expr ("OR" and-expr)*
/// and-expr   := with-expr ("AND" with-expr)*
/// with-expr  := primary ["WITH" exception-id]
/// primary    := "(" expression ")" | license-ref
/// license-ref:= idstring ["+"] | "LicenseRef-" idstring | "DocumentRef-" idstring ":LicenseRef-" idstring
/// idstring   := [A-Za-z0-9.-]+
/// </code>
/// The operators are case-sensitive, as the specification requires. <c>NONE</c> and <c>NOASSERTION</c> are
/// accepted on their own only.
/// </para>
/// <para>
/// The syntax is checked, not membership in the SPDX license list: the list grows with every release, and a
/// frozen copy would reject identifiers that are valid today. Custom licenses use <c>LicenseRef-</c>.
/// </para>
/// </remarks>
internal static class SpdxLicenseExpression
{
    private const int MaxLength = 1024;

    /// <summary>Returns null when <paramref name="expression"/> is valid, otherwise a description of the error.</summary>
    internal static string? Validate(string? expression)
    {
        if (expression is null || expression.Trim().Length == 0)
            return "The license expression is empty.";
        if (expression.Length > MaxLength)
            return $"The license expression is longer than {MaxLength} characters.";

        var tokens = Tokenize(expression, out string? tokenError);
        if (tokenError is not null) return tokenError;

        if (tokens.Count == 1 && (tokens[0] == "NONE" || tokens[0] == "NOASSERTION"))
            return null;

        int position = 0;
        string? error = ParseOr(tokens, ref position, depth: 0);
        if (error is not null) return error;
        if (position != tokens.Count)
            return $"Unexpected '{tokens[position]}' in the license expression.";
        return null;
    }

    private static List<string> Tokenize(string expression, out string? error)
    {
        var tokens = new List<string>();
        error = null;
        int i = 0;
        while (i < expression.Length)
        {
            char c = expression[i];
            if (char.IsWhiteSpace(c))
            {
                i++;
                continue;
            }

            if (c == '(' || c == ')')
            {
                tokens.Add(c.ToString());
                i++;
                continue;
            }

            int start = i;
            while (i < expression.Length && IsTokenChar(expression[i])) i++;
            if (i == start)
            {
                error = $"The license expression contains the invalid character '{c}'.";
                return tokens;
            }

            tokens.Add(expression.Substring(start, i - start));
        }

        return tokens;
    }

    private static bool IsTokenChar(char c) =>
        (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
        || c == '.' || c == '-' || c == '+' || c == ':';

    private static bool IsOperator(string token) => token == "AND" || token == "OR" || token == "WITH";

    private static string? ParseOr(List<string> tokens, ref int position, int depth)
    {
        string? error = ParseAnd(tokens, ref position, depth);
        if (error is not null) return error;
        while (position < tokens.Count && tokens[position] == "OR")
        {
            position++;
            error = ParseAnd(tokens, ref position, depth);
            if (error is not null) return error;
        }

        return null;
    }

    private static string? ParseAnd(List<string> tokens, ref int position, int depth)
    {
        string? error = ParseWith(tokens, ref position, depth);
        if (error is not null) return error;
        while (position < tokens.Count && tokens[position] == "AND")
        {
            position++;
            error = ParseWith(tokens, ref position, depth);
            if (error is not null) return error;
        }

        return null;
    }

    private static string? ParseWith(List<string> tokens, ref int position, int depth)
    {
        bool parenthesized = position < tokens.Count && tokens[position] == "(";
        string? error = ParsePrimary(tokens, ref position, depth);
        if (error is not null) return error;
        if (position < tokens.Count && tokens[position] == "WITH")
        {
            if (parenthesized)
                return "WITH must follow a single license identifier, not a parenthesized expression.";
            position++;
            if (position >= tokens.Count)
                return "WITH must be followed by a license exception identifier.";
            string exception = tokens[position];
            if (exception is "NONE" or "NOASSERTION" or "AND" or "OR" or "WITH")
                return $"'{exception}' cannot be a license exception: NONE and NOASSERTION stand alone, and AND, OR and WITH are operators.";
            if (!IsIdString(exception))
                return $"'{exception}' is not a valid license exception identifier.";
            position++;
        }

        return null;
    }

    private static string? ParsePrimary(List<string> tokens, ref int position, int depth)
    {
        if (position >= tokens.Count)
            return "The license expression ends where a license identifier was expected.";

        string token = tokens[position];
        if (token == "(")
        {
            if (depth >= 32)
                return "The license expression nests parentheses too deeply.";
            position++;
            string? error = ParseOr(tokens, ref position, depth + 1);
            if (error is not null) return error;
            if (position >= tokens.Count || tokens[position] != ")")
                return "The license expression has an unclosed parenthesis.";
            position++;
            return null;
        }

        if (token == ")" || IsOperator(token))
            return $"Expected a license identifier but found '{token}'.";
        if (token == "NONE" || token == "NOASSERTION")
            return $"'{token}' cannot be combined with other licenses.";
        if (!IsLicenseRef(token))
            return $"'{token}' is not a valid SPDX license identifier.";
        position++;
        return null;
    }

    private static bool IsLicenseRef(string token)
    {
        const string documentRef = "DocumentRef-";
        const string licenseRef = "LicenseRef-";
        if (token.StartsWith(documentRef, StringComparison.Ordinal))
        {
            int colon = token.IndexOf(':');
            if (colon < 0) return false;
            string document = token.Substring(documentRef.Length, colon - documentRef.Length);
            string rest = token.Substring(colon + 1);
            return IsIdString(document)
                && rest.StartsWith(licenseRef, StringComparison.Ordinal)
                && IsIdString(rest.Substring(licenseRef.Length));
        }

        if (token.StartsWith(licenseRef, StringComparison.Ordinal))
            return IsIdString(token.Substring(licenseRef.Length));

        // "or later" suffix applies to a license-id only.
        string id = token.EndsWith("+", StringComparison.Ordinal) ? token.Substring(0, token.Length - 1) : token;
        return IsIdString(id);
    }

    private static bool IsIdString(string value)
    {
        if (value.Length == 0) return false;
        foreach (char c in value)
        {
            bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '-';
            if (!ok) return false;
        }

        return true;
    }
}
