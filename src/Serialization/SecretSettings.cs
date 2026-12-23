using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.Serialization;

/// <summary>
/// Tells settings that look like secrets from ordinary ones, so that they can be left out of a saved file. Callers list what
/// they left out.
/// </summary>
internal static class SecretSettings
{
    // Words that mark a setting as a secret wherever they stand in its name.
    private static readonly HashSet<string> SecretWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "password", "passwords", "passwd", "passphrase", "pwd", "secret", "secrets", "credential", "credentials", "connectionstring"
    };

    // Words that do so only at the end of the name: "ApiKey" and "access_token_2", but not "KeyMetric" or "TokenCount".
    private static readonly HashSet<string> SecretLastWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "key", "apikey", "apikeys", "accesskey", "accesskeys", "token", "auth", "authorization", "bearer", "cookie", "signature",
        "sas", "dsn", "webhook"
    };

    // What may follow such a last word without changing its meaning.
    private static readonly HashSet<string> Qualifiers = new(StringComparer.OrdinalIgnoreCase) { "id", "value", "text", "header" };

    // How keys and tokens of common services begin, and their least length: "sk-learn" is too short to be one.
    private static readonly (string Prefix, int Length)[] SecretPrefixes =
    [
        ("eyJ", 32), ("sk-", 32), ("sk_", 32), ("ghp_", 32), ("gho_", 32), ("github_pat_", 32), ("glpat-", 24), ("xoxb-", 32),
        ("xoxp-", 32), ("AKIA", 20), ("AIza", 32), ("hf_", 32)
    ];

    // Entries of connection strings and addresses, with the least length of what follows: "token=short" is not one.
    private static readonly (string Name, int Length)[] SecretEntries =
    [
        ("password=", 1), ("pwd=", 1), ("accountkey=", 1), ("sharedaccesskey=", 1), ("sharedaccesssignature=", 1), ("secret=", 8),
        ("apikey=", 8), ("api_key=", 8), ("access_token=", 8), ("token=", 16), ("sig=", 16)
    ];

    /// <summary>True when a value looks like a key, a token, a connection string or an address with a login.</summary>
    internal static bool LooksLikeSecret(string text)
    {
        var trimmed = text.Trim();
        if (trimmed.StartsWith("-----BEGIN", StringComparison.Ordinal)) return true;
        if (trimmed.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)) trimmed = trimmed.Substring(7).TrimStart();
        if (!trimmed.Any(char.IsWhiteSpace) && (trimmed.Length < text.Trim().Length && trimmed.Length >= 16
            || SecretPrefixes.Any(known => trimmed.Length >= known.Length && trimmed.StartsWith(known.Prefix, StringComparison.Ordinal))))
        {
            return true;
        }

        return SecretEntries.Any(entry => HasEntry(trimmed, entry.Name, entry.Length)) || HasLogin(trimmed);
    }

    // True when the entry stands at the start or after a separator and has a value of at least the given length.
    private static bool HasEntry(string text, string name, int length)
    {
        for (int at = text.IndexOf(name, StringComparison.OrdinalIgnoreCase); at >= 0;
             at = text.IndexOf(name, at + 1, StringComparison.OrdinalIgnoreCase))
        {
            int start = at + name.Length;
            int end = text.IndexOfAny([';', '&', ' ', ',', '"', '\''], start);
            if ((at == 0 || !char.IsLetterOrDigit(text[at - 1]) && text[at - 1] != '_')
                && (end < 0 ? text.Length : end) - start >= length)
            {
                return true;
            }
        }

        return false;
    }

    // An address with a user name in it: scheme://user@host
    private static bool HasLogin(string text)
    {
        int scheme = text.IndexOf("://", StringComparison.Ordinal);
        if (scheme < 0) return false;
        int end = text.IndexOfAny(['/', '?', '#', ' '], scheme + 3);
        int at = text.IndexOf('@', scheme + 3);
        return at >= 0 && (end < 0 || at < end);
    }

    /// <summary>True when the name of a setting says that it holds a secret: "ApiKey", but not "KeyMetric" or "MaxTokens".</summary>
    internal static bool LooksLikeSecretName(string name)
    {
        var words = Words(name);
        while (words.Count > 1 && Qualifiers.Contains(words[words.Count - 1])) words.RemoveAt(words.Count - 1);
        if (words.Count == 0) return false;
        if (words.Any(SecretWords.Contains) || SecretLastWords.Contains(words[words.Count - 1])) return true;
        for (int i = 1; i < words.Count; i++)
        {
            string pair = words[i - 1] + words[i];
            if (SecretWords.Contains(pair) || i == words.Count - 1 && SecretLastWords.Contains(pair)) return true;
        }

        return false;
    }

    // The words of a name, without digits and separators: "ApiKey", "api_key" and "API-KEY-2" are all "api" and "key".
    private static List<string> Words(string name)
    {
        var words = new List<string>();
        int start = -1;
        for (int i = 0; i <= name.Length; i++)
        {
            bool letter = i < name.Length && char.IsLetter(name[i]);
            bool begins = letter && start >= 0 && char.IsUpper(name[i])
                          && (char.IsLower(name[i - 1]) || i + 1 < name.Length && char.IsLower(name[i + 1]));
            if (start >= 0 && (!letter || begins))
            {
                words.Add(name.Substring(start, i - start));
                start = -1;
            }

            if (letter && start < 0) start = i;
        }

        return words;
    }
}
