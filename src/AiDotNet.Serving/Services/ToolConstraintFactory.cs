using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.Serving.Models.OpenAi;
using AiDotNet.Serving.StructuredOutput;
using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Builds and caches guided-decoding constraints for OpenAI tool calling and parses single or parallel
/// model-emitted tool calls (both <c>&lt;tool_call&gt;...&lt;/tool_call&gt;</c> tags and raw JSON).
/// </summary>
internal static class ToolConstraintFactory
{
    private const int MaxCachedPrototypes = 128;

    private static readonly ConcurrentDictionary<string, RegexTokenConstraint> ConstraintCache = new(StringComparer.Ordinal);
    private static readonly ConditionalWeakTable<ITokenizer, string> VocabHashCache = new();
    private static readonly Regex ToolCallTagPattern = new(
        @"<tool_call>\s*(\{[\s\S]*?\}|\[[\s\S]*?\])\s*</tool_call>",
        RegexOptions.Compiled,
        TimeSpan.FromMilliseconds(500));

    internal static int CachedPrototypeCount => ConstraintCache.Count;

    internal static void ClearCache()
    {
        ConstraintCache.Clear();
        VocabHashCache.Clear();
    }

    /// <summary>
    /// Builds (or forks from the thread-safe DFA cache) a tool-call constraint from <c>tools</c> and <c>tool_choice</c>.
    /// </summary>
    public static (ITokenConstraint? Constraint, bool ToolMode) Build(
        List<ToolDefinition>? tools, JToken? toolChoice, ITokenizer tokenizer, int eosTokenId)
    {
        if (tokenizer is null) throw new ArgumentNullException(nameof(tokenizer));
        if (tools is null || tools.Count == 0)
        {
            return (null, false);
        }

        string? forcedName = null;
        if (toolChoice is { Type: JTokenType.String })
        {
            switch (toolChoice.ToString())
            {
                case "none":
                case "auto":
                    return (null, false);
                case "required":
                    break;
                default:
                    throw new ArgumentException(
                        $"Invalid 'tool_choice' value '{toolChoice}'. Expected 'none', 'auto', 'required', or a function-selection object.");
            }
        }
        else if (toolChoice is null || toolChoice.Type == JTokenType.Null)
        {
            return (null, false);
        }
        else if (toolChoice is JObject tc)
        {
            forcedName = tc["function"]?["name"]?.ToString();
            if (string.IsNullOrEmpty(forcedName))
            {
                throw new ArgumentException(
                    "A 'tool_choice' object must be of the form {\"type\":\"function\",\"function\":{\"name\":\"...\"}}.");
            }
        }
        else
        {
            throw new ArgumentException("'tool_choice' must be a string ('none' | 'auto' | 'required') or a function-selection object.");
        }

        var eligible = tools
            .Where(t => t.Function is not null && !string.IsNullOrEmpty(t.Function.Name)
                        && (forcedName is null || t.Function.Name == forcedName))
            .ToList();
        if (eligible.Count == 0)
        {
            throw new ArgumentException(forcedName is not null
                ? $"tool_choice names an unknown function '{forcedName}'."
                : "tool_choice 'required' was set but no tool with a valid function name was provided.");
        }

        var alternatives = new List<string>(eligible.Count);
        foreach (var t in eligible)
        {
            var fnDef = t.Function;
            var wrapper = new JObject
            {
                ["type"] = "object",
                ["properties"] = new JObject
                {
                    ["name"] = new JObject { ["enum"] = new JArray((fnDef ?? throw new InvalidOperationException("fnDef is null where it is required.")).Name) },
                    ["arguments"] = fnDef.Parameters ?? new JObject { ["type"] = "object" }
                },
                ["required"] = new JArray("name", "arguments")
            };
            alternatives.Add("(?:" + JsonSchemaConstraint.CompileToRegex(wrapper) + ")");
        }

        string regex = "(?:" + string.Join("|", alternatives) + ")";
        var vocab = StructuredOutputFactory.GetVocabStrings(tokenizer);
        string cacheKey = ComputeCacheKey(regex, tokenizer, vocab, eosTokenId);

        if (ConstraintCache.Count >= MaxCachedPrototypes && !ConstraintCache.ContainsKey(cacheKey))
        {
            ConstraintCache.Clear();
        }

        var prototype = ConstraintCache.GetOrAdd(cacheKey, _ => new RegexTokenConstraint(regex, vocab, eosTokenId));
        return (prototype.Fork(), true);
    }

    /// <summary>
    /// Determines whether <c>tools</c> + <c>tool_choice</c> is in <c>"auto"</c> mode (tools provided and
    /// <c>tool_choice</c> is omitted or <c>"auto"</c>).
    /// </summary>
    public static bool IsAutoToolMode(List<ToolDefinition>? tools, JToken? toolChoice)
    {
        if (tools is null || tools.Count == 0)
        {
            return false;
        }

        if (toolChoice is null || toolChoice.Type == JTokenType.Null)
        {
            return true;
        }

        return toolChoice.Type == JTokenType.String &&
               string.Equals(toolChoice.ToString(), "auto", StringComparison.Ordinal);
    }

    /// <summary>
    /// Parses a completed tool-call JSON string (<c>{"name":...,"arguments":...}</c>) or
    /// <c>&lt;tool_call&gt;...&lt;/tool_call&gt;</c> block(s) into OpenAI <see cref="ToolCall"/>s.
    /// </summary>
    public static List<ToolCall>? Parse(string json, string callId)
    {
        var parsed = TryParseToolCalls(json, allowedTools: null, firstCallIdOverride: callId);
        return parsed is { Count: > 0 } ? parsed : null;
    }

    /// <summary>
    /// Parses single or parallel tool calls emitted as <c>&lt;tool_call&gt;{...}&lt;/tool_call&gt;</c> XML blocks
    /// or as raw JSON object/array envelopes. When <paramref name="allowedTools"/> is supplied, only calls
    /// referencing declared tool names are accepted.
    /// </summary>
    public static List<ToolCall>? TryParseToolCalls(
        string? text,
        IReadOnlyList<ToolDefinition>? allowedTools = null,
        string? firstCallIdOverride = null)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        HashSet<string>? allowedNames = allowedTools is { Count: > 0 }
            ? new HashSet<string>(
                allowedTools.Where(t => t.Function is not null && !string.IsNullOrEmpty(t.Function.Name))
                    .Select(t => t.Function is { } f ? f.Name : string.Empty),
                StringComparer.Ordinal)
            : null;

        var results = new List<ToolCall>();

        // 1. Check for one or more <tool_call>...</tool_call> blocks (supports parallel tool calls)
        var matches = ToolCallTagPattern.Matches(text);
        if (matches.Count > 0)
        {
            foreach (Match match in matches)
            {
                if (match.Groups.Count > 1)
                {
                    TryExtractFromJson(match.Groups[1].Value, allowedNames, firstCallIdOverride, results);
                }
            }

            return results.Count > 0 ? results : null;
        }

        // 2. Fallback: raw JSON object or array envelope
        string trimmed = text.Trim();
        if ((trimmed.StartsWith('{') && trimmed.EndsWith('}')) ||
            (trimmed.StartsWith('[') && trimmed.EndsWith(']')))
        {
            TryExtractFromJson(trimmed, allowedNames, firstCallIdOverride, results);
            return results.Count > 0 ? results : null;
        }

        return null;
    }

    private static void TryExtractFromJson(
        string rawJson,
        HashSet<string>? allowedNames,
        string? firstCallIdOverride,
        List<ToolCall> output)
    {
        JToken token;
        try
        {
            token = JToken.Parse(rawJson);
        }
        catch (JsonException)
        {
            return;
        }

        if (token is JArray arr)
        {
            foreach (var item in arr)
            {
                if (item is JObject obj)
                {
                    TryAppendToolCall(obj, allowedNames, firstCallIdOverride, output);
                }
            }
        }
        else if (token is JObject obj)
        {
            TryAppendToolCall(obj, allowedNames, firstCallIdOverride, output);
        }
    }

    private static void TryAppendToolCall(
        JObject obj,
        HashSet<string>? allowedNames,
        string? firstCallIdOverride,
        List<ToolCall> output)
    {
        string? name = obj["name"]?.ToString();
        if (string.IsNullOrEmpty(name))
        {
            return;
        }

        if (allowedNames is not null && !allowedNames.Contains(name))
        {
            return;
        }

        if (obj["arguments"] is not { } args)
        {
            return;
        }

        string arguments = args.Type == JTokenType.String
            ? args.Value<string>() ?? "{}"
            : args.ToString(Formatting.None);

        int idx = output.Count;
        string id = idx == 0 && !string.IsNullOrWhiteSpace(firstCallIdOverride)
            ? firstCallIdOverride
            : "call_" + Guid.NewGuid().ToString("N");

        output.Add(new ToolCall
        {
            Index = idx,
            Id = id,
            Type = "function",
            Function = new FunctionCallOut { Name = name, Arguments = arguments }
        });
    }

    private static string ComputeCacheKey(string regex, ITokenizer tokenizer, IReadOnlyList<string> vocab, int eosTokenId)
    {
        string vocabHash = VocabHashCache.GetValue(tokenizer, _ =>
        {
            using var sha = SHA256.Create();
            var sb = new StringBuilder(vocab.Count * 8);
            sb.Append(vocab.Count).Append(':');
            for (int i = 0; i < vocab.Count; i++)
            {
                sb.Append(vocab[i]).Append('\0');
            }
            return Convert.ToHexString(sha.ComputeHash(Encoding.UTF8.GetBytes(sb.ToString())));
        });

        string rawKey = $"{eosTokenId}:{vocabHash}:{regex}";
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(rawKey)));
    }
}
