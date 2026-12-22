using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.Serving.Models.OpenAi;
using AiDotNet.Validation;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Pluggable chat prompt renderer for a served model family (e.g. ChatML, Llama-3, or legacy Role: content).
/// </summary>
public interface IServingChatTemplate
{
    /// <summary>Canonical template identifier (e.g. <c>chatml</c>, <c>llama3</c>, <c>legacy</c>).</summary>
    string Name { get; }

    /// <summary>Template-specific turn-termination strings appended to stop sequences when generating.</summary>
    IReadOnlyList<string> DefaultStopStrings { get; }

    /// <summary>
    /// Renders an OpenAI message history (including assistant <c>tool_calls</c> and <c>role: "tool"</c> results)
    /// and optional tool definitions into a model-ready prompt ending with an open assistant turn.
    /// </summary>
    string Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition>? tools = null);
}

/// <summary>
/// Registry mapping served model names to their <see cref="IServingChatTemplate"/>.
/// Defaults to <see cref="LegacyChatTemplate"/> when no template is registered or auto-detected.
/// </summary>
public interface IChatTemplateRegistry
{
    /// <summary>Resolves the chat template for <paramref name="modelName"/> (falls back to legacy).</summary>
    IServingChatTemplate GetForModel(string modelName);

    /// <summary>Registers an explicit chat template for <paramref name="modelName"/>.</summary>
    void Register(string modelName, IServingChatTemplate template);

    /// <summary>Removes any registered template for <paramref name="modelName"/>.</summary>
    bool Remove(string modelName);

    /// <summary>
    /// Inspects <c>tokenizer_config.json</c> in <paramref name="directory"/> and returns a matching
    /// built-in template (<see cref="ChatMlChatTemplate"/> or <see cref="Llama3ChatTemplate"/>), or null.
    /// </summary>
    IServingChatTemplate? DetectFromTokenizerDirectory(string directory);
}

/// <summary>Thread-safe in-memory <see cref="IChatTemplateRegistry"/>.</summary>
public sealed class ChatTemplateRegistry : IChatTemplateRegistry
{
    private readonly ConcurrentDictionary<string, IServingChatTemplate> _templates = new(StringComparer.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public IServingChatTemplate GetForModel(string modelName)
    {
        if (!string.IsNullOrWhiteSpace(modelName) && _templates.TryGetValue(modelName, out var template))
        {
            return template;
        }

        return LegacyChatTemplate.Instance;
    }

    /// <inheritdoc/>
    public void Register(string modelName, IServingChatTemplate template)
    {
        Guard.NotNullOrEmpty(modelName);
        Guard.NotNull(template);
        _templates[modelName] = template;
    }

    /// <inheritdoc/>
    public bool Remove(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            return false;
        }

        return _templates.TryRemove(modelName, out _);
    }

    /// <inheritdoc/>
    public IServingChatTemplate? DetectFromTokenizerDirectory(string directory)
    {
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
        {
            return null;
        }

        string configPath = Path.Combine(directory, "tokenizer_config.json");
        if (!File.Exists(configPath))
        {
            return null;
        }

        try
        {
            string json = File.ReadAllText(configPath);
            var obj = JObject.Parse(json);
            string? chatTemplate = obj["chat_template"]?.ToString();
            return DetectFromTemplateString(chatTemplate);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            System.Diagnostics.Trace.TraceWarning($"[ChatTemplateRegistry] Could not inspect '{configPath}': {ex.Message}");
            return null;
        }
    }

    /// <summary>Detects a built-in template family from a Jinja2 <c>chat_template</c> string.</summary>
    internal static IServingChatTemplate? DetectFromTemplateString(string? templateText)
    {
        if (string.IsNullOrWhiteSpace(templateText))
        {
            return null;
        }

        if (templateText.Contains("<|im_start|>", StringComparison.Ordinal))
        {
            return ChatMlChatTemplate.Instance;
        }

        if (templateText.Contains("<|start_header_id|>", StringComparison.Ordinal) ||
            templateText.Contains("<|eot_id|>", StringComparison.Ordinal))
        {
            return Llama3ChatTemplate.Instance;
        }

        return null;
    }
}

/// <summary>
/// ChatML prompt template (<c>&lt;|im_start|&gt;role\n...&lt;|im_end|&gt;\n</c>) with standard
/// <c>&lt;tools&gt;</c> schema injection and <c>&lt;tool_call&gt;</c> / <c>&lt;tool_response&gt;</c> turns.
/// </summary>
public sealed class ChatMlChatTemplate : IServingChatTemplate
{
    public static readonly ChatMlChatTemplate Instance = new();

    private static readonly IReadOnlyList<string> Stops = new[] { "<|im_end|>" };

    public string Name => "chatml";
    public IReadOnlyList<string> DefaultStopStrings => Stops;

    public string Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition>? tools = null)
    {
        Guard.NotNull(messages);
        var sb = new StringBuilder();
        bool hasTools = tools is { Count: > 0 };
        bool systemEmitted = false;

        foreach (var msg in messages)
        {
            string role = NormalizeRole(msg.Role);
            string text = msg.TextContent();

            if (role == "system" && !systemEmitted)
            {
                systemEmitted = true;
                sb.Append("<|im_start|>system\n");
                sb.Append(text);
                if (hasTools && tools is not null)
                {
                    if (text.Length > 0) sb.Append("\n\n");
                    AppendToolsBlock(sb, tools);
                }
                sb.Append("<|im_end|>\n");
                continue;
            }

            if (!systemEmitted && hasTools && tools is not null)
            {
                systemEmitted = true;
                sb.Append("<|im_start|>system\n");
                AppendToolsBlock(sb, tools);
                sb.Append("<|im_end|>\n");
            }

            if (role == "assistant")
            {
                sb.Append("<|im_start|>assistant\n");
                if (!string.IsNullOrEmpty(text))
                {
                    sb.Append(text);
                }
                if (msg.ToolCalls is { Count: > 0 })
                {
                    foreach (var tc in msg.ToolCalls)
                    {
                        if (sb.Length > 0 && sb[sb.Length - 1] != '\n') sb.Append('\n');
                        AppendToolCallTag(sb, tc);
                    }
                }
                sb.Append("<|im_end|>\n");
            }
            else if (role == "tool")
            {
                sb.Append("<|im_start|>tool\n<tool_response>\n");
                if (!string.IsNullOrWhiteSpace(msg.ToolCallId))
                {
                    var envelope = new JObject
                    {
                        ["tool_call_id"] = msg.ToolCallId,
                        ["name"] = msg.Name ?? string.Empty,
                        ["content"] = text
                    };
                    sb.Append(envelope.ToString(Formatting.None));
                }
                else
                {
                    sb.Append(text);
                }
                sb.Append("\n</tool_response><|im_end|>\n");
            }
            else
            {
                sb.Append("<|im_start|>").Append(role).Append('\n').Append(text).Append("<|im_end|>\n");
            }
        }

        if (!systemEmitted && hasTools && tools is not null)
        {
            sb.Append("<|im_start|>system\n");
            AppendToolsBlock(sb, tools);
            sb.Append("<|im_end|>\n");
        }

        sb.Append("<|im_start|>assistant\n");
        return sb.ToString();
    }

    internal static void AppendToolsBlock(StringBuilder sb, IReadOnlyList<ToolDefinition> tools)
    {
        sb.Append("# Tools\n\nYou may call one or more functions to assist with the user query.\n");
        sb.Append("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        foreach (var tool in tools)
        {
            sb.Append(JsonConvert.SerializeObject(tool, Formatting.None)).Append('\n');
        }
        sb.Append("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n");
        sb.Append("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    }

    internal static void AppendToolCallTag(StringBuilder sb, ToolCall? tc)
    {
        if (tc is null)
        {
            return;
        }

        var payload = new JObject
        {
            ["name"] = tc.Function?.Name ?? string.Empty,
            ["arguments"] = ParseArgumentsToken(tc.Function?.Arguments)
        };
        sb.Append("<tool_call>\n").Append(payload.ToString(Formatting.None)).Append("\n</tool_call>");
    }

    internal static JToken ParseArgumentsToken(string? rawArgs)
    {
        if (string.IsNullOrWhiteSpace(rawArgs))
        {
            return new JObject();
        }

        try
        {
            return JToken.Parse(rawArgs);
        }
        catch (JsonException)
        {
            return new JValue(rawArgs);
        }
    }

    private static string NormalizeRole(string? role) => role?.ToLowerInvariant() switch
    {
        "system" or "developer" => "system",
        "assistant" => "assistant",
        "tool" => "tool",
        _ => "user"
    };
}

/// <summary>
/// Llama-3 prompt template (<c>&lt;|begin_of_text|&gt;&lt;|start_header_id|&gt;role&lt;|end_header_id|&gt;\n\n...&lt;|eot_id|&gt;</c>)
/// with tool schema injection and multi-turn tool call / tool response formatting.
/// </summary>
public sealed class Llama3ChatTemplate : IServingChatTemplate
{
    public static readonly Llama3ChatTemplate Instance = new();

    private static readonly IReadOnlyList<string> Stops = new[] { "<|eot_id|>", "<|end_of_text|>" };

    public string Name => "llama3";
    public IReadOnlyList<string> DefaultStopStrings => Stops;

    public string Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition>? tools = null)
    {
        Guard.NotNull(messages);
        var sb = new StringBuilder();
        sb.Append("<|begin_of_text|>");
        bool hasTools = tools is { Count: > 0 };
        bool systemEmitted = false;

        foreach (var msg in messages)
        {
            string role = msg.Role?.ToLowerInvariant() switch
            {
                "system" or "developer" => "system",
                "assistant" => "assistant",
                "tool" => "ipython",
                _ => "user"
            };
            string text = msg.TextContent();

            if (role == "system" && !systemEmitted)
            {
                systemEmitted = true;
                sb.Append("<|start_header_id|>system<|end_header_id|>\n\n").Append(text);
                if (hasTools && tools is not null)
                {
                    if (text.Length > 0) sb.Append("\n\n");
                    ChatMlChatTemplate.AppendToolsBlock(sb, tools);
                }
                sb.Append("<|eot_id|>");
                continue;
            }

            if (!systemEmitted && hasTools && tools is not null)
            {
                systemEmitted = true;
                sb.Append("<|start_header_id|>system<|end_header_id|>\n\n");
                ChatMlChatTemplate.AppendToolsBlock(sb, tools);
                sb.Append("<|eot_id|>");
            }

            sb.Append("<|start_header_id|>").Append(role).Append("<|end_header_id|>\n\n");
            if (role == "assistant")
            {
                if (!string.IsNullOrEmpty(text))
                {
                    sb.Append(text);
                }
                if (msg.ToolCalls is { Count: > 0 })
                {
                    foreach (var tc in msg.ToolCalls)
                    {
                        if (!string.IsNullOrEmpty(text)) sb.Append('\n');
                        ChatMlChatTemplate.AppendToolCallTag(sb, tc);
                    }
                }
            }
            else if (role == "ipython" && !string.IsNullOrWhiteSpace(msg.ToolCallId))
            {
                var envelope = new JObject
                {
                    ["tool_call_id"] = msg.ToolCallId,
                    ["name"] = msg.Name ?? string.Empty,
                    ["content"] = text
                };
                sb.Append(envelope.ToString(Formatting.None));
            }
            else
            {
                sb.Append(text);
            }

            sb.Append("<|eot_id|>");
        }

        if (!systemEmitted && hasTools && tools is not null)
        {
            sb.Append("<|start_header_id|>system<|end_header_id|>\n\n");
            ChatMlChatTemplate.AppendToolsBlock(sb, tools);
            sb.Append("<|eot_id|>");
        }

        sb.Append("<|start_header_id|>assistant<|end_header_id|>\n\n");
        return sb.ToString();
    }
}

/// <summary>
/// Neutral legacy <c>Role: content</c> template preserving 100% backward compatibility with
/// <see cref="ChatTemplate.Render"/> when no model-specific template is registered or detected.
/// </summary>
public sealed class LegacyChatTemplate : IServingChatTemplate
{
    public static readonly LegacyChatTemplate Instance = new();

    public string Name => "legacy";
    public IReadOnlyList<string> DefaultStopStrings => Array.Empty<string>();

    public string Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition>? tools = null)
    {
        Guard.NotNull(messages);
        var sb = new StringBuilder();
        if (tools is { Count: > 0 })
        {
            sb.Append("System: ");
            ChatMlChatTemplate.AppendToolsBlock(sb, tools);
            sb.Append('\n');
        }

        foreach (var msg in messages)
        {
            string label = msg.Role?.ToLowerInvariant() switch
            {
                "system" or "developer" => "System",
                "assistant" => "Assistant",
                "tool" => "Tool",
                _ => "User"
            };

            string text = msg.TextContent();
            if (msg.ToolCalls is { Count: > 0 })
            {
                var tcSb = new StringBuilder(text);
                foreach (var tc in msg.ToolCalls)
                {
                    if (tcSb.Length > 0) tcSb.Append('\n');
                    ChatMlChatTemplate.AppendToolCallTag(tcSb, tc);
                }
                text = tcSb.ToString();
            }
            else if (string.Equals(msg.Role, "tool", StringComparison.OrdinalIgnoreCase) && !string.IsNullOrWhiteSpace(msg.ToolCallId))
            {
                text = $"[{msg.ToolCallId}] {text}";
            }

            sb.Append(label).Append(": ").Append(text).Append('\n');
        }

        sb.Append("Assistant:");
        return sb.ToString();
    }
}
