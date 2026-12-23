using System.Collections.Generic;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Serving.Models.OpenAi;

// ============================ Requests ============================

/// <summary>OpenAI <c>/v1/chat/completions</c> request.</summary>
public sealed class ChatCompletionRequest
{
    [JsonProperty("model")] public string Model { get; set; } = string.Empty;
    [JsonProperty("messages")] public List<ChatMessage> Messages { get; set; } = new();
    [JsonProperty("max_tokens")] public int? MaxTokens { get; set; }
    [JsonProperty("max_completion_tokens")] public int? MaxCompletionTokens { get; set; }
    [JsonProperty("temperature")] public double? Temperature { get; set; }
    [JsonProperty("top_p")] public double? TopP { get; set; }
    [JsonProperty("top_k")] public int? TopK { get; set; }
    [JsonProperty("min_p")] public double? MinP { get; set; }
    [JsonProperty("stream")] public bool Stream { get; set; }
    [JsonProperty("stop")] public JToken? Stop { get; set; }
    [JsonProperty("n")] public int? N { get; set; }
    [JsonProperty("seed")] public int? Seed { get; set; }
    [JsonProperty("response_format")] public JToken? ResponseFormat { get; set; }
    [JsonProperty("logit_bias")] public JObject? LogitBias { get; set; }
    [JsonProperty("frequency_penalty")] public double? FrequencyPenalty { get; set; }
    [JsonProperty("presence_penalty")] public double? PresencePenalty { get; set; }
    [JsonProperty("logprobs")] public bool? Logprobs { get; set; }
    [JsonProperty("top_logprobs")] public int? TopLogprobs { get; set; }
    [JsonProperty("tools")] public List<ToolDefinition>? Tools { get; set; }
    [JsonProperty("tool_choice")] public JToken? ToolChoice { get; set; }
    [JsonProperty("stream_options")] public StreamOptions? StreamOptions { get; set; }

    /// <summary>Resolves the effective max-new-tokens (max_tokens or max_completion_tokens, else fallback).</summary>
    internal int ResolveMaxTokens(int fallback) => MaxTokens ?? MaxCompletionTokens ?? fallback;

    /// <summary>Normalized stop strings.</summary>
    internal IReadOnlyList<string> ResolveStop() => OpenAiJson.StopList(Stop);
}

/// <summary>OpenAI <c>stream_options</c>: controls extra data emitted on the SSE stream.</summary>
public sealed class StreamOptions
{
    /// <summary>
    /// When true, a final SSE chunk (with an empty <c>choices</c> array) carries the authoritative token
    /// <see cref="Usage"/> for the request. Clients that need exact prompt/completion token counts from a
    /// streaming response rely on this instead of counting SSE content chunks (a chunk may hold several
    /// tokens, and some tokens decode to no text).
    /// </summary>
    [JsonProperty("include_usage")] public bool IncludeUsage { get; set; }
}

/// <summary>A chat message. <see cref="Content"/> may be a string or an array of content parts.</summary>
public sealed class ChatMessage
{
    [JsonProperty("role")] public string Role { get; set; } = "user";
    [JsonProperty("content")] public JToken? Content { get; set; }
    [JsonProperty("tool_calls", NullValueHandling = NullValueHandling.Ignore)] public List<ToolCall>? ToolCalls { get; set; }
    [JsonProperty("tool_call_id", NullValueHandling = NullValueHandling.Ignore)] public string? ToolCallId { get; set; }
    [JsonProperty("name", NullValueHandling = NullValueHandling.Ignore)] public string? Name { get; set; }

    /// <summary>Flattens content (string or content-part array) to text.</summary>
    internal string TextContent() => OpenAiJson.ContentText(Content);
}

/// <summary>OpenAI <c>/v1/completions</c> request.</summary>
public sealed class CompletionRequest
{
    [JsonProperty("model")] public string Model { get; set; } = string.Empty;
    [JsonProperty("prompt")] public JToken? Prompt { get; set; }
    [JsonProperty("max_tokens")] public int? MaxTokens { get; set; }
    [JsonProperty("temperature")] public double? Temperature { get; set; }
    [JsonProperty("top_p")] public double? TopP { get; set; }
    [JsonProperty("top_k")] public int? TopK { get; set; }
    [JsonProperty("min_p")] public double? MinP { get; set; }
    [JsonProperty("stream")] public bool Stream { get; set; }
    [JsonProperty("stop")] public JToken? Stop { get; set; }
    [JsonProperty("seed")] public int? Seed { get; set; }
    [JsonProperty("response_format")] public JToken? ResponseFormat { get; set; }
    [JsonProperty("logit_bias")] public JObject? LogitBias { get; set; }
    [JsonProperty("frequency_penalty")] public double? FrequencyPenalty { get; set; }
    [JsonProperty("presence_penalty")] public double? PresencePenalty { get; set; }
    [JsonProperty("stream_options")] public StreamOptions? StreamOptions { get; set; }

    internal int ResolveMaxTokens(int fallback) => MaxTokens ?? fallback;
    internal string PromptText() => OpenAiJson.ContentText(Prompt);
    internal IReadOnlyList<string> ResolveStop() => OpenAiJson.StopList(Stop);
}

// ============================ Responses ============================

/// <summary>Token accounting.</summary>
public sealed class Usage
{
    [JsonProperty("prompt_tokens")] public int PromptTokens { get; set; }
    [JsonProperty("completion_tokens")] public int CompletionTokens { get; set; }
    [JsonProperty("total_tokens")] public int TotalTokens { get; set; }
}

/// <summary>A role/content message in a response (non-streaming) or a streaming delta.</summary>
public sealed class ChatMessageOut
{
    [JsonProperty("role", NullValueHandling = NullValueHandling.Ignore)] public string? Role { get; set; }
    [JsonProperty("content")] public string? Content { get; set; }
    [JsonProperty("tool_calls", NullValueHandling = NullValueHandling.Ignore)] public List<ToolCall>? ToolCalls { get; set; }
}

/// <summary>An OpenAI tool the model may call. Only <c>type: "function"</c> is supported.</summary>
public sealed class ToolDefinition
{
    [JsonProperty("type")] public string Type { get; set; } = "function";
    [JsonProperty("function")] public FunctionDefinition? Function { get; set; }
}

/// <summary>A callable function: a name, an optional description, and a JSON-schema parameter spec.</summary>
public sealed class FunctionDefinition
{
    [JsonProperty("name")] public string Name { get; set; } = string.Empty;
    [JsonProperty("description")] public string? Description { get; set; }
    [JsonProperty("parameters")] public JObject? Parameters { get; set; }
}

/// <summary>A tool call the model produced, echoed in the response message.</summary>
public sealed class ToolCall
{
    [JsonProperty("index", NullValueHandling = NullValueHandling.Ignore)] public int? Index { get; set; }
    [JsonProperty("id")] public string Id { get; set; } = string.Empty;
    [JsonProperty("type")] public string Type { get; set; } = "function";
    [JsonProperty("function")] public FunctionCallOut? Function { get; set; }
}

/// <summary>The function name and JSON-encoded arguments of a tool call (OpenAI encodes arguments as a string).</summary>
public sealed class FunctionCallOut
{
    [JsonProperty("name")] public string Name { get; set; } = string.Empty;
    [JsonProperty("arguments")] public string Arguments { get; set; } = string.Empty;
}

/// <summary>A chat choice; carries <see cref="Message"/> (non-streaming) or <see cref="Delta"/> (streaming).</summary>
public sealed class ChatChoice
{
    [JsonProperty("index")] public int Index { get; set; }
    [JsonProperty("message", NullValueHandling = NullValueHandling.Ignore)] public ChatMessageOut? Message { get; set; }
    [JsonProperty("delta", NullValueHandling = NullValueHandling.Ignore)] public ChatMessageOut? Delta { get; set; }
    [JsonProperty("finish_reason")] public string? FinishReason { get; set; }
    [JsonProperty("logprobs", NullValueHandling = NullValueHandling.Ignore)] public ChatLogProbs? LogProbs { get; set; }
}

/// <summary>OpenAI chat <c>logprobs</c> object: per-token log-probabilities of the generated content.</summary>
public sealed class ChatLogProbs
{
    [JsonProperty("content")] public List<ChatLogProbContent> Content { get; set; } = new();
}

/// <summary>Log-probability entry for one generated token, with its most likely alternatives.</summary>
public sealed class ChatLogProbContent
{
    [JsonProperty("token")] public string Token { get; set; } = string.Empty;
    [JsonProperty("logprob")] public float LogProb { get; set; }
    [JsonProperty("top_logprobs")] public List<ChatTopLogProb> TopLogProbs { get; set; } = new();
}

/// <summary>A single alternative token and its log-probability.</summary>
public sealed class ChatTopLogProb
{
    [JsonProperty("token")] public string Token { get; set; } = string.Empty;
    [JsonProperty("logprob")] public float LogProb { get; set; }
}

/// <summary>Non-streaming chat completion response.</summary>
public sealed class ChatCompletionResponse
{
    [JsonProperty("id")] public string Id { get; set; } = string.Empty;
    [JsonProperty("object")] public string Object { get; set; } = "chat.completion";
    [JsonProperty("created")] public long Created { get; set; }
    [JsonProperty("model")] public string Model { get; set; } = string.Empty;
    [JsonProperty("choices")] public List<ChatChoice> Choices { get; set; } = new();
    [JsonProperty("usage", NullValueHandling = NullValueHandling.Ignore)] public Usage? Usage { get; set; }
}

/// <summary>Streaming chat completion chunk (<c>chat.completion.chunk</c>).</summary>
public sealed class ChatCompletionChunk
{
    [JsonProperty("id")] public string Id { get; set; } = string.Empty;
    [JsonProperty("object")] public string Object { get; set; } = "chat.completion.chunk";
    [JsonProperty("created")] public long Created { get; set; }
    [JsonProperty("model")] public string Model { get; set; } = string.Empty;
    [JsonProperty("choices")] public List<ChatChoice> Choices { get; set; } = new();
    [JsonProperty("usage", NullValueHandling = NullValueHandling.Ignore)] public Usage? Usage { get; set; }
}

/// <summary>A text-completion choice.</summary>
public sealed class CompletionChoice
{
    [JsonProperty("index")] public int Index { get; set; }
    [JsonProperty("text")] public string Text { get; set; } = string.Empty;
    [JsonProperty("finish_reason")] public string? FinishReason { get; set; }
}

/// <summary>Text completion response / streaming chunk (both use <c>text_completion</c>).</summary>
public sealed class CompletionResponse
{
    [JsonProperty("id")] public string Id { get; set; } = string.Empty;
    [JsonProperty("object")] public string Object { get; set; } = "text_completion";
    [JsonProperty("created")] public long Created { get; set; }
    [JsonProperty("model")] public string Model { get; set; } = string.Empty;
    [JsonProperty("choices")] public List<CompletionChoice> Choices { get; set; } = new();
    [JsonProperty("usage", NullValueHandling = NullValueHandling.Ignore)] public Usage? Usage { get; set; }
}

/// <summary>Response for <c>/v1/models</c>.</summary>
public sealed class ModelList
{
    [JsonProperty("object")] public string Object { get; set; } = "list";
    [JsonProperty("data")] public List<ModelCard> Data { get; set; } = new();
}

/// <summary>A single model entry.</summary>
public sealed class ModelCard
{
    [JsonProperty("id")] public string Id { get; set; } = string.Empty;
    [JsonProperty("object")] public string Object { get; set; } = "model";
    [JsonProperty("created")] public long Created { get; set; }
    [JsonProperty("owned_by")] public string OwnedBy { get; set; } = "aidotnet";
}

// ============================ Helpers ============================

internal static class OpenAiJson
{
    /// <summary>Flattens a string or a content-part array (<c>[{type:"text",text:"..."}]</c>) to text.</summary>
    public static string ContentText(JToken? t)
    {
        if (t == null || t.Type == JTokenType.Null) return string.Empty;
        if (t.Type == JTokenType.String) return t.Value<string>() ?? string.Empty;
        if (t.Type == JTokenType.Array)
        {
            var sb = new StringBuilder();
            foreach (var part in t)
            {
                if (part.Type == JTokenType.String)
                {
                    var txt = part.Value<string>();
                    if (!string.IsNullOrEmpty(txt)) sb.Append(txt);
                }
                else if (part.Type == JTokenType.Object)
                {
                    var txt = part["text"]?.Value<string>();
                    if (!string.IsNullOrEmpty(txt))
                    {
                        sb.Append(txt);
                    }
                    else if (part["type"]?.Value<string>() == "tool_result")
                    {
                        // Label each result with its tool_use_id so parallel results stay separable and
                        // the model can pair each one with the [tool_use: ...] call that produced it. content is
                        // optional in the Anthropic API (an empty or error result may omit it); it renders as empty.
                        // A failed execution (is_error: true) is labelled "tool_result error" so the model can tell
                        // it apart from a successful result with the same content.
                        var toolUseId = part["tool_use_id"]?.Value<string>() ?? "unknown";
                        var isError = part["is_error"] is JValue { Type: JTokenType.Boolean } flag && flag.Value<bool>();
                        var label = isError ? "tool_result error" : "tool_result";
                        sb.Append($"[{label} {toolUseId}: {ContentText(part["content"])}]");
                    }
                    else if (part["content"] != null)
                    {
                        sb.Append(ContentText(part["content"]));
                    }
                    else if (part["type"]?.Value<string>() == "tool_use")
                    {
                        var toolName = part["name"]?.Value<string>() ?? "tool";
                        var toolInput = part["input"]?.ToString(Formatting.None) ?? "{}";
                        sb.Append($"[tool_use: {toolName}({toolInput})]");
                    }
                }
            }
            return sb.ToString();
        }
        return t.ToString();
    }

    /// <summary>Normalizes an OpenAI <c>stop</c> field (string or array) to a list.</summary>
    public static IReadOnlyList<string> StopList(JToken? t)
    {
        var list = new List<string>();
        if (t == null) return list;
        if (t.Type == JTokenType.String)
        {
            var s = t.Value<string>();
            if (!string.IsNullOrEmpty(s)) list.Add(s);
        }
        else if (t.Type == JTokenType.Array)
        {
            foreach (var e in t)
            {
                var s = e.Value<string>();
                if (!string.IsNullOrEmpty(s)) list.Add(s);
            }
        }
        return list;
    }
}
