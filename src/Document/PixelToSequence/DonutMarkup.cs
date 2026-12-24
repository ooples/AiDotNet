using AiDotNet.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// The text form of JSON that Donut reads and writes, as <c>json2token</c> and <c>token2json</c> of the authors' code
/// (https://github.com/clovaai/donut, MIT licence, Copyright (c) 2022-present NAVER Corp.) define it.
/// </summary>
internal static class DonutMarkup
{
    private const string Separator = "<sep/>";
    private const string PlainText = "text_sequence";

    internal static JToken Parse(string json)
    {
        if (json is null) throw new ArgumentNullException(nameof(json));
        using var reader = new JsonTextReader(new StringReader(json)) { DateParseHandling = DateParseHandling.None };
        return JToken.ReadFrom(reader);
    }

    internal static IEnumerable<string> Keys(JToken value) => value switch
    {
        JObject fields when fields.Count == 1 && fields.ContainsKey(PlainText) => Array.Empty<string>(),
        JObject fields => fields.Properties().SelectMany(field => Keys(field.Value).Prepend(field.Name)),
        JArray items => items.SelectMany(Keys),
        _ => Array.Empty<string>(),
    };

    /// <param name="value">The JSON value.</param>
    /// <param name="sortKeys">Whether fields come in reverse alphabetical order.</param>
    /// <param name="isCategory">Whether the vocabulary has a token of its own for a value.</param>
    internal static string Write(JToken value, bool sortKeys, Func<string, bool> isCategory)
    {
        switch (value)
        {
            case JObject fields when fields.Count == 1 && fields[PlainText] is JValue text:
                return Scalar(text);
            case JObject fields:
                var ordered = sortKeys ? fields.Properties().OrderByDescending(field => field.Name, StringComparer.Ordinal) : fields.Properties();
                return string.Concat(ordered.Select(field => $"<s_{field.Name}>{Write(field.Value, sortKeys, isCategory)}</s_{field.Name}>"));
            case JArray items:
                return string.Join(Separator, items.Select(item => Write(item, sortKeys, isCategory)));
            default:
                string scalar = Scalar(value);
                return isCategory(scalar) ? $"<{scalar}/>" : scalar;
        }
    }

    // Python's str(), which the published models learned from.
    private static string Scalar(JToken value)
    {
        if (value.Type == JTokenType.Null) return "None";
        if (value.Type != JTokenType.Float) return Convert.ToString(((JValue)value).Value, System.Globalization.CultureInfo.InvariantCulture) ?? "";
        string number = value.ToObject<double>().ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        return number.All(c => c == '-' || (c >= '0' && c <= '9')) ? number + ".0" : number;
    }

    /// <param name="text">The text with markup.</param>
    /// <param name="inner">Whether the text is the value of a field; the result is then a list of records.</param>
    /// <param name="isKnown">Whether the vocabulary has a token.</param>
    internal static JToken Read(string text, bool inner, Func<string, bool> isKnown)
    {
        var fields = new JObject();
        while (text.Length > 0)
        {
            var start = RegexHelper.Match(text, "<s_(.*?)>", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
            if (!start.Success) break;
            string key = start.Groups[1].Value;
            var end = RegexHelper.Match(text, $"</s_{RegexHelper.Escape(key)}>", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
            if (!end.Success)
            {
                text = text.Replace(start.Value, "");
                continue;
            }
            var content = RegexHelper.Match(text, $"{RegexHelper.Escape(start.Value)}(.*?){RegexHelper.Escape(end.Value)}",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Singleline);
            if (content.Success)
            {
                string value = content.Groups[1].Value.Trim();
                if (value.Contains("<s_") && value.Contains("</s_"))
                {
                    var records = (JArray)Read(value, inner: true, isKnown);
                    if (records.Count > 0) fields[key] = records.Count == 1 ? records[0] : records;
                }
                else
                {
                    var leaves = value.Split(new[] { Separator }, StringSplitOptions.None).Select(leaf => leaf.Trim())
                        .Select(leaf => leaf.StartsWith("<", StringComparison.Ordinal) && leaf.EndsWith("/>", StringComparison.Ordinal) && isKnown(leaf)
                            ? leaf.Substring(1, leaf.Length - 3) : leaf).ToArray();
                    fields[key] = leaves.Length == 1 ? (JToken)leaves[0] : new JArray(leaves);
                }
            }
            text = text.Substring(text.IndexOf(end.Value, StringComparison.Ordinal) + end.Length).Trim();
            if (!text.StartsWith(Separator, StringComparison.Ordinal)) continue;
            var list = new JArray(fields);
            foreach (var record in (JArray)Read(text.Substring(Separator.Length), inner: true, isKnown)) list.Add(record);
            return list;
        }
        if (inner) return fields.Count > 0 ? new JArray(fields) : new JArray();
        return fields.Count > 0 ? fields : new JObject { [PlainText] = text };
    }
}
