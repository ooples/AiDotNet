using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Preprocessing.TextVectorizers;
using Newtonsoft.Json;

namespace AiDotNet.Serialization;

/// <summary>One of the library's fitted text vectorizers in a saved result: a name from a fixed list and plain values.</summary>
internal sealed class SavedTextVectorizer
{
    /// <summary>A name from the list in <see cref="TextVectorizerFormat{T}"/>.</summary>
    [JsonProperty]
    internal string? Name { get; set; }

    /// <summary>The vectorizer's options and fitted values as text.</summary>
    [JsonProperty]
    internal string? State { get; set; }
}

/// <summary>
/// Writes the library's text vectorizers and creates them again. The name in a file only picks an entry of the list below;
/// a vectorizer that is not on it, or one with a tokenizer of the user's, is listed as missing after loading.
/// </summary>
internal static class TextVectorizerFormat<T>
{
    private sealed class Entry
    {
        internal Entry(string name, Type vectorizer, Func<ITextVectorizer<T>, ITextVectorizerState?> describe, Func<string, ITextVectorizer<T>> create)
        {
            Name = name;
            Vectorizer = vectorizer;
            Describe = describe;
            Create = create;
        }

        internal string Name { get; }
        internal Type Vectorizer { get; }
        internal Func<ITextVectorizer<T>, ITextVectorizerState?> Describe { get; }
        internal Func<string, ITextVectorizer<T>> Create { get; }
    }

    private static readonly Entry[] Entries =
    [
        Make<CountVectorizer<T>, CountVectorizerState>("Count", v => v.ToState(), CountVectorizer<T>.FromState),
        Make<BinaryVectorizer<T>, BinaryVectorizerState>("Binary", v => v.ToState(), BinaryVectorizer<T>.FromState),
        Make<TfidfVectorizer<T>, TfidfVectorizerState>("Tfidf", v => v.ToState(), TfidfVectorizer<T>.FromState),
        Make<BM25Vectorizer<T>, BM25VectorizerState>("BM25", v => v.ToState(), BM25Vectorizer<T>.FromState),
        Make<CharNGramVectorizer<T>, CharNGramVectorizerState>("CharNGram", v => v.ToState(), CharNGramVectorizer<T>.FromState),
        Make<HashingVectorizer<T>, HashingVectorizerState>("Hashing", v => v.ToState(), HashingVectorizer<T>.FromState),
        Make<LDAVectorizer<T>, LDAVectorizerState>("LDA", v => v.ToState(), LDAVectorizer<T>.FromState),
        Make<LSAVectorizer<T>, LSAVectorizerState>("LSA", v => v.ToState(), LSAVectorizer<T>.FromState),
        Make<NMFVectorizer<T>, NMFVectorizerState>("NMF", v => v.ToState(), NMFVectorizer<T>.FromState),
        Make<PretrainedEmbeddingsVectorizer<T>, PretrainedEmbeddingsVectorizerState>("PretrainedEmbeddings", v => v.ToState(),
            PretrainedEmbeddingsVectorizer<T>.FromState)
    ];

    /// <summary>True when a vectorizer of exactly this type can be saved.</summary>
    internal static bool Knows(Type vectorizer) => Entries.Any(entry => entry.Vectorizer == vectorizer);

    /// <summary>The vectorizer as plain values, or null when a file cannot contain it.</summary>
    internal static SavedTextVectorizer? Write(ITextVectorizer<T>? vectorizer)
    {
        if (vectorizer is null) return null;
        // The exact type: a class derived from one of ours may work differently.
        var entry = Entries.FirstOrDefault(e => e.Vectorizer == vectorizer.GetType());
        if (entry?.Describe(vectorizer) is not { } state) return null;
        try
        {
            state.Check();
            return new SavedTextVectorizer { Name = entry.Name, State = JsonConvert.SerializeObject(state, Settings()) };
        }
        catch (ArgumentException ex)
        {
            Trace.TraceWarning($"The text vectorizer is not written to the file and has to be attached after loading. {ex.Message}");
            return null;
        }
    }

    /// <summary>Creates the vectorizer again.</summary>
    /// <exception cref="ArgumentException">The name is not on the list, or the values do not fit together.</exception>
    /// <exception cref="JsonException">The values cannot be read.</exception>
    internal static ITextVectorizer<T> Read(SavedTextVectorizer saved)
    {
        var entry = Entries.FirstOrDefault(e => string.Equals(e.Name, saved.Name, StringComparison.Ordinal))
            ?? throw new ArgumentException("This version does not know the saved text vectorizer.");
        return entry.Create(saved.State ?? throw new ArgumentException("The saved text vectorizer has no values."));
    }

    private static Entry Make<TVectorizer, TState>(string name, Func<TVectorizer, TState?> describe, Func<TState, TVectorizer> create)
        where TVectorizer : class, ITextVectorizer<T>
        where TState : class, ITextVectorizerState =>
        new(name, typeof(TVectorizer),
            vectorizer => vectorizer is TVectorizer typed ? describe(typed) : null,
            text => create(JsonConvert.DeserializeObject<TState>(text, Settings())
                ?? throw new ArgumentException("The saved text vectorizer has no values.")));

    private static JsonSerializerSettings Settings() => new()
    {
        TypeNameHandling = TypeNameHandling.None,
        MetadataPropertyHandling = MetadataPropertyHandling.Ignore,
        DateParseHandling = DateParseHandling.None,
        NullValueHandling = NullValueHandling.Ignore,
        MaxDepth = 16,
        Converters = { new ExactNumbersConverter() }
    };

    /// <summary>
    /// Writes numbers as their bytes: a vectorizer has to give exactly the same features after loading, and tables of word
    /// vectors take half the room.
    /// </summary>
    private sealed class ExactNumbersConverter : JsonConverter<double[]>
    {
        // 256 MB of numbers. The file is built as one text, which cannot hold much more.
        private const long MaxNumbers = 32L * 1024 * 1024;
        private long _written;

        public override void WriteJson(JsonWriter writer, double[]? value, JsonSerializer serializer)
        {
            if (value is null)
            {
                writer.WriteNull();
                return;
            }

            _written += value.Length;
            if (_written > MaxNumbers)
                throw new ArgumentException($"It has more than {MaxNumbers} numbers, which is too many for the file.");
            var bytes = new byte[value.Length * sizeof(double)];
            Buffer.BlockCopy(value, 0, bytes, 0, bytes.Length);
            writer.WriteValue(Convert.ToBase64String(bytes));
        }

        public override double[]? ReadJson(JsonReader reader, Type objectType, double[]? existingValue, bool hasExistingValue, JsonSerializer serializer)
        {
            if (reader.TokenType == JsonToken.Null) return null;
            if (reader.Value is not string text) throw new JsonSerializationException("Expected numbers.");
            byte[] bytes;
            try
            {
                bytes = Convert.FromBase64String(text);
            }
            catch (FormatException ex)
            {
                throw new JsonSerializationException("The numbers cannot be read.", ex);
            }

            if (bytes.Length % sizeof(double) != 0) throw new JsonSerializationException("The numbers are cut off.");
            var values = new double[bytes.Length / sizeof(double)];
            Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
            return values;
        }
    }
}
