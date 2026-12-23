using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Interfaces;
using AiDotNet.Preprocessing.TextVectorizers;
using AiDotNet.Serialization;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>The library's fitted text vectorizers come back from a file and give exactly the same features.</summary>
public class SavedTextVectorizerTests
{
    private static readonly string[] Documents =
    [
        "The red fox jumps over the lazy dog", "A lazy dog sleeps all day", "Red foxes and brown dogs run",
        "The day was long and the fox was tired", "Dogs run in the red evening", ""
    ];

    // Known and unknown words, other upper and lower case, and no words at all.
    private static readonly string[] NewDocuments = ["the RED dog runs at night", "unseen words only", "fox fox day", ""];

    private static HashSet<string> Stop() => new() { "the", "a" };

    // Every option differs from its default, so an option that is not restored shows in the features.
    private static ITextVectorizer<double> Make(string name)
    {
        ITextVectorizer<double> vectorizer = name switch
        {
            "Count" => new CountVectorizer<double>(1, 0.9, 12, (1, 2), false, true, stopWords: Stop()),
            "Binary" => new BinaryVectorizer<double>(1, 0.9, 12, (1, 2), false, stopWords: Stop()),
            "Tfidf" => new TfidfVectorizer<double>(1, 0.9, 12, (1, 2), false, TfidfNorm.L1, true, false, true, stopWords: Stop()),
            "BM25" => new BM25Vectorizer<double>(1.2, 0.6, 0.5, 1, 0.9, 12, (1, 2), false, BM25Norm.L2, stopWords: Stop()),
            "CharNGram" => new CharNGramVectorizer<double>((2, 3), false, 1, 0.9, 30, false, CharNGramNorm.L1, Stop()),
            "Hashing" => new HashingVectorizer<double>(64, (1, 2), false, false, false, HashingNorm.L1, stopWords: Stop()),
            "LDA" => new LDAVectorizer<double>(3, 15, 0.2, 0.05, 1e-3, 1, 0.9, 12, (1, 2), false, 7, stopWords: Stop()),
            "LSA" => new LSAVectorizer<double>(3, 4, 1e-6, 1, 0.9, 12, (1, 2), false, 7, stopWords: Stop()),
            "NMF" => new NMFVectorizer<double>(3, 30, 1e-3, NMFInitialization.NNDSVD, 1, 0.9, 12, (1, 2), false, 7, stopWords: Stop()),
            "PretrainedEmbeddings" => new PretrainedEmbeddingsVectorizer<double>(
                new Dictionary<string, double[]> { ["fox"] = [0.1, 1.0 / 3], ["RED"] = [-2.5, 1e-17], ["the"] = [9, 9] },
                Word2VecAggregation.Max, 0.25, false, stopWords: Stop()),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };
        vectorizer.Fit(Documents);
        return vectorizer;
    }

    private static ITextVectorizer<double> SaveAndLoad(ITextVectorizer<double> vectorizer)
    {
        var saved = TextVectorizerFormat<double>.Write(vectorizer);
        Assert.NotNull(saved);
        var text = JsonConvert.SerializeObject(saved);
        // Only the short name says which vectorizer it was.
        Assert.DoesNotContain("AiDotNet", text, StringComparison.Ordinal);
        Assert.DoesNotContain("$type", text, StringComparison.Ordinal);
        return TextVectorizerFormat<double>.Read(JsonConvert.DeserializeObject<SavedTextVectorizer>(text)
            ?? throw new InvalidOperationException("Nothing was read."));
    }

    [Theory]
    [InlineData("Count")]
    [InlineData("Binary")]
    [InlineData("Tfidf")]
    [InlineData("BM25")]
    [InlineData("CharNGram")]
    [InlineData("Hashing")]
    [InlineData("LDA")]
    [InlineData("LSA")]
    [InlineData("NMF")]
    [InlineData("PretrainedEmbeddings")]
    public void A_loaded_vectorizer_gives_exactly_the_same_features(string name)
    {
        var original = Make(name);
        var loaded = SaveAndLoad(original);

        Assert.Equal(original.GetType(), loaded.GetType());
        Assert.True(loaded.IsFitted);
        Assert.Equal(original.FeatureCount, loaded.FeatureCount);
        Assert.Equal(original.GetFeatureNamesOut(), loaded.GetFeatureNamesOut());
        Assert.Equal(original.Vocabulary, loaded.Vocabulary);
        foreach (var documents in new[] { Documents, NewDocuments })
        {
            double[] expected = original.Transform(documents).ToArray();
            Assert.Contains(expected, value => value != 0);
            Assert.Equal(expected, loaded.Transform(documents).ToArray());
        }

        // The options are back as well: a second fit on other documents gives the same result for both.
        var others = Documents.Reverse().Skip(1).Concat(["a new red bird", "the bird sings"]).ToArray();
        original.Fit(others);
        loaded.Fit(others);
        Assert.Equal(original.Transform(NewDocuments).ToArray(), loaded.Transform(NewDocuments).ToArray());
    }

    /// <summary>A vectorizer added to the library without an entry in the list fails here.</summary>
    [Fact]
    public void Every_vectorizer_of_the_library_can_be_saved()
    {
        var missing = typeof(TextVectorizerBase<>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsGenericTypeDefinition: true } && type.GetGenericArguments().Length == 1
                && type.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(ITextVectorizer<>)))
            .Where(type => !TextVectorizerFormat<double>.Knows(type.MakeGenericType(typeof(double))))
            .Select(type => type.Name).ToList();
        Assert.Empty(missing);
    }

    [Fact]
    public void Stop_words_that_ignore_upper_and_lower_case_still_do()
    {
        var stop = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "RED" };
        var original = new CountVectorizer<double>(lowercase: false, stopWords: stop);
        original.Fit(Documents);
        Assert.DoesNotContain("red", original.GetFeatureNamesOut());
        var loaded = SaveAndLoad(original);
        loaded.Fit(Documents);
        Assert.Equal(original.GetFeatureNamesOut(), loaded.GetFeatureNamesOut());
    }

    [Fact]
    public void A_vectorizer_with_code_of_the_user_is_not_written()
    {
        var withTokenizer = new CountVectorizer<double>(tokenizer: text => text.Split(' '));
        withTokenizer.Fit(Documents);
        Assert.Null(TextVectorizerFormat<double>.Write(withTokenizer));

        var topics = new LSAVectorizer<double>(2, tokenizer: text => text.Split(' '));
        topics.Fit(Documents);
        Assert.Null(TextVectorizerFormat<double>.Write(topics));

        var derived = new DerivedVectorizer();
        derived.Fit(Documents);
        Assert.Null(TextVectorizerFormat<double>.Write(derived));

        Assert.Null(TextVectorizerFormat<double>.Write(new CountVectorizer<double>())); // not fitted
        Assert.Null(TextVectorizerFormat<double>.Write(new PretrainedEmbeddingsVectorizer<double>(
            new Dictionary<string, double[]> { ["fox"] = [double.NaN] })));
    }

    [Theory]
    [InlineData("AiDotNet.Preprocessing.TextVectorizers.CountVectorizer`1")]
    [InlineData("System.String")]
    [InlineData("count")]
    [InlineData(null)]
    public void A_name_that_is_not_on_the_list_is_refused(string? name)
    {
        string? state = TextVectorizerFormat<double>.Write(Make("Count"))?.State;
        Assert.NotNull(state);
        Assert.Throws<ArgumentException>(() => TextVectorizerFormat<double>.Read(new SavedTextVectorizer { Name = name, State = state }));
    }

    [Theory]
    [InlineData("Tfidf", "IdfWeights", "\"AAAAAAAA8D8=\"")] // one weight for many words
    [InlineData("Tfidf", "IdfWeights", "\"AAAA\"")] // not a whole number
    [InlineData("Tfidf", "IdfWeights", "\"?\"")]
    [InlineData("Tfidf", "IdfWeights", "null")]
    [InlineData("Tfidf", "Norm", "99")]
    [InlineData("Tfidf", "Settings", "null")]
    [InlineData("BM25", "AverageDocumentLength", "-1.0")]
    [InlineData("BM25", "B", "2.0")]
    [InlineData("Hashing", "Features", "0")]
    [InlineData("LSA", "Components", "[]")]
    [InlineData("LSA", "Tfidf", "null")]
    [InlineData("NMF", "RequestedComponents", "1")]
    [InlineData("LDA", "TopicWords", "[\"AAAAAAAA8D8=\"]")]
    [InlineData("PretrainedEmbeddings", "VectorSize", "3")]
    [InlineData("PretrainedEmbeddings", "Words", "[\"fox\",\"fox\",\"the\"]")]
    [InlineData("PretrainedEmbeddings", "Words", "[\"fox\"]")]
    public void Values_that_do_not_fit_together_are_refused(string name, string property, string value)
    {
        var saved = TextVectorizerFormat<double>.Write(Make(name));
        Assert.NotNull(saved);
        var state = JObject.Parse(saved.State ?? "{}");
        Assert.NotNull(state[property]);
        state[property] = JToken.Parse(value);
        saved.State = state.ToString();
        var error = Record.Exception(() => TextVectorizerFormat<double>.Read(saved));
        Assert.True(error is ArgumentException or JsonException, $"{property} = {value}: {error?.GetType().Name ?? "accepted"}");
    }

    private sealed class DerivedVectorizer : CountVectorizer<double>
    {
        protected override IEnumerable<string> Tokenize(string text) => Regex.Split(text, "o");
    }
}
