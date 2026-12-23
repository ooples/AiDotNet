namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>
/// The options and fitted values of one of the library's vectorizers as plain numbers and words, for a saved result.
/// </summary>
internal interface ITextVectorizerState
{
    /// <summary>Throws an <see cref="ArgumentException"/> when the values do not fit together.</summary>
    void Check();
}

/// <summary>What all vectorizers have in common.</summary>
internal sealed class TextVectorizerSettings : ITextVectorizerState
{
    public int MinDf { get; set; }
    public double MaxDf { get; set; }
    public int? MaxFeatures { get; set; }
    public int NGramMin { get; set; }
    public int NGramMax { get; set; }
    public bool Lowercase { get; set; }
    public string[]? StopWords { get; set; }
    public bool StopWordsIgnoreCase { get; set; }
    public int DocumentCount { get; set; }

    /// <summary>The words in the order of their columns, or null for a vectorizer that keeps them elsewhere.</summary>
    public string[]? Vocabulary { get; set; }

    internal (int Min, int Max) NGramRange => (NGramMin, NGramMax);

    internal HashSet<string>? StopWordSet() => StopWords is null
        ? null
        : new HashSet<string>(StopWords, StopWordsIgnoreCase ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

    public void Check()
    {
        // The constructors check the ranges of the other options.
        StateCheck.Finite(MaxDf, nameof(MaxDf));
        StateCheck.That(DocumentCount >= 0, nameof(DocumentCount));
        if (StopWords is not null) StateCheck.Words(StopWords, nameof(StopWords));
        if (Vocabulary is not null) StateCheck.Words(Vocabulary, nameof(Vocabulary));
    }
}

internal sealed class CountVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public bool Binary { get; set; }

    public void Check() => StateCheck.Vocabulary(Settings);
}

internal sealed class BinaryVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }

    public void Check() => StateCheck.Vocabulary(Settings);
}

internal sealed class TfidfVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public TfidfNorm Norm { get; set; }
    public bool UseIdf { get; set; }
    public bool SmoothIdf { get; set; }
    public bool SublinearTf { get; set; }
    public double[]? IdfWeights { get; set; }

    public void Check()
    {
        StateCheck.Defined(Norm, nameof(Norm));
        StateCheck.Finite(IdfWeights, StateCheck.Vocabulary(Settings), nameof(IdfWeights));
    }
}

internal sealed class BM25VectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public double K1 { get; set; }
    public double B { get; set; }
    public double Delta { get; set; }
    public BM25Norm Norm { get; set; }
    public double AverageDocumentLength { get; set; }
    public double[]? IdfWeights { get; set; }

    public void Check()
    {
        StateCheck.Finite(K1, nameof(K1));
        StateCheck.Finite(B, nameof(B));
        StateCheck.Finite(Delta, nameof(Delta));
        StateCheck.Defined(Norm, nameof(Norm));
        StateCheck.Finite(AverageDocumentLength, nameof(AverageDocumentLength));
        StateCheck.That(AverageDocumentLength >= 0, nameof(AverageDocumentLength));
        StateCheck.Finite(IdfWeights, StateCheck.Vocabulary(Settings), nameof(IdfWeights));
    }
}

internal sealed class CharNGramVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public int CharNGramMin { get; set; }
    public int CharNGramMax { get; set; }
    public bool WordBoundaries { get; set; }
    public CharNGramNorm Norm { get; set; }

    public void Check()
    {
        StateCheck.Defined(Norm, nameof(Norm));
        StateCheck.Vocabulary(Settings);
    }
}

internal sealed class HashingVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public int Features { get; set; }
    public bool Binary { get; set; }
    public bool AlternateSign { get; set; }
    public HashingNorm Norm { get; set; }

    public void Check()
    {
        StateCheck.Settings(Settings);
        StateCheck.Defined(Norm, nameof(Norm));
    }
}

internal sealed class LDAVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public int MaxIterations { get; set; }
    public double Alpha { get; set; }
    public double Beta { get; set; }
    public double Tolerance { get; set; }
    public int? RandomState { get; set; }
    public CountVectorizerState? Counts { get; set; }

    /// <summary>One row per topic, one column per word.</summary>
    public double[][]? TopicWords { get; set; }

    public void Check()
    {
        StateCheck.Settings(Settings);
        StateCheck.Finite(Alpha, nameof(Alpha));
        StateCheck.Finite(Beta, nameof(Beta));
        StateCheck.Finite(Tolerance, nameof(Tolerance));
        StateCheck.Rows(TopicWords, StateCheck.Vocabulary(Counts?.Settings), nameof(TopicWords));
    }
}

internal sealed class LSAVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public int RequestedComponents { get; set; }
    public int Iterations { get; set; }
    public double Tolerance { get; set; }
    public int? RandomState { get; set; }
    public TfidfVectorizerState? Tfidf { get; set; }

    /// <summary>One row per component, one column per word.</summary>
    public double[][]? Components { get; set; }
    public double[]? SingularValues { get; set; }
    public double[]? ExplainedVarianceRatio { get; set; }

    public void Check()
    {
        StateCheck.Settings(Settings);
        StateCheck.Finite(Tolerance, nameof(Tolerance));
        Tfidf?.Check();
        int components = StateCheck.Rows(Components, StateCheck.Vocabulary(Tfidf?.Settings), nameof(Components));
        StateCheck.That(components <= RequestedComponents, nameof(RequestedComponents));
        StateCheck.Finite(SingularValues, components, nameof(SingularValues));
        StateCheck.Finite(ExplainedVarianceRatio, components, nameof(ExplainedVarianceRatio));
    }
}

internal sealed class NMFVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public int RequestedComponents { get; set; }
    public int MaxIterations { get; set; }
    public double Tolerance { get; set; }
    public NMFInitialization Initialization { get; set; }
    public int? RandomState { get; set; }
    public TfidfVectorizerState? Tfidf { get; set; }

    /// <summary>One row per component, one column per word.</summary>
    public double[][]? Components { get; set; }

    public void Check()
    {
        StateCheck.Settings(Settings);
        StateCheck.Finite(Tolerance, nameof(Tolerance));
        StateCheck.Defined(Initialization, nameof(Initialization));
        Tfidf?.Check();
        int components = StateCheck.Rows(Components, StateCheck.Vocabulary(Tfidf?.Settings), nameof(Components));
        StateCheck.That(components <= RequestedComponents, nameof(RequestedComponents));
    }
}

internal sealed class PretrainedEmbeddingsVectorizerState : ITextVectorizerState
{
    public TextVectorizerSettings? Settings { get; set; }
    public Word2VecAggregation Aggregation { get; set; }
    public double UnknownWordValue { get; set; }
    public int VectorSize { get; set; }
    public string[]? Words { get; set; }

    /// <summary>One vector per word, in the order of <see cref="Words"/>.</summary>
    public double[][]? Vectors { get; set; }

    public void Check()
    {
        StateCheck.Settings(Settings);
        StateCheck.Defined(Aggregation, nameof(Aggregation));
        StateCheck.That(Aggregation != Word2VecAggregation.TfidfWeighted, nameof(Aggregation));
        StateCheck.Finite(UnknownWordValue, nameof(UnknownWordValue));
        int words = StateCheck.Words(Words, nameof(Words));
        // Without any vector nothing else confirms the size, which decides how much memory a prediction takes.
        StateCheck.That(words > 0 && VectorSize > 0, nameof(VectorSize));
        StateCheck.That(StateCheck.Rows(Vectors, VectorSize, nameof(Vectors)) == words, nameof(Vectors));
    }
}

/// <summary>Checks and conversions for the states above.</summary>
internal static class StateCheck
{
    internal static void That(bool holds, string name)
    {
        if (!holds) throw new ArgumentException($"The saved vectorizer has an invalid value for {name}.");
    }

    internal static void Finite(double value, string name) => That(!double.IsNaN(value) && !double.IsInfinity(value), name);

    internal static void Finite(double[]? values, int count, string name)
    {
        That(values is not null && values.Length == count, name);
        foreach (double value in values ?? []) Finite(value, name);
    }

    internal static void Defined<TEnum>(TEnum value, string name) where TEnum : struct, Enum =>
        That(Enum.IsDefined(typeof(TEnum), value), name);

    /// <summary>Checks for missing and repeated words, and returns their number.</summary>
    internal static int Words(string[]? words, string name)
    {
        That(words is not null, name);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (string? word in words ?? []) That(word is not null && seen.Add(word), name);
        return seen.Count;
    }

    /// <summary>
    /// Checks that every row has the given length and, unless <paramref name="mayBeEmpty"/>, that there is one; returns the
    /// number of rows.
    /// </summary>
    internal static int Rows(double[][]? rows, int columns, string name, bool mayBeEmpty = false)
    {
        That(rows is not null && (mayBeEmpty || rows.Length > 0), name);
        foreach (var row in rows ?? []) Finite(row, columns, name);
        return rows?.Length ?? 0;
    }

    internal static void Settings(TextVectorizerSettings? settings)
    {
        That(settings is not null, "Settings");
        settings?.Check();
    }

    /// <summary>Checks the settings of a vectorizer with its own vocabulary, and returns the number of words.</summary>
    internal static int Vocabulary(TextVectorizerSettings? settings)
    {
        Settings(settings);
        That(settings?.Vocabulary is not null, "Vocabulary");
        return settings?.Vocabulary?.Length ?? 0;
    }

    /// <summary>The value after <see cref="ITextVectorizerState.Check"/> has confirmed that it is there.</summary>
    internal static TValue Present<TValue>(TValue? value, string name) where TValue : class =>
        value ?? throw new ArgumentException($"The saved vectorizer has no value for {name}.");

    /// <summary>True for the comparer a set or dictionary of strings has by default.</summary>
    internal static bool IsOrdinal(IEqualityComparer<string> comparer) =>
        comparer.Equals(EqualityComparer<string>.Default) || comparer.Equals(StringComparer.Ordinal);

    internal static double[][] ToRows(double[,] grid)
    {
        int columns = grid.GetLength(1);
        var rows = new double[grid.GetLength(0)][];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = new double[columns];
            for (int j = 0; j < columns; j++) rows[i][j] = grid[i, j];
        }

        return rows;
    }

    internal static double[,] ToGrid(double[][] rows)
    {
        int columns = rows[0].Length;
        var grid = new double[rows.Length, columns];
        for (int i = 0; i < rows.Length; i++)
        {
            for (int j = 0; j < columns; j++) grid[i, j] = rows[i][j];
        }

        return grid;
    }
}
