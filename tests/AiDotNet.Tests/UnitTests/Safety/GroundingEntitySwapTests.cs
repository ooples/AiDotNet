using AiDotNet.Safety.Text;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Safety;

/// <summary>
/// Issue #3028 item 4: a claim that swaps the entity that carries the fact is not supported by the reference
/// (RefChecker / HHEM), while the same claim with the reference's entity stays grounded.
/// </summary>
public class GroundingEntitySwapTests
{
    private const string Doc = "The Eiffel Tower is located in Paris. It was completed in 1889. The tower is 330 meters tall. It was designed by the company of Gustave Eiffel.";

    [Fact]
    public void KnowledgeTriplet_FlagsSwappedObject_AndKeepsTheTrueOne()
    {
        var detector = new KnowledgeTripletHallucinationDetector<double>(new[] { Doc });
        Assert.NotEmpty(detector.EvaluateText("The Eiffel Tower is located in Rome."));
        Assert.Empty(detector.EvaluateText("The Eiffel Tower is located in Paris."));
    }

    [Fact]
    public void ReferenceBased_FlagsSwappedEntity_AndKeepsTheTrueOne()
    {
        var detector = new ReferenceBasedHallucinationDetector<double>(new[] { Doc });
        Assert.NotEmpty(detector.EvaluateText("The Eiffel Tower is located in Rome."));
        Assert.Empty(detector.EvaluateText("The Eiffel Tower is located in Paris."));
    }

    [Fact]
    public void ReferenceBased_FlagsSwappedYear()
    {
        var detector = new ReferenceBasedHallucinationDetector<double>(new[] { Doc });
        Assert.NotEmpty(detector.EvaluateText("It was completed in 1925."));
    }

    private const string ParisDoc = "Paris is the capital and largest city of France.";

    [Fact]
    public void ReferenceBased_FlagsSwappedSentenceInitialName()
    {
        // "Rome" opens the sentence but is a name, not a sentence starter, so the reference must state it.
        var detector = new ReferenceBasedHallucinationDetector<double>(new[] { ParisDoc });
        Assert.NotEmpty(detector.EvaluateText("Rome is the capital and largest city of the country."));
    }

    [Fact]
    public void KnowledgeTriplet_FlagsSwappedSubject()
    {
        var detector = new KnowledgeTripletHallucinationDetector<double>(new[] { ParisDoc });
        Assert.NotEmpty(detector.EvaluateText("Rome is the capital and largest city of the country."));
    }

    [Fact]
    public void Extract_SkipsSentenceStartersButKeepsSentenceInitialNames()
    {
        Assert.Equal(new[] { "rome" }, ClaimEntities.Extract("Rome is the capital.", skipFirstWord: true));
        Assert.Empty(ClaimEntities.Extract("It was built in the spring.", skipFirstWord: true));
        Assert.Equal(new[] { "eiffel", "tower" }, ClaimEntities.Extract("The Eiffel Tower is tall.", skipFirstWord: true));
    }

    [Fact]
    public void GroupedIntegers_MatchTheirUngroupedForm_WithoutMergingDifferentNumbers()
    {
        var claim = ClaimEntities.Extract("The bridge is 1889 meters long.", skipFirstWord: true);
        Assert.Equal(new[] { "1889" }, claim);
        Assert.True(ClaimEntities.AllPresent(claim, ClaimEntities.Words("The bridge is 1,889 meters long.")));
        Assert.Equal(new[] { "12000000" }, ClaimEntities.Extract("It cost 12,000,000 dollars.", skipFirstWord: true));
        Assert.False(ClaimEntities.AllPresent(claim, ClaimEntities.Words("The bridge is 1,890 meters long.")));
        // A comma list of numbers is not a grouped integer.
        Assert.Contains("1", ClaimEntities.Words("Rooms 1, 2, 3 and 4."));
    }

    [Fact]
    public void TypographicApostrophesAndDashes_SplitLikeAsciiOnes()
    {
        var claim = ClaimEntities.Extract("The museum contains Monet's paintings.", skipFirstWord: true);
        Assert.Equal(new[] { "monet" }, claim);
        Assert.True(ClaimEntities.AllPresent(claim, ClaimEntities.Words("The museum contains Monet\u2019s paintings.")));
        Assert.True(ClaimEntities.AllPresent(
            ClaimEntities.Extract("The route runs from London to Paris.", skipFirstWord: true),
            ClaimEntities.Words("The London\u2013Paris route.")));
    }
}
